"""LoRA / QLoRA fine-tuning на малък LLM за sentiment на български ревюта.

Всичко важно е тук, за да може да се тества без GPU (tests/test_pipeline.py)
и да се вгради в тетрадката с %%writefile.

Идея: учим модела да отговаря с ЕДНА дума ("положителен" / "отрицателен")
в нормален chat формат. При оценка не парсваме свободен текст, а сравняваме
вероятностите на първия токен на двата етикета (constrained scoring):
един forward pass, винаги валиден отговор, и получаваме вероятност.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

# --------------------------------------------------------------------------
# Етикети и prompt
# --------------------------------------------------------------------------
LABEL_WORDS = {0: "отрицателен", 1: "положителен"}

SYSTEM_PROMPT = (
    "Ти си класификатор на тоналност (sentiment) за ревюта на български. "
    "Отговаряй само с една дума: положителен или отрицателен."
)


def build_messages(text: str, few_shot: list[tuple[str, int]] | None = None) -> list[dict]:
    """Chat съобщения за едно ревю. few_shot = [(текст, етикет), ...] за few-shot prompting."""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex_text, ex_label in few_shot or []:
        msgs.append({"role": "user", "content": f"Ревю: {ex_text}\nТоналност:"})
        msgs.append({"role": "assistant", "content": LABEL_WORDS[ex_label]})
    msgs.append({"role": "user", "content": f"Ревю: {text}\nТоналност:"})
    return msgs


def truncate_text(tok, text: str, max_tokens: int) -> str:
    """Режем самото ревю (не prompt-а и не отговора), за да не изрежем етикета."""
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= max_tokens:
        return text
    return tok.decode(ids[:max_tokens])


def build_prompt(tok, text: str, max_text_tokens: int = 256, few_shot=None) -> str:
    """Prompt като низ, завършващ с началото на отговора на асистента."""
    text = truncate_text(tok, text, max_text_tokens)
    return tok.apply_chat_template(
        build_messages(text, few_shot), tokenize=False, add_generation_prompt=True
    )


# --------------------------------------------------------------------------
# Данни за обучение: маскиране на prompt-а
# --------------------------------------------------------------------------
def answer_suffix(tok, label: int) -> str:
    """Какво точно добавя chat template-ът след prompt-а за отговор на асистента
    (етикет + край на хода, напр. '<|im_end|>\\n' при Qwen). Взимаме го от самия
    template, вместо да го хардкодваме -> работи с всеки модел."""
    msgs = build_messages("x")
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(
        msgs + [{"role": "assistant", "content": LABEL_WORDS[label]}], tokenize=False
    )
    if not full.startswith(prompt):
        raise ValueError("Chat template-ът не е префиксно съвместим; виж tokenizer.chat_template")
    return full[len(prompt):]


def encode_example(tok, text: str, label: int, max_text_tokens: int = 256) -> dict:
    """input_ids = prompt + отговор; labels = -100 за prompt-а (loss само върху отговора)."""
    prompt_ids = tok(build_prompt(tok, text, max_text_tokens), add_special_tokens=False)["input_ids"]
    answer_ids = tok(answer_suffix(tok, label), add_special_tokens=False)["input_ids"]
    return {
        "input_ids": prompt_ids + answer_ids,
        "attention_mask": [1] * (len(prompt_ids) + len(answer_ids)),
        "labels": [-100] * len(prompt_ids) + answer_ids,
    }


@dataclass
class Collator:
    """Пълни (pad) до най-дългия пример в batch-а. labels се пълнят с -100."""
    pad_token_id: int

    def __call__(self, batch: list[dict]) -> dict:
        n = max(len(b["input_ids"]) for b in batch)
        out = {"input_ids": [], "attention_mask": [], "labels": []}
        for b in batch:
            pad = n - len(b["input_ids"])
            out["input_ids"].append(b["input_ids"] + [self.pad_token_id] * pad)
            out["attention_mask"].append(b["attention_mask"] + [0] * pad)
            out["labels"].append(b["labels"] + [-100] * pad)
        return {k: torch.tensor(v) for k, v in out.items()}


# --------------------------------------------------------------------------
# Предсказване: вероятност на първия токен на всеки етикет
# --------------------------------------------------------------------------
def label_token_ids(tok) -> list[int]:
    ids = [tok(LABEL_WORDS[i], add_special_tokens=False)["input_ids"][0] for i in sorted(LABEL_WORDS)]
    if len(set(ids)) != len(ids):
        raise ValueError(f"Етикетите започват с един и същ токен {ids}; смени думите в LABEL_WORDS")
    return ids


@torch.no_grad()
def predict_proba(model, tok, texts, batch_size: int = 16, max_text_tokens: int = 256,
                  few_shot=None) -> np.ndarray:
    """Връща масив (n, 2): P(отрицателен), P(положителен), нормализирани между двата етикета."""
    model.eval()
    ids = label_token_ids(tok)
    old_side, tok.padding_side = tok.padding_side, "left"  # при left padding последната позиция е реалният край
    device = next(model.parameters()).device
    out = []
    try:
        for i in range(0, len(texts), batch_size):
            prompts = [build_prompt(tok, t, max_text_tokens, few_shot) for t in texts[i:i + batch_size]]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            pos = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
            logits = model(**enc, position_ids=pos).logits[:, -1, :]
            out.append(torch.softmax(logits[:, ids].float(), dim=-1).cpu().numpy())
    finally:
        tok.padding_side = old_side
    return np.concatenate(out)


def classify(model, tok, text: str) -> tuple[str, float]:
    p = predict_proba(model, tok, [text], batch_size=1)[0]
    k = int(p.argmax())
    return LABEL_WORDS[k], float(p[k])


def measure_latency(fn, texts, warmup: int = 2) -> float:
    """Средно време в ms за ЕДНО ревю (batch=1), както би било в API."""
    for t in texts[:warmup]:
        fn(t)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for t in texts:
        fn(t)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / len(texts) * 1000


def metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "f1_negative": f1_score(y_true, y_pred, pos_label=0),
        "confusion": confusion_matrix(y_true, y_pred, labels=[0, 1]),
    }


# --------------------------------------------------------------------------
# Модел + LoRA
# --------------------------------------------------------------------------
DEFAULT_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_base(model_id: str, use_4bit: bool = True):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {"dtype": torch.float16, "device_map": "auto"}
    if use_4bit:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",            # NormalFloat4: квантили на нормално разпределение
            bnb_4bit_use_double_quant=True,       # квантуваме и самите scale константи
            bnb_4bit_compute_dtype=torch.float16, # T4 няма bf16
        )
    model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    return model, tok


def add_lora(model, r: int = 16, alpha: int = 32, dropout: float = 0.05,
             target_modules=None, quantized: bool = True):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if quantized:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False})
    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout,
                     target_modules=target_modules or DEFAULT_TARGETS,
                     bias="none", task_type="CAUSAL_LM")
    return get_peft_model(model, cfg)


def trainable_report(model) -> str:
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return f"обучаеми: {train:,} от {total:,} ({100 * train / total:.3f}%)"


def merge_adapter(model_id: str, adapter_dir: str, out_dir: str, dtype=torch.float16):
    """Сливаме W' = W + (alpha/r)·B·A в обикновен модел без peft зависимост.
    Зареждаме базата в fp16 (не 4-bit): сливане в квантувани тегла губи точност."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
    merged = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()
    merged.save_pretrained(out_dir)
    AutoTokenizer.from_pretrained(adapter_dir).save_pretrained(out_dir)
    return merged
