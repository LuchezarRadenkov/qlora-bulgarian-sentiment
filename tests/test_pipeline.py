"""Тестове без интернет и без GPU: мъничък Qwen2 модел (случайни тегла) и
BPE токенизатор, обучен на синтетични изречения. Проверяваме механиката
(маскиране, padding, scoring, LoRA, обучение, merge), не качеството.

    pytest -q tests/
"""
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lora_sentiment as ls  # noqa: E402

QWEN_LIKE_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)
POS = ["Страхотен филм, много ми хареса", "Прекрасна игра и музика", "Супер, препоръчвам го"]
NEG = ["Ужасен филм, загуба на време", "Скучно и глупаво", "Не го гледайте, пълен провал"]


def synthetic(n=64, seed=0):
    rnd = random.Random(seed)
    data = []
    for _ in range(n):
        y = rnd.randint(0, 1)
        data.append((rnd.choice(POS if y else NEG) + rnd.choice(["!", ".", " :)", ""]), y))
    return data


def make_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
    from transformers import PreTrainedTokenizerFast

    t = Tokenizer(models.BPE(unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    corpus = POS + NEG + [ls.SYSTEM_PROMPT, "Ревю: Тоналност: положителен отрицателен user assistant system"]
    t.train_from_iterator(corpus * 20, trainers.BpeTrainer(
        vocab_size=600, special_tokens=["<unk>", "<|im_start|>", "<|im_end|>", "<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tk = PreTrainedTokenizerFast(tokenizer_object=t, unk_token="<unk>", eos_token="<|im_end|>",
                                 pad_token="<|endoftext|>")
    tk.chat_template = QWEN_LIKE_TEMPLATE
    return tk


def make_model(tok):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                      pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                      tie_word_embeddings=False, initializer_range=0.2)
    # По-голям init: при случайни тегла с 0.02 замразената lm_head дава логити ~±1
    # и LoRA физически не може да стане уверена. Истинският модел няма този проблем.
    return Qwen2ForCausalLM(cfg)


@pytest.fixture(scope="module")
def tok():
    return make_tokenizer()


@pytest.fixture()
def model(tok):
    return make_model(tok)


def test_answer_suffix_and_masking(tok):
    assert ls.answer_suffix(tok, 1) == "положителен<|im_end|>\n"
    ex = ls.encode_example(tok, "Много добър филм", 1)
    n_ans = sum(l != -100 for l in ex["labels"])
    answer_ids = tok(ls.answer_suffix(tok, 1), add_special_tokens=False)["input_ids"]
    assert n_ans == len(answer_ids)
    assert ex["labels"][-n_ans:] == ex["input_ids"][-n_ans:]  # loss само върху отговора
    assert tok.decode(ex["input_ids"]).endswith("assistant\nположителен<|im_end|>\n")


def test_truncation_keeps_label(tok):
    long = "много " * 500
    ex = ls.encode_example(tok, long, 0, max_text_tokens=20)
    assert len(ex["input_ids"]) < 120
    assert tok.decode(ex["input_ids"]).endswith("отрицателен<|im_end|>\n")


def test_collator_pads(tok):
    a, b = ls.encode_example(tok, "Супер", 1), ls.encode_example(tok, "Ужасен филм, загуба на време", 0)
    batch = ls.Collator(tok.pad_token_id)([a, b])
    assert batch["input_ids"].shape == batch["labels"].shape
    assert (batch["labels"][0, len(a["labels"]):] == -100).all()
    assert batch["attention_mask"][0].sum() == len(a["input_ids"])


def test_label_tokens_distinct(tok):
    ids = ls.label_token_ids(tok)
    assert len(set(ids)) == 2


def test_predict_proba_padding_invariant(tok, model):
    texts = ["Супер", "Ужасен филм, загуба на време, не го гледайте"]
    batched = ls.predict_proba(model, tok, texts, batch_size=2)
    single = np.concatenate([ls.predict_proba(model, tok, [t], batch_size=1) for t in texts])
    assert batched.shape == (2, 2) and np.allclose(batched.sum(1), 1)
    assert np.allclose(batched, single, atol=1e-4)  # left padding + position_ids не променят резултата


def test_few_shot_prompt(tok):
    p = ls.build_prompt(tok, "Нов текст", few_shot=[("Супер", 1), ("Ужасно", 0)])
    assert p.count("<|im_start|>assistant") == 3 and p.endswith("<|im_start|>assistant\n")


def test_lora_training_learns_and_merges(tok, model, tmp_path):
    from transformers import Trainer, TrainingArguments
    from peft import PeftModel

    data = synthetic(96)
    test = synthetic(40, seed=1)
    y = [l for _, l in test]
    before = ls.metrics(y, ls.predict_proba(model, tok, [t for t, _ in test]).argmax(1))

    pm = ls.add_lora(model, r=8, alpha=16, target_modules=ls.DEFAULT_TARGETS, quantized=False)
    rep = ls.trainable_report(pm)
    assert "обучаеми" in rep
    frozen_before = pm.base_model.model.model.layers[0].self_attn.q_proj.base_layer.weight.clone()

    train_ds = [ls.encode_example(tok, t, l) for t, l in data]
    args = TrainingArguments(output_dir=str(tmp_path / "out"), per_device_train_batch_size=16,
                             num_train_epochs=15, learning_rate=5e-3, logging_steps=5,
                             save_strategy="no", report_to="none", use_cpu=True,
                             remove_unused_columns=False, lr_scheduler_type="cosine", warmup_steps=5)
    Trainer(model=pm, args=args, train_dataset=train_ds,
            data_collator=ls.Collator(tok.pad_token_id)).train()

    # базовите тегла не се променят, само A и B
    assert torch.equal(frozen_before, pm.base_model.model.model.layers[0].self_attn.q_proj.base_layer.weight)
    probs = ls.predict_proba(pm, tok, [t for t, _ in test])
    after = ls.metrics(y, probs.argmax(1))
    print("before", before["accuracy"], "after", after["accuracy"])
    assert after["accuracy"] >= 0.95

    # save adapter -> reload -> merge -> същите предсказания
    adir = tmp_path / "adapter"
    pm.save_pretrained(adir)
    tok.save_pretrained(adir)
    size_kb = sum(f.stat().st_size for f in adir.iterdir()) / 1024
    assert size_kb < 2000
    merged = pm.merge_and_unload()
    assert not hasattr(merged, "peft_config")
    assert np.allclose(ls.predict_proba(merged, tok, [t for t, _ in test]), probs, atol=1e-4)

    text, y0 = test[0]
    label, conf = ls.classify(merged, tok, text)
    assert label == ls.LABEL_WORDS[y0] and conf > 0.5
    assert ls.measure_latency(lambda t: ls.classify(merged, tok, t), ["Супер"] * 3, warmup=1) > 0


def test_notebook_training_args_with_eval_and_early_stopping(tok, model, tmp_path):
    """Същите TrainingArguments като в тетрадката (без fp16), за да хванем счупени имена на аргументи."""
    from transformers import EarlyStoppingCallback, Trainer, TrainingArguments

    pm = ls.add_lora(model, r=8, alpha=16, quantized=False)
    tr = [ls.encode_example(tok, t, l) for t, l in synthetic(48)]
    va = [ls.encode_example(tok, t, l) for t, l in synthetic(16, seed=2)]
    args = TrainingArguments(
        output_dir=str(tmp_path / "ck"), num_train_epochs=2, per_device_train_batch_size=8,
        per_device_eval_batch_size=16, gradient_accumulation_steps=2, learning_rate=2e-4,
        lr_scheduler_type="cosine", warmup_steps=0.05, weight_decay=0.0, logging_steps=1,
        eval_strategy="steps", eval_steps=2, save_strategy="steps", save_steps=2, save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="eval_loss",
        report_to="none", remove_unused_columns=False, seed=42, use_cpu=True)
    trainer = Trainer(model=pm, args=args, train_dataset=tr, eval_dataset=va,
                      data_collator=ls.Collator(tok.pad_token_id),
                      callbacks=[EarlyStoppingCallback(early_stopping_patience=3)])
    trainer.train()
    hist = trainer.state.log_history
    assert any("eval_loss" in h for h in hist) and any("loss" in h for h in hist)
    assert trainer.state.best_model_checkpoint is not None


def test_merge_adapter_from_disk(tok, model, tmp_path):
    """ls.merge_adapter зарежда базата от диск, слива и записва (тук базата е локалният мини модел)."""
    from transformers import AutoModelForCausalLM

    base_dir, adir, mdir = tmp_path / "base", tmp_path / "ad", tmp_path / "merged"
    model.save_pretrained(base_dir)
    pm = ls.add_lora(model, r=4, alpha=8, quantized=False)
    with torch.no_grad():  # B != 0, за да има реална разлика
        for n, p in pm.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.05)
    pm.save_pretrained(adir)
    tok.save_pretrained(adir)
    want = ls.predict_proba(pm, tok, ["Супер", "Скучно"])
    ls.merge_adapter(str(base_dir), str(adir), str(mdir), dtype=torch.float32)
    merged = AutoModelForCausalLM.from_pretrained(mdir)
    assert np.allclose(ls.predict_proba(merged, tok, ["Супер", "Скучно"]), want, atol=1e-4)
