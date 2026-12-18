"""Генерира llm_lora_sentiment.ipynb (един източник на истината: lora_sentiment.py).

    python build_notebook.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).parent
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


# =============================================================================
md("""
# 🎯 Fine-tuning на малък LLM с LoRA / QLoRA: тоналност на български ревюта

**Портфолио проект.** Взимаме готов малък многоезичен LLM (**Qwen2.5-1.5B-Instruct**), дообучаваме го с **QLoRA** да класифицира български ревюта като *положителни* или *отрицателни* и честно го сравняваме с по-прости подходи.

**Какво ще научиш (и какво питат на интервю за AI Engineer):**
1. Кога fine-tuning, кога prompting, кога RAG
2. **LoRA**: математиката зад `W + B·A`, какво са `r`, `alpha`, `target_modules`
3. **QLoRA**: 4-bit NF4 квантуване, double quantization, защо работи на безплатен T4
4. **Токенизация и chat templates**: какво реално вижда моделът
5. **Маскиране на loss-а**: учим само отговора, не prompt-а
6. **Constrained scoring**: класификация с LLM без парсване на свободен текст
7. **Baselines**: TF-IDF + Logistic Regression, zero-shot и few-shot prompting
8. **Overfitting**: train срещу validation loss, early stopping
9. **Оценка**: accuracy, macro-F1, confusion matrix, latency, анализ на грешките
10. Запис на адаптера, **merge** в нормален модел, inference върху твой текст

**Хардуер:** Colab, *Runtime → Change runtime type → T4 GPU*. Без GPU не върви (QLoRA изисква CUDA).
**Време (оценка, непроверена на T4):** инсталация 2 мин, baselines 3–5 мин, обучение ~10–20 мин за 1 епоха, merge 2 мин.

> 🧪 Механиката (маскиране, padding, scoring, LoRA, merge) е покрита от `tests/test_pipeline.py` с мъничък модел на CPU. Истинските числа ще видиш чак когато пуснеш тетрадката.
""")

md("""
## 1. Теория: защо и как

### Fine-tuning срещу prompting срещу RAG

| | Prompting (zero/few-shot) | RAG | Fine-tuning (LoRA) |
|---|---|---|---|
| Какво променя | само входа | входа + външни документи | **теглата** на модела |
| Кога | бърз прототип, голям модел | моделът няма **знанието** (документи, актуални данни) | нужно е ново **поведение/формат/стил**, или малък и евтин модел за тясна задача |
| Цена | 0 обучение, скъп inference при дълъг prompt | индекс + retrieval | обучение веднъж, после кратки prompt-ове |
| Тук | baseline | не пасва: тоналността не е въпрос на знание | ✅ |

**Правило:** RAG дава на модела *факти*, fine-tuning го учи на *умение*. За класификация с много примери малък дообучен модел често бие много по-голям модел с prompt, и е десетки пъти по-евтин на заявка.

### LoRA (Low-Rank Adaptation)

Пълен fine-tuning обновява всяка матрица `W` (напр. 1536×1536 = 2.36M числа) и пази градиенти и Adam състояния за всичко: за 1.5B модел това са ~20+ GB. Няма да влезе в T4.

LoRA замразява `W` и учи малка **корекция с нисък ранг**:

$$W' = W + \\frac{\\alpha}{r} \\cdot B A, \\qquad A \\in \\mathbb{R}^{r \\times d_{in}},\\; B \\in \\mathbb{R}^{d_{out} \\times r}$$

- **Интуиция:** промяната, нужна за нова тясна задача, е „проста“, т.е. живее в малко на брой посоки. `r` е броят на тези посоки.
- **Пример:** за 1536×1536 при `r=16`: `16·(1536+1536) = 49k` параметъра вместо 2.36M (**48× по-малко**).
- `B` започва от **нули**, затова в началото `W' = W` и моделът е точно оригиналът. Обучението тръгва от сигурна точка.
- **`alpha`**: мащаб. Ефективната сила е `alpha/r`. Честа практика: `alpha = 2·r`. Ако смениш `r`, а пазиш `alpha/r`, не трябва да пренастройваш learning rate-а.
- **`target_modules`**: в кои матрици слагаме адаптери. Само `q_proj, v_proj` (оригиналната статия) е по-малко; **всички линейни** (attention + MLP) обикновено дава по-добро качество при малко повече параметри.
- **`lora_dropout`**: регуляризация върху входа на адаптера.
- След обучение можем да **слеем** `B·A` в `W`: inference е толкова бърз, колкото на оригинала.

### QLoRA

Базовите тегла са замразени, значи не ни трябват в пълна точност. QLoRA ги пази в **4 бита** и смята в fp16:
- **NF4** (NormalFloat4): 16-те нива са квантили на нормално разпределение, защото теглата на невронните мрежи са приблизително нормални. По-малка грешка от обикновен int4.
- **Double quantization**: квантуваме и scale константите (още ~0.4 bit/параметър спестени).
- Градиентите текат *през* 4-bit теглата към LoRA адаптерите, които са във fp32.
- 1.5B модел: ~3 GB във fp16 → **~1.2 GB в 4-bit**. Влиза удобно в T4 (15 GB).
""")

md("""
## 2. Настройка
""")
code("""
!pip -q install -U "transformers>=5" "peft>=0.17" "accelerate>=1" "bitsandbytes>=0.46" datasets scikit-learn
""")
code("""
import torch
assert torch.cuda.is_available(), "Няма GPU: Runtime → Change runtime type → T4 GPU"
print(torch.cuda.get_device_name(0), f"{torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
""")
md("""
Целият код за модела е в един модул (същият, който тестовете ползват). `%%writefile` го записва до тетрадката.
""")
code("%%writefile lora_sentiment.py\n" + (ROOT / "lora_sentiment.py").read_text(encoding="utf-8").rstrip("\n"))
code("""
import importlib, random, time, torch
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import lora_sentiment as ls
importlib.reload(ls)

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"   # "Qwen/Qwen2.5-0.5B-Instruct" е ~3× по-бърз, но по-слаб
USE_4BIT = True          # QLoRA. False = обикновена LoRA върху fp16 база (повече памет)
MAX_TEXT_TOKENS = 256    # режем дългите ревюта
MAX_TRAIN = None         # напр. 2000 за бърз опит; None = всички
""")

# =============================================================================
md("""
## 3. Данните

[`DGurgurov/bulgarian_sa`](https://huggingface.co/datasets/DGurgurov/bulgarian_sa): ~7.9k кратки **български ревюта на филми**, етикет 0/1, лиценз MIT, вече разделени на train / validation / test (~5.4k / 0.8k / 1.7k).

⚠️ **Предположения, които проверяваме по-долу:** че `1` = положително и `0` = отрицателно (README-то не го казва), и колко са небалансирани класовете.

*Резервен вариант:* [`mteb/BulgarianStoreReviewSentimentClassfication`](https://huggingface.co/datasets/mteb/BulgarianStoreReviewSentimentClassfication) (ревюта от онлайн магазин, ~900 реда, 4 класа без описание), би изисквал промяна на `LABEL_WORDS`.
""")
code("""
from datasets import load_dataset
ds = load_dataset("DGurgurov/bulgarian_sa")
print(ds)

def to_lists(split, limit=None):
    d = ds[split].shuffle(seed=SEED)
    if limit: d = d.select(range(min(limit, len(d))))
    return [str(t) for t in d["text"]], [int(l) for l in d["label"]]

X_train, y_train = to_lists("train", MAX_TRAIN)
X_val, y_val = to_lists("validation")
X_test, y_test = to_lists("test")

for name, y in [("train", y_train), ("val", y_val), ("test", y_test)]:
    print(f"{name:5s} n={len(y):5d}  дял положителни={np.mean(y):.2f}")
""")
code("""
# Проверка на смисъла на етикетите с очите (никога не вярвай на README-то сляпо)
for lab in (0, 1):
    print(f"--- label {lab} ---")
    for t in [t for t, l in zip(X_train, y_train) if l == lab][:5]:
        print("  ", t[:120])
""")
code("""
# Дублиране между train и test = изтичане на данни (leakage): моделът „помни“ отговора
norm = lambda s: " ".join(s.lower().split())
train_set = {norm(t) for t in X_train}
dups = sum(norm(t) in train_set for t in X_test)
print(f"test ревюта, които ги има и в train: {dups} ({dups/len(X_test):.1%})")
""")
md("""
Ако дубликатите са много, числата за всички модели ще са малко оптимистични. Не ги махаме, за да е сравнимо с други резултати върху същия split, но е добре да го споменеш, когато показваш проекта.

**Метрика:** при небалансирани класове accuracy лъже (модел, който винаги казва „положително“, има accuracy = дела на положителните). Затова основната метрика е **macro-F1**: средно на F1 за двата класа, всеки с еднаква тежест. Гледаме отделно и **F1 за отрицателните**, обикновено по-трудния клас.
""")

# =============================================================================
md("""
## 4. Baseline 1: TF-IDF + Logistic Regression

Винаги започвай с прост модел. Ако LLM-ът не го бие ясно, не си струва сложността.
- **TF-IDF** превръща текста в разреден вектор: колко характерна е всяка дума/n-грама за документа.
- За българския помагат **символни n-грами** (`char_wb`, 2–5): „хареса“, „харесах“, „харесва“ споделят части, без да ни трябва лематизатор.
- `class_weight="balanced"` компенсира небалансираните класове.
""")
code("""
from sklearn.pipeline import make_pipeline, make_union
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

tfidf = make_pipeline(
    make_union(
        TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
    ),
    LogisticRegression(max_iter=2000, class_weight="balanced"),
)
t0 = time.perf_counter(); tfidf.fit(X_train, y_train); fit_s = time.perf_counter() - t0
pred_tfidf = tfidf.predict(X_test)
lat_tfidf = ls.measure_latency(lambda t: tfidf.predict([t]), X_test[:200])

results = {}
results["TF-IDF + LogReg"] = {**ls.metrics(y_test, pred_tfidf), "latency_ms": lat_tfidf,
                              "train_time": f"{fit_s:.1f} s (CPU)"}
print({k: v for k, v in results["TF-IDF + LogReg"].items() if k != "confusion"})
""")

# =============================================================================
md("""
## 5. Токенизация и chat template: какво реално вижда моделът

Instruct моделите са обучени в определен **chat формат** със специални токени. При Qwen това е ChatML:

```
<|im_start|>system
...<|im_end|>
<|im_start|>user
Ревю: ...<|im_end|>
<|im_start|>assistant
положителен<|im_end|>
```

Ако подадеш текст в друг формат, моделът работи по-зле. Затова **никога не пишем формата на ръка**, а ползваме `tokenizer.apply_chat_template`. Същият prompt се ползва за обучение, оценка и inference (иначе има *train/serve skew*).
""")
code("""
model, tok = ls.load_base(MODEL_ID, use_4bit=USE_4BIT)
print(f"памет за теглата: {model.get_memory_footprint()/1e9:.2f} GB")

example = ls.encode_example(tok, X_train[0], y_train[0], MAX_TEXT_TOKENS)
print(tok.decode(example["input_ids"]))
""")
code("""
# Маскиране на loss-а: -100 = „не учи тук“. Учим само отговора, не да преписваме ревюто.
ids, labels = example["input_ids"], example["labels"]
print(f"общо токени: {len(ids)}, от тях с loss: {sum(l != -100 for l in labels)}")
for i, l in list(zip(ids, labels))[-8:]:
    print(f"{i:>7}  {tok.decode([i])!r:20s} {'УЧИ' if l != -100 else '—'}")

# Колко токена е едно българско ревю? Кирилицата се токенизира по-неефективно от английския
lens = [len(tok(t, add_special_tokens=False)["input_ids"]) for t in X_train[:1000]]
print(f"токени на ревю: медиана {np.median(lens):.0f}, 95-и перцентил {np.percentile(lens, 95):.0f}, макс {max(lens)}")
print("думи / токен (bg):", round(np.mean([len(t.split()) for t in X_train[:1000]]) / np.mean(lens), 2))
""")
md("""
### Constrained scoring вместо парсване

Можем да оставим модела да генерира и после да търсим думата в отговора, но базовият модел често пише „Тоналността на това ревю е по-скоро положителна, защото…“. Вместо това правим **един forward pass** и сравняваме вероятността на първия токен на „положителен“ срещу „отрицателен“:
- отговорът винаги е валиден клас;
- получаваме **вероятност** (увереност), а не само етикет;
- 1 forward pass вместо генериране на много токени = по-бързо.

Ето защо: първо виж как отговаря базовият модел със свободно генериране.
""")
code("""
for t in X_test[:3]:
    enc = tok(ls.build_prompt(tok, t), return_tensors="pt", add_special_tokens=False).to(model.device)
    out = model.generate(**enc, max_new_tokens=30, do_sample=False)
    print(repr(tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)))
print("токени на етикетите:", [tok.decode([i]) for i in ls.label_token_ids(tok)])
""")

# =============================================================================
md("""
## 6. Baseline 2 и 3: zero-shot и few-shot prompting на базовия модел

Същият модел, преди fine-tuning. Few-shot добавя 4 балансирани примера от train в prompt-а (по-дълъг prompt = по-бавно).
""")
code("""
def eval_llm(name, few_shot=None, n_latency=50):
    t0 = time.perf_counter()
    probs = ls.predict_proba(model, tok, X_test, batch_size=16, max_text_tokens=MAX_TEXT_TOKENS, few_shot=few_shot)
    total = time.perf_counter() - t0
    lat = ls.measure_latency(
        lambda t: ls.predict_proba(model, tok, [t], batch_size=1, few_shot=few_shot), X_test[:n_latency])
    results[name] = {**ls.metrics(y_test, probs.argmax(1)), "latency_ms": lat, "train_time": "—"}
    print(name, {k: round(v, 3) for k, v in results[name].items() if k not in ("confusion", "train_time")},
          f"| целият test: {total:.0f} s")
    return probs

probs_zero = eval_llm("Zero-shot (base)")

rng = random.Random(SEED)
shots = rng.sample([(t, l) for t, l in zip(X_train, y_train) if l == 1 and len(t) < 150], 2) + \\
        rng.sample([(t, l) for t, l in zip(X_train, y_train) if l == 0 and len(t) < 150], 2)
rng.shuffle(shots)
probs_few = eval_llm("Few-shot k=4 (base)", few_shot=shots)
""")
md("""
💡 Забележи **калибрацията**: базовият модел често има системно предпочитание към един етикет (виж confusion матрицата по-долу). Това е типично за малки модели и една от причините fine-tuning да помага толкова.
""")

# =============================================================================
md("""
## 7. QLoRA fine-tuning

### Хиперпараметри и защо

| | Стойност | Защо |
|---|---|---|
| `r` | 16 | достатъчно за тясна задача; 8 също ще върши работа, 64 рядко помага тук |
| `alpha` | 32 | `alpha/r = 2`, стандартно |
| `target_modules` | всички линейни | по-добро качество от само `q,v` при ~1% обучаеми параметри |
| `lora_dropout` | 0.05 | лека регуляризация |
| learning rate | 2e-4 | типично за LoRA (≈10× повече от пълен fine-tuning, защото параметрите са малко и започват от 0) |
| епохи | 1 | при ~5k примера 1 епоха обикновено стига; повече = риск от overfitting (виж кривите) |
| ефективен batch | 8×2 = 16 | gradient accumulation: 2 малки batch-а, една стъпка; пести памет |
| `fp16` | да | T4 няма bf16 |
| gradient checkpointing | да | преизчислява активациите при backward вместо да ги пази: −памет, +~30% време |
""")
code("""
model = ls.add_lora(model, r=16, alpha=32, dropout=0.05, quantized=USE_4BIT)
print(ls.trainable_report(model))
model.print_trainable_parameters()
""")
code("""
from transformers import Trainer, TrainingArguments, EarlyStoppingCallback

train_ds = [ls.encode_example(tok, t, l, MAX_TEXT_TOKENS) for t, l in zip(X_train, y_train)]
val_ds = [ls.encode_example(tok, t, l, MAX_TEXT_TOKENS) for t, l in zip(X_val, y_val)]

args = TrainingArguments(
    output_dir="checkpoints",
    num_train_epochs=1,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=16,
    gradient_accumulation_steps=2,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_steps=0.05,               # 5% от стъпките (в transformers 5 warmup_steps приема и дроб)
    weight_decay=0.0,
    fp16=True,
    logging_steps=10,
    eval_strategy="steps", eval_steps=50,
    save_strategy="steps", save_steps=50, save_total_limit=2,
    load_best_model_at_end=True, metric_for_best_model="eval_loss",
    report_to="none",
    remove_unused_columns=False,
    seed=SEED,
)
trainer = Trainer(
    model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
    data_collator=ls.Collator(tok.pad_token_id),
    callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
)
model.config.use_cache = False   # KV cache е за генериране; при обучение с checkpointing пречи
t0 = time.perf_counter()
trainer.train()
train_min = (time.perf_counter() - t0) / 60
model.config.use_cache = True
print(f"обучение: {train_min:.1f} мин, пикова GPU памет: {torch.cuda.max_memory_allocated()/1e9:.1f} GB")
""")
md("""
### Overfitting: четене на кривите

- **train loss** пада, **validation loss** пада → учи се.
- train loss продължава да пада, а validation **се качва** → **overfitting**: моделът запомня примерите вместо да обобщава.
- `load_best_model_at_end` + `EarlyStopping` взимат checkpoint-а с най-нисък validation loss.
- Loss-ът тук е само върху 2–3 токена отговор, затова пада бързо и е шумен.
""")
code("""
hist = pd.DataFrame(trainer.state.log_history)
tr, ev = hist.dropna(subset=["loss"]), hist.dropna(subset=["eval_loss"])
plt.figure(figsize=(8, 4))
plt.plot(tr["step"], tr["loss"], label="train loss", alpha=0.7)
plt.plot(ev["step"], ev["eval_loss"], "o-", label="validation loss")
plt.xlabel("стъпка"); plt.ylabel("loss"); plt.legend(); plt.title("Обучение"); plt.grid(alpha=0.3)
plt.show()
""")

# =============================================================================
md("""
## 8. Оценка и сравнение
""")
code("""
probs_ft = eval_llm("QLoRA fine-tuned")
results["QLoRA fine-tuned"]["train_time"] = f"{train_min:.0f} мин (T4)"

table = pd.DataFrame({k: {m: v[m] for m in ("accuracy", "macro_f1", "f1_negative", "latency_ms", "train_time")}
                      for k, v in results.items()}).T
table[["accuracy", "macro_f1", "f1_negative"]] = table[["accuracy", "macro_f1", "f1_negative"]].astype(float).round(3)
table["latency_ms"] = table["latency_ms"].astype(float).round(1)
table
""")
code("""
fig, axes = plt.subplots(1, len(results), figsize=(4 * len(results), 3.6))
for ax, (name, r) in zip(axes, results.items()):
    cm = r["confusion"]
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, v, ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["отр.", "пол."]); ax.set_yticks([0, 1], ["отр.", "пол."])
    ax.set_xlabel("предсказано"); ax.set_ylabel("истина"); ax.set_title(name, fontsize=10)
plt.tight_layout(); plt.show()
""")
md("""
### Анализ на грешките

Числата казват *колко*, грешките казват *защо*. Типично: сарказъм („Браво, два часа от живота ми ги няма“), смесени ревюта („Актьорите са страхотни, но сюжетът…“), сравнения с други филми, грешни етикети в самите данни.
""")
code("""
pred_ft = probs_ft.argmax(1)
err = pd.DataFrame({"текст": X_test, "истина": y_test, "предсказано": pred_ft, "увереност": probs_ft.max(1)})
err = err[err["истина"] != err["предсказано"]].sort_values("увереност", ascending=False)
print(f"грешки: {len(err)} от {len(X_test)}. Най-уверените грешки (често грешен етикет в данните или сарказъм):")
pd.set_option("display.max_colwidth", 150)
err.head(15)
""")
code("""
# Къде LLM-ът и TF-IDF не са съгласни?
disagree = np.where(pred_ft != pred_tfidf)[0]
if len(disagree):
    print(f"несъгласни: {len(disagree)}; от тях LLM е прав в {np.mean(pred_ft[disagree] == np.array(y_test)[disagree]):.0%}")
for i in disagree[:8]:
    print(f"[истина={y_test[i]} LLM={pred_ft[i]} TF-IDF={pred_tfidf[i]}] {X_test[i][:120]}")
""")

# =============================================================================
md("""
## 9. Запис на адаптера и merge

- **Адаптерът** е само `A` и `B` матриците: десетки MB вместо GB. Можеш да имаш един базов модел и много адаптери за различни задачи.
- **Merge** вгражда `(alpha/r)·B·A` в `W` и дава обикновен модел без `peft` и без допълнително време при inference. Сливаме във **fp16 база**, не в 4-bit: сливане в квантувани тегла губи точност.
""")
code("""
import os, shutil
ADAPTER_DIR, MERGED_DIR = "bg-sentiment-lora", "bg-sentiment-merged"
model.save_pretrained(ADAPTER_DIR)
tok.save_pretrained(ADAPTER_DIR)
size = sum(os.path.getsize(os.path.join(ADAPTER_DIR, f)) for f in os.listdir(ADAPTER_DIR)) / 1e6
print(f"адаптер: {size:.0f} MB  ->  {os.listdir(ADAPTER_DIR)}")
shutil.make_archive(ADAPTER_DIR, "zip", ADAPTER_DIR)   # свали от панела Files вляво
""")
code("""
del model, trainer
import gc; gc.collect(); torch.cuda.empty_cache()

merged = ls.merge_adapter(MODEL_ID, ADAPTER_DIR, MERGED_DIR).to("cuda")
merged_tok = tok
p_merged = ls.predict_proba(merged, merged_tok, X_test[:200])
agree = np.mean(p_merged.argmax(1) == probs_ft[:200].argmax(1))
print(f"съгласие merged vs адаптер (първите 200): {agree:.1%}")
print("(малки разлики са нормални: обучението е било върху 4-bit база, а merge е във fp16)")
""")

# =============================================================================
md("""
## 10. Пробвай със свой текст
""")
code("""
for text in [
    "Най-добрият български филм, който съм гледал от години!",
    "Скучен, предвидим и прекалено дълъг. Заспах по средата.",
    "Актьорите са страхотни, но сюжетът куца.",
    "Браво на режисьора, успя да ме приспи за 20 минути.",
]:
    label, conf = ls.classify(merged, merged_tok, text)
    print(f"{label:12s} {conf:.0%}  {text}")
""")
code("""
your_text = "Напиши тук свое ревю"  # @param {type:"string"}
print(ls.classify(merged, merged_tok, your_text))
""")

md("""
## 11. (По желание) Качване в Hugging Face Hub

Само ако искаш моделът да е публичен в портфолиото ти. Качи **адаптера** (малък), не merged модела. Добави `HF_TOKEN` (write) в 🔑 Secrets.
""")
code("""
# from huggingface_hub import login
# from google.colab import userdata
# login(userdata.get("HF_TOKEN"))
# from peft import PeftModel
# from transformers import AutoModelForCausalLM
# base = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16)
# PeftModel.from_pretrained(base, ADAPTER_DIR).push_to_hub("твоето-име/qwen2.5-1.5b-bg-sentiment-lora")
# tok.push_to_hub("твоето-име/qwen2.5-1.5b-bg-sentiment-lora")
""")

# =============================================================================
md("""
## 12. Изводи, въпроси за интервю и следващи стъпки

**Как да четеш резултата:** ако fine-tuned моделът бие TF-IDF само с 1–2 пункта, но е 50× по-бавен, честният извод е, че за *тази* задача класическият модел е разумен избор в продукция. LLM подходът печели при по-сложни етикети, сарказъм, малко данни или когато същият модел трябва да прави и други неща. Такъв честен извод впечатлява интервюиращите повече от „LLM-ът спечели“.

**Въпроси, които може да те питат:**
1. *Защо LoRA работи с толкова малко параметри?* Промяната на теглата за нова задача има нисък вътрешен ранг.
2. *Какво прави `alpha`?* Мащабира корекцията с `alpha/r`; позволява смяна на `r` без пренастройване на LR.
3. *LoRA срещу QLoRA?* QLoRA пази замразената база в 4-bit NF4; адаптерите и изчисленията са в по-висока точност.
4. *Защо маскираш prompt-а в labels?* Иначе моделът хаби капацитет да предсказва ревюто, а не етикета, и loss-ът е доминиран от prompt-а.
5. *Защо macro-F1, а не accuracy?* Класовете са небалансирани.
6. *Как разбра, че не overfit-ваш?* Validation loss, early stopping, отделен test, който не е пипан при избора на хиперпараметри.
7. *Кога не би fine-tune-вал?* Когато липсва знание (→ RAG), когато prompt-ът на голям модел стига, когато нямаш добри етикетирани данни.

**Следващи стъпки:**
- `AutoModelForSequenceClassification` + LoRA (`task_type="SEQ_CLS"`): класификационна глава вместо генериране; сравни.
- Sweep на `r` ∈ {4, 8, 16, 64} и `target_modules` (само attention срещу всички): графика качество срещу параметри.
- По-нови/по-големи модели (Qwen3, Gemma, BgGPT), по-голям набор (bgGLUE Cinexio), 3 класа с неутрални.
- Сервиране на адаптера през FastAPI-то от проекта `model_api`, или с vLLM (поддържа много LoRA адаптери върху една база).
- `trl.SFTTrainer` прави същото като нашия Trainer с по-малко код; тук го писахме на ръка, за да се види какво става.
""")

nb = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"gpuType": "T4", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}
out = ROOT / "llm_lora_sentiment.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"{out.name}: {len(cells)} клетки")
