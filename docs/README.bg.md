# 🎯 QLoRA fine-tuning на малък LLM: тоналност на български ревюта

Дообучаване на **Qwen2.5-1.5B-Instruct** с **QLoRA** (4-bit NF4 + LoRA адаптери) да класифицира български ревюта на филми като положителни или отрицателни, с честно сравнение срещу TF-IDF + Logistic Regression и zero-/few-shot prompting на същия модел.

**Стек:** Python · PyTorch · Hugging Face transformers 5 · PEFT · bitsandbytes · datasets · scikit-learn · pytest

## Резултати

> Попълва се след пускане в Colab (T4). Числата по-долу са празни нарочно.

| Модел | Accuracy | Macro-F1 | F1 (отр.) | Latency / ревю | Обучение |
|---|---|---|---|---|---|
| TF-IDF + LogReg | | | | | секунди (CPU) |
| Zero-shot Qwen2.5-1.5B | | | | | — |
| Few-shot (k=4) Qwen2.5-1.5B | | | | | — |
| **QLoRA Qwen2.5-1.5B** | | | | | ~10–20 мин (T4) |

## Какво показва проектът

- Кога fine-tuning, кога prompting, кога RAG
- LoRA (`W + (α/r)·B·A`), избор на `r`, `alpha`, `target_modules`; QLoRA с NF4 и double quantization
- Chat template + **маскиране на loss-а** само върху отговора (labels = -100 за prompt-а)
- **Constrained scoring**: вероятност на първия токен на всеки етикет вместо парсване на свободен текст
- Baselines, macro-F1 при небалансирани класове, confusion matrix, latency, анализ на грешките
- Train срещу validation loss, early stopping, проверка за leakage между train и test
- Запис на адаптера (десетки MB), merge в обикновен fp16 модел, inference върху свой текст

## Структура

```
llm_lora/
├── llm_lora_sentiment.ipynb   # Colab тетрадка с обясненията (генерира се от build_notebook.py)
├── lora_sentiment.py          # целият код: prompt, маскиране, collator, scoring, LoRA, merge
├── build_notebook.py          # .py -> .ipynb (модулът се вгражда с %%writefile)
├── tests/test_pipeline.py     # 9 теста на CPU с мъничък Qwen2 и синтетични данни
└── requirements.txt
```

## Пускане

**Colab:** качи `llm_lora_sentiment.ipynb`, *Runtime → Change runtime type → T4 GPU*, *Run all*.

**Тестове (без GPU и без интернет):**
```bash
pip install torch transformers peft accelerate scikit-learn pytest tokenizers
pytest -q
```
Те проверяват механиката (маскиране, padding, left-padding инвариантност на scoring-а, че LoRA не пипа базовите тегла, че мини модел научава синтетична задача, че merge дава същите предсказания), не качеството.

## Данни

[`DGurgurov/bulgarian_sa`](https://huggingface.co/datasets/DGurgurov/bulgarian_sa) (MIT): ~7.9k кратки български ревюта на филми, 0/1, готов split train/validation/test. Предположение: 1 = положително (проверява се в тетрадката с примери).

## Ограничения

- Тествано само на CPU с мъничък модел със случайни тегла. 4-bit пътят (bitsandbytes) и реалното качество не са пускани.
- Един набор, един домейн (филми); резултатът може да не се пренася към ревюта на продукти.
- Сравнението е при един seed и без търсене на хиперпараметри.
