# qlora-bulgarian-sentiment

Fine-tuning Qwen2.5-1.5B-Instruct with QLoRA on Bulgarian movie reviews (positive / negative), on a free Colab T4. Compared against TF-IDF + logistic regression and zero/few-shot prompting.

Dataset: [DGurgurov/bulgarian_sa](https://huggingface.co/datasets/DGurgurov/bulgarian_sa)

## Run

Open `llm_lora_sentiment.ipynb` in Colab with a T4 GPU.

Tests run on CPU with a tiny random model:

```bash
pip install -r requirements-ci.txt
pytest
```

## Results

| model | accuracy | macro F1 |
|---|---|---|
| TF-IDF + LogReg | | |
| zero-shot | | |
| few-shot (k=4) | | |
| QLoRA | | |
