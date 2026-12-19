# Classifying the Policy Tone of Federal Reserve Communications

Fine-tuning a transformer to label sentences from FOMC statements, minutes and
press conferences as **hawkish**, **dovish** or **neutral**, compared against
simpler baselines.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python src/data.py            # downloads the dataset into data/raw/
uv run python src/baseline_tfidf.py  # TF-IDF + logistic regression baseline
```

## Data

Shah, A., Paturi, S., & Chava, S. (2023). *Trillion Dollar Words: A New Financial
Dataset, Task & Market Analysis.* ACL 2023.
Data: https://github.com/gtfintechlab/fomc-hawkish-dovish (CC BY-NC 4.0)

Labels: 0 = dovish, 1 = hawkish, 2 = neutral. Results are averaged over the
authors' three train/test splits.

## Results

| Model | Macro-F1 (mean ± std, 3 splits) |
|---|---|
| FinBERT, zero-shot (sentiment mapped to stance) | 0.467 |
| TF-IDF + logistic regression | 0.580 ± 0.004 |
| DistilRoBERTa, fine-tuned (lr 2e-5) | 0.629 ± 0.017 |
| RoBERTa-base, fine-tuned (lr 5e-5) | 0.641 ± 0.037 |
| RoBERTa-base, fine-tuned (lr 1e-5) | 0.657 ± 0.010 |
| **RoBERTa-base, fine-tuned (lr 2e-5)** | **0.668 ± 0.008** |

Learning rate chosen by validation macro-F1 (2e-5: 0.700 vs 0.677 / 0.687).
