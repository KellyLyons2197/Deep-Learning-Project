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

| Model | Macro-F1 (mean of 3 splits) |
|---|---|
| TF-IDF + logistic regression | _fill in_ |
