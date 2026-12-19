# Reading the Fed's Tone: Hawkish/Dovish Classification of FOMC Communications

Final project for Applied Deep Learning & AI (Fall 2026), Kelly Lyons.

Federal Reserve statements move markets, but their policy stance is often subtle:
a sentence can sound positive about the economy and still signal *tighter* policy.
This project fine-tunes a transformer (RoBERTa) to label sentences from FOMC
statements, minutes and press conferences as **hawkish** (leaning toward tighter
policy), **dovish** (leaning toward looser policy) or **neutral**, compares it with
two baselines, and tests whether it still works on new 2024-2026 statements.

![Model comparison](results/figures/model_comparison.png)

## Results

Test macro-F1 on the original dataset (1996-2022), mean ± std over the authors'
three train/test splits:

| Model | Macro-F1 |
|---|---|
| FinBERT, zero-shot (financial sentiment mapped to stance) | 0.467 ± 0.007 |
| TF-IDF + logistic regression | 0.580 ± 0.004 |
| DistilRoBERTa, fine-tuned (lr 2e-5) | 0.629 ± 0.017 |
| RoBERTa-base, fine-tuned (lr 5e-5) | 0.641 ± 0.037 |
| RoBERTa-base, fine-tuned (lr 1e-5) | 0.657 ± 0.010 |
| **RoBERTa-base, fine-tuned (lr 2e-5)** | **0.668 ± 0.008** |

The learning rate was chosen by validation macro-F1 (2e-5: 0.700, vs 0.677 for
1e-5 and 0.687 for 5e-5).

**New data (2024-2026).** I built a small test set from 6 recent FOMC statements
(68 sentences), labeled with LLM assistance and checked by hand
(79% agreement with the LLM, Cohen's kappa 0.67):

| Model | Recent macro-F1 | Original macro-F1 |
|---|---|---|
| TF-IDF | 0.558 | 0.584 |
| FinBERT (zero-shot) | 0.711 | 0.457 |
| RoBERTa-base (fine-tuned) | 0.639 | 0.670 |

RoBERTa held up on unseen language (-0.03). FinBERT did much better on recent
statements than on the original data, likely because recent hawkish sentences
use "strong economy" wording that plain sentiment also catches. The recent set is
small and contains repeated boilerplate, so small differences are not reliable.

## Quick start: run the demo

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12+.

```bash
git clone https://github.com/KellyLyons2197/Deep-Learning-Project.git
cd Deep-Learning-Project
uv sync
uv run streamlit run app.py
```

The app opens at http://localhost:8501. On first run it downloads the fine-tuned
model (~500 MB) from the Hugging Face Hub:
[HF_USERNAME/fed-tone-roberta](https://huggingface.co/HF_USERNAME/fed-tone-roberta).
No GPU is needed for the demo.

The app has three tabs:
- **Try a statement**: paste any Fed statement; get a label and confidence per
  sentence, an overall tone score (-1 dovish to +1 hawkish), and the words that
  drove each prediction (occlusion: drop each word, measure the confidence change).
- **Model results**: the results table and figures.
- **Recent statements (2024-2026)**: per-sentence predictions on the new test set.

## Reproduce the results

```bash
uv run python src/data.py              # download the dataset into data/raw/
uv run python src/baseline_tfidf.py    # baseline 1 -> results/tfidf.json
uv run python src/baseline_finbert.py  # baseline 2 -> results/finbert.json
```

Fine-tuning needs a GPU (I used a free Google Colab T4, about 10 minutes per run):

```bash
python src/train.py --model roberta-base --lr 2e-5 --save-model   # best model
python src/train.py --model roberta-base --lr 1e-5
python src/train.py --model roberta-base --lr 5e-5
python src/train.py --model distilroberta-base --lr 2e-5
```

Each run writes `results/runs/<run>.json` (per-split metrics and per-epoch
history) and adds a row to `results/experiments.csv`. `--save-model` saves the
first split's model to `models/` (not committed; too large for git).

```bash
uv run python src/plots.py              # figures -> results/figures/, summary.csv
uv run python src/prepare_recent.py     # recent statements -> data/recent_fomc.csv
uv run python src/evaluate_recent.py    # score models on the recent set
```

## Methods

- **Data split:** the authors' three random train/test splits (1,903 / 476
  sentences); 10% of each training set is held out for validation.
- **Training:** plain PyTorch loop (`src/train.py`): AdamW, weight decay 0.01,
  linear warmup/decay, gradient clipping, batch size 16, max 8 epochs, early
  stopping on validation macro-F1 (patience 2); the best epoch's weights are kept.
- **Metric:** macro-F1 (each class counts equally; neutral is ~49% of the data),
  also reporting weighted-F1 and accuracy.

## Repository structure

```
app.py                     Streamlit demo
src/data.py                download + load the dataset
src/baseline_tfidf.py      TF-IDF + logistic regression baseline
src/baseline_finbert.py    zero-shot FinBERT baseline
src/train.py               RoBERTa fine-tuning (plain PyTorch loop)
src/plots.py               result figures
src/prepare_recent.py      split recent statements into sentences
src/evaluate_recent.py     evaluate all models on the 2024-2026 set
data/recent/               raw text of 6 FOMC statements (2024-2026)
data/recent_fomc.csv       recent sentences with LLM and hand-checked labels
results/                   metrics (JSON/CSV) and figures
notes/agent_log.md         log of how I used coding agents
```

## Data and citations

- Shah, A., Paturi, S., & Chava, S. (2023). *Trillion Dollar Words: A New Financial
  Dataset, Task & Market Analysis.* ACL 2023.
  Data: https://github.com/gtfintechlab/fomc-hawkish-dovish (CC BY-NC 4.0).
- FOMC statements (2024-2026): Board of Governors of the Federal Reserve System,
  https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm
- FinBERT: Araci, D. (2019). *FinBERT: Financial Sentiment Analysis with
  Pre-trained Language Models.* Model: `ProsusAI/finbert`.
- RoBERTa: Liu, Y., et al. (2019). *RoBERTa: A Robustly Optimized BERT
  Pretraining Approach.*

Because the training data is CC BY-NC 4.0, the fine-tuned model is for
non-commercial use.
