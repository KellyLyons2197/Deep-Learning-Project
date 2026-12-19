# Reading the Fed's Tone: Hawkish/Dovish Classification of FOMC Communications

Final project for Applied Deep Learning & AI (Fall 2026), Kelly Lyons.

Federal Reserve statements move markets, but their policy stance is often subtle:
a sentence can sound positive about the economy and still signal *tighter* policy.
This project fine-tunes a transformer (RoBERTa) to label sentences from FOMC
statements, minutes and press conferences as **hawkish** (leaning toward tighter
policy), **dovish** (leaning toward looser policy) or **neutral**, compares it with
two baselines, and tests whether it still works on new 2024-2026 statements.

**To run the demo: see [How to run (step by step)](#how-to-run-step-by-step)** -
no GPU needed, about 10 minutes.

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

## How to run (step by step)

Everything below runs on a normal laptop (Mac, Windows or Linux). **No GPU and no
retraining are needed**: the fine-tuned model is downloaded automatically from
the Hugging Face Hub ([kjl2197/fed-tone-roberta](https://huggingface.co/kjl2197/fed-tone-roberta)).
Total time: about 10 minutes, mostly downloads.

### Step 1. Install uv (skip if you already have it)

[uv](https://docs.astral.sh/uv/) manages Python and all packages for this project.
It also installs the right Python version (3.12+) by itself.

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Close and reopen the terminal afterwards, then check: `uv --version`

### Step 2. Get the code

```bash
git clone https://github.com/KellyLyons2197/Deep-Learning-Project.git
cd Deep-Learning-Project
```

### Step 3. Install the dependencies

```bash
uv sync
```

This creates a local virtual environment (`.venv/`) with PyTorch, transformers,
Streamlit, etc. It takes 2-5 minutes the first time (PyTorch is large).

### Step 4. Start the demo app

```bash
uv run streamlit run app.py
```

Your browser opens at **http://localhost:8501** (if not, open the URL printed in
the terminal). The first time, the app shows *"Loading the model..."* while it
downloads the model (~500 MB, about a minute); after that it starts instantly.
To stop the app, press **Ctrl + C** in the terminal.

### Step 5. What to try in the app

1. **Try a statement** tab: the box is pre-filled with part of the September
   2025 FOMC statement (a rate cut). You should see a **tone score of about
   -0.25** (leaning dovish), with "...lower the target range..." labeled
   **dovish** and "Inflation has moved up..." labeled **hawkish**.
2. Replace the text with your own, e.g. *"The Committee decided to raise the
   target range for the federal funds rate. Inflation remains elevated."*
   The tone score should turn positive (hawkish).
3. Under **"Why did the model decide that?"**, pick a sentence to see which words
   drove the prediction (darker = more important).
4. Tick **"Also show the baselines"** to compare with TF-IDF and FinBERT (the
   first time, this downloads FinBERT, ~440 MB, and the original dataset).
5. **Model results** tab: results table and figures.
6. **Recent statements (2024-2026)** tab: pick a statement to see each sentence,
   my label, and every model's prediction.

### Troubleshooting

- **`uv: command not found`**: reopen the terminal after installing uv (Step 1).
- **Port already in use**: Streamlit then picks another port (e.g. 8502); open
  the URL printed in the terminal.
- **Model download fails**: check the internet connection and that
  https://huggingface.co/kjl2197/fed-tone-roberta opens in a browser. The app
  always prefers a local model in `models/roberta-base_lr2e-05_bs16/` if one
  exists, so training it yourself (below) also works.

## Reproduce the results (optional)

All results are already committed in `results/`, so this is only needed to
re-create them. Re-running a script overwrites its result file
(`train.py` also appends a row to `results/experiments.csv`).

**On a laptop (CPU is fine):**

```bash
uv run python src/data.py              # download the dataset into data/raw/
uv run python src/baseline_tfidf.py    # baseline 1 -> results/tfidf.json
uv run python src/baseline_finbert.py  # baseline 2 -> results/finbert.json
uv run python src/plots.py             # figures -> results/figures/, results/summary.csv
uv run python src/evaluate_recent.py --model-dir kjl2197/fed-tone-roberta
                                       # 2024-2026 test set -> results/recent.json
```

(`evaluate_recent.py` uses the local model by default; `--model-dir` points it
at the Hugging Face copy instead.)

**Fine-tuning needs a GPU.** I used a free Google Colab T4 (Runtime -> Change
runtime type -> T4 GPU), about 10 minutes per run. Colab already has PyTorch and
transformers installed, so in a notebook:

```python
!git clone https://github.com/KellyLyons2197/Deep-Learning-Project.git
%cd /content/Deep-Learning-Project
!python src/data.py
!python src/train.py --model roberta-base --lr 2e-5 --save-model   # best model
!python src/train.py --model roberta-base --lr 1e-5
!python src/train.py --model roberta-base --lr 5e-5
!python src/train.py --model distilroberta-base --lr 2e-5
```

Each run writes `results/runs/<run>.json` (per-split metrics and per-epoch
history). `--save-model` saves the first split's model to
`models/roberta-base_lr2e-05_bs16/` (not committed; too large for git).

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
