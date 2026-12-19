# Coding agent log
One entry per session: what I asked for, what worked, what I had to fix.

## Data loading + TF-IDF baseline
- Tool: Claude
- Asked for: a data loader and a TF-IDF + logistic regression baseline for the FOMC hawkish/dovish dataset
- What worked:
  - Before writing code, I cloned the dataset repo and looked at the real file
    layout (24 train + 24 test Excel files: different sources and 3 random seeds).
    It picked the "combine" files and the 3-seed setup to match the paper, which
    I wouldn't have figured out as quickly on my own.
  - It ran both scripts itself before giving them to me, and reported the
    baseline score (macro-F1 ≈ 0.58), so I had a number to check against.
  - It respected that I commit my own code: so it gave me files to review and run on my own
    instead of pushing to my repo.
- What I fixed:
  - Files had to be reorganized on my local computer
  - Sandbox couldn't download from the web, so tested it with a clone copy of the data. I still need to confirm the downloaded step works on my machine

## FinBERT baseline + RoBERTa fine-tuning
- **Tool:** Claude for code; Google Colab (T4 GPU) to run it
- **Asked for:** a zero-shot FinBERT baseline and a fine-tuning script for RoBERTa
  with a plain PyTorch training loop (no Hugging Face Trainer), early stopping,
  and results saved for every run.
- **What worked:**
  - Claude's sandbox couldn't reach Hugging Face, so it couldn't load the real
    RoBERTa. Instead it built a tiny made-up model and tokenizer from the dataset
    and ran the whole training loop on it, including checking that early stopping
    triggers. Because of that, the first real run on Colab worked on the first try.
  - The script logs every run to results/experiments.csv and a JSON with per-epoch
    history, which made comparing learning rates easy.
  - It helped me interpret results, e.g. the "LOAD REPORT" warnings are expected
    (the new classification head starts random), and the lr 5e-5 run getting stuck
    at val F1 0.218 means it was predicting "neutral" for everything.
  - It reminded me to choose the learning rate by validation F1, not test F1.
- **What didn't work / what I fixed:**
  - `uv init` created a package scaffold (src/deep_learning_project/ plus a
    [build-system] section). That folder was never committed, so a fresh clone
    would have failed on `uv sync`. I removed the scaffold and set
    `package = false` in pyproject.toml.
  - My push was rejected because I had edited agent_log.md on the GitHub website.
    Fixed with `git pull --rebase`. Lesson: edit only locally, or pull first.
  - Downloaded files again didn't land in src/ automatically; I had to move them.
  - In Colab, I ran the clone cell twice, which made a nested
    Deep-Learning-Project/Deep-Learning-Project folder. I re-cloned once into /content.
- **Results:** FinBERT 0.467 < TF-IDF 0.580 < DistilRoBERTa 0.629 < RoBERTa-base
  0.668 (lr 2e-5, best on validation too).
- **What I reviewed:** read through the training loop in train.py:
  forward pass, loss, backward, optimizer step, early stopping
- **Takeaway:** the agent was strongest when it tested its own code before handing it over. Most of my problems were environment/workflow issues
  (git, uv, Colab), not the model code, and I still had to catch those myself