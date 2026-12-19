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
