"""Turn recent FOMC statements into a sentence-level CSV ready for labeling.

Input:  data/recent/YYYY-MM-DD.txt  (one FOMC statement per file, copied from
        federalreserve.gov -> Monetary Policy -> FOMC -> press releases)
Output: data/recent_fomc.csv with columns
        date, sentence_id, sentence, llm_label, label

Labeling (done by hand after running this script):
  llm_label = the label an LLM suggested (dovish / hawkish / neutral)
  label     = the final label after I checked it myself
Use the same definitions as the original dataset: hawkish = leaning toward
tighter policy (higher rates, worry about inflation), dovish = leaning toward
looser policy (lower rates, worry about growth/jobs), neutral = neither.

    uv run python src/prepare_recent.py
"""

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
IN_DIR = ROOT / "data" / "recent"
OUT_PATH = ROOT / "data" / "recent_fomc.csv"

# Lines that are procedural, not about policy tone
SKIP_PATTERNS = [
    r"^voting (for|against)",
    r"^for media inquiries",
    r"^implementation note",
    r"^for release at",
    r"^federal reserve issues fomc statement",
    r"^share$",
    r"^last update",
]
# Abbreviations whose period should not end a sentence
ABBREVIATIONS = ["U.S.", "e.g.", "i.e.", "Jr.", "Mr.", "Ms.", "Mrs.", "Dr.", "St."]
MIN_WORDS = 6


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    for abbr in ABBREVIATIONS:
        text = text.replace(abbr, abbr.replace(".", "<DOT>"))
    # middle initials like "Jerome H. Powell"
    text = re.sub(r"\b([A-Z])\.(?= [A-Z])", r"\1<DOT>", text)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'])", text)
    return [p.replace("<DOT>", ".").strip() for p in parts if p.strip()]


def keep(sentence: str) -> bool:
    lower = sentence.lower()
    if any(re.search(p, lower) for p in SKIP_PATTERNS):
        return False
    return len(sentence.split()) >= MIN_WORDS


def main() -> None:
    files = sorted(IN_DIR.glob("*.txt"))
    if not files:
        raise SystemExit(f"no .txt files found in {IN_DIR}")

    rows = []
    for path in files:
        date = path.stem
        # split paragraph by paragraph so a heading never merges into a sentence
        paragraphs = [p for p in re.split(r"\n\s*\n", path.read_text()) if p.strip()]
        paragraphs = [p for p in paragraphs if keep(p.strip())]  # drop procedural paragraphs
        sentences = [s for p in paragraphs for s in split_sentences(p) if keep(s)]
        for i, s in enumerate(sentences, 1):
            rows.append({"date": date, "sentence_id": f"{date}-{i:02d}", "sentence": s,
                         "llm_label": "", "label": ""})
        print(f"{date}: {len(sentences)} sentences")

    if OUT_PATH.exists():
        raise SystemExit(f"{OUT_PATH} already exists - delete it first if you want to "
                         "regenerate it (this protects labels you've already added)")
    pd.DataFrame(rows).to_csv(OUT_PATH, index=False)
    print(f"\nwrote {len(rows)} sentences to {OUT_PATH}")


if __name__ == "__main__":
    main()
