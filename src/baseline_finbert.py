"""Baseline 2: off-the-shelf FinBERT (no fine-tuning on our data).

FinBERT (ProsusAI/finbert) is a financial *sentiment* model: it predicts
positive / negative / neutral. It was never trained on hawkish/dovish labels,
so we map its outputs with a simple rule:

    positive -> hawkish   (strong economy / rising prices -> tighter policy)
    negative -> dovish    (weak economy -> looser policy)
    neutral  -> neutral

This mapping is deliberately naive. The point of this baseline is to show
how far plain financial sentiment is from monetary-policy stance.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from baseline_tfidf import evaluate
from data import LABEL_NAMES, SEEDS, download, load_split

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
MODEL_NAME = "ProsusAI/finbert"
SENTIMENT_TO_STANCE = {"positive": 1, "negative": 0, "neutral": 2}


@torch.no_grad()
def predict(sentences, tokenizer, model, device, batch_size=32) -> list[int]:
    id2label = model.config.id2label
    preds = []
    for i in range(0, len(sentences), batch_size):
        batch = tokenizer(
            sentences[i : i + batch_size],
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(device)
        logits = model(**batch).logits
        for idx in logits.argmax(dim=-1).tolist():
            preds.append(SENTIMENT_TO_STANCE[id2label[idx].lower()])
    return preds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    download()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).to(device)
    model.eval()

    per_seed = {}
    for seed in SEEDS:
        _, test = load_split(seed)
        preds = predict(test["sentence"].tolist(), tokenizer, model, device, args.batch_size)
        per_seed[seed] = evaluate(test["label"], preds)
        print(
            f"seed {seed}: accuracy={per_seed[seed]['accuracy']:.3f} "
            f"macro-F1={per_seed[seed]['macro_f1']:.3f}"
        )

    summary = {}
    for metric in ["accuracy", "macro_f1", "weighted_f1"]:
        values = [per_seed[s][metric] for s in SEEDS]
        summary[metric] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
    print(f"\nmean over 3 seeds: macro-F1={summary['macro_f1']['mean']:.3f}")

    RESULTS_DIR.mkdir(exist_ok=True)
    out = {
        "model": "finbert_zero_shot",
        "hf_model": MODEL_NAME,
        "mapping": SENTIMENT_TO_STANCE,
        "labels": LABEL_NAMES,
        "summary": summary,
        "per_seed": {str(s): v for s, v in per_seed.items()},
    }
    (RESULTS_DIR / "finbert.json").write_text(json.dumps(out, indent=2))
    print(f"saved {RESULTS_DIR / 'finbert.json'}")


if __name__ == "__main__":
    main()
