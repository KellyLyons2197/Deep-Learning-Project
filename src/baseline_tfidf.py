"""Baseline 1: TF-IDF features + logistic regression.

This is a "traditional" sparse bag-of-words model. It only sees which words
(and word pairs) appear, not their context, so it is the baseline the
fine-tuned transformer has to beat.
"""

import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline

from data import LABEL_NAMES, SEEDS, download, load_split

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def evaluate(y_true, y_pred) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
    }


def main() -> None:
    download()
    per_seed = {}
    for seed in SEEDS:
        train, test = load_split(seed)
        model = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
            LogisticRegression(max_iter=1000, class_weight="balanced"),
        )
        model.fit(train["sentence"], train["label"])
        preds = model.predict(test["sentence"])
        per_seed[seed] = evaluate(test["label"], preds)
        print(
            f"seed {seed}: accuracy={per_seed[seed]['accuracy']:.3f} "
            f"macro-F1={per_seed[seed]['macro_f1']:.3f} "
            f"weighted-F1={per_seed[seed]['weighted_f1']:.3f}"
        )

    summary = {}
    for metric in ["accuracy", "macro_f1", "weighted_f1"]:
        values = [per_seed[s][metric] for s in SEEDS]
        summary[metric] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
    print(
        f"\nmean over 3 seeds: macro-F1={summary['macro_f1']['mean']:.3f} "
        f"(+/- {summary['macro_f1']['std']:.3f}), "
        f"weighted-F1={summary['weighted_f1']['mean']:.3f}"
    )

    RESULTS_DIR.mkdir(exist_ok=True)
    out = {
        "model": "tfidf_logreg",
        "labels": LABEL_NAMES,
        "summary": summary,
        "per_seed": {str(s): v for s, v in per_seed.items()},
    }
    (RESULTS_DIR / "tfidf.json").write_text(json.dumps(out, indent=2))
    print(f"saved {RESULTS_DIR / 'tfidf.json'}")


if __name__ == "__main__":
    main()
