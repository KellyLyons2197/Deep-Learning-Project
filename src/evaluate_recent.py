"""Test the models on recent FOMC statements (2024-2026) that none of them saw
during training. The original dataset ends in 2022, so this checks whether the
models still work on newer Fed language.

Input:  data/recent_fomc.csv  (hand-checked labels in the `label` column and
        the LLM's suggested labels in `llm_label`)
        models/roberta-base_lr2e-05_bs16/  (saved by train.py --save-model)
Output: results/recent.json              (scores for every model)
        results/recent_predictions.csv   (every sentence with every model's prediction)

Runs fine on a laptop CPU (only ~70 sentences):
    uv run python src/evaluate_recent.py
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score
from sklearn.pipeline import make_pipeline
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from baseline_tfidf import evaluate
from data import LABEL_NAMES, SEEDS, download, load_split

ROOT = Path(__file__).resolve().parent.parent
RECENT_CSV = ROOT / "data" / "recent_fomc.csv"
DEFAULT_MODEL_DIR = ROOT / "models" / "roberta-base_lr2e-05_bs16"
RESULTS = ROOT / "results"
NAME_TO_ID = {name: i for i, name in LABEL_NAMES.items()}
SEED = SEEDS[0]  # the saved RoBERTa model was trained on this split


def load_recent() -> pd.DataFrame:
    df = pd.read_csv(RECENT_CSV)
    for col in ["label", "llm_label"]:
        df[col] = df[col].astype(str).str.strip().str.lower()
    unlabeled = ~df["label"].isin(NAME_TO_ID)
    if unlabeled.any():
        raise SystemExit(
            f"{unlabeled.sum()} rows have no valid `label` (dovish/hawkish/neutral), e.g. "
            f"rows {list(df.index[unlabeled][:5])}. Finish labeling first."
        )
    df["y"] = df["label"].map(NAME_TO_ID)
    return df


@torch.no_grad()
def transformer_predict(model_dir, sentences) -> tuple[list[int], list[list[float]]]:
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
    preds, probs = [], []
    for i in range(0, len(sentences), 32):
        enc = tokenizer(sentences[i : i + 32], padding=True, truncation=True,
                        max_length=128, return_tensors="pt")
        p = torch.softmax(model(**enc).logits, dim=-1)
        preds.extend(p.argmax(dim=-1).tolist())
        probs.extend(p.tolist())
    return preds, probs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--skip-finbert", action="store_true")
    args = parser.parse_args()

    df = load_recent()
    sentences = df["sentence"].tolist()
    print(f"{len(df)} recent sentences, label counts: {df['label'].value_counts().to_dict()}")
    download()
    train, _ = load_split(SEED)
    original = {}  # same models' scores on the original (1996-2022) test split
    preds = {}

    # 1. TF-IDF baseline, trained on the same split as the saved RoBERTa
    tfidf = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    )
    tfidf.fit(train["sentence"], train["label"])
    preds["tfidf"] = tfidf.predict(sentences).tolist()
    original["tfidf"] = json.loads((RESULTS / "tfidf.json").read_text())["per_seed"][str(SEED)]

    # 2. FinBERT zero-shot
    if not args.skip_finbert:
        from baseline_finbert import MODEL_NAME, predict as finbert_predict
        tok = AutoTokenizer.from_pretrained(MODEL_NAME)
        fb = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).eval()
        preds["finbert"] = finbert_predict(sentences, tok, fb, "cpu")
        original["finbert"] = json.loads((RESULTS / "finbert.json").read_text())["per_seed"][str(SEED)]

    # 3. Fine-tuned RoBERTa
    preds["roberta"], probs = transformer_predict(args.model_dir, sentences)
    run_name = Path(args.model_dir).name
    run_file = RESULTS / "runs" / f"{run_name}.json"
    if run_file.exists():
        original["roberta"] = json.loads(run_file.read_text())["per_seed"][str(SEED)]

    # 4. The LLM's suggested labels, scored against my checked labels
    llm_ok = df["llm_label"].isin(NAME_TO_ID)
    if llm_ok.all():
        preds["llm"] = df["llm_label"].map(NAME_TO_ID).tolist()

    results = {"n_sentences": len(df), "label_counts": df["label"].value_counts().to_dict(),
               "split_seed": SEED, "models": {}}
    print(f"\n{'model':<10} {'recent macro-F1':>16} {'original macro-F1':>18}")
    for name, p in preds.items():
        m = evaluate(df["y"], p)
        if name in original:
            m["original_macro_f1"] = original[name]["macro_f1"]
        results["models"][name] = m
        orig = f"{m['original_macro_f1']:.3f}" if "original_macro_f1" in m else "-"
        print(f"{name:<10} {m['macro_f1']:>16.3f} {orig:>18}")

    if "llm" in preds:
        agree = (df["llm_label"] == df["label"]).mean()
        kappa = cohen_kappa_score(df["llm_label"], df["label"])
        results["llm_vs_me"] = {"agreement": agree, "cohen_kappa": kappa,
                                "n_changed": int((df["llm_label"] != df["label"]).sum())}
        print(f"\nI changed {results['llm_vs_me']['n_changed']} of {len(df)} LLM labels "
              f"(agreement {agree:.0%}, Cohen's kappa {kappa:.2f})")

    out = df.drop(columns="y").copy()
    for name, p in preds.items():
        if name != "llm":
            out[f"pred_{name}"] = [LABEL_NAMES[i] for i in p]
    for i, lab in LABEL_NAMES.items():
        out[f"roberta_p_{lab}"] = [round(pr[i], 3) for pr in probs]
    RESULTS.mkdir(exist_ok=True)
    out.to_csv(RESULTS / "recent_predictions.csv", index=False)
    (RESULTS / "recent.json").write_text(json.dumps(results, indent=2))
    print(f"\nsaved {RESULTS / 'recent.json'} and {RESULTS / 'recent_predictions.csv'}")


if __name__ == "__main__":
    main()
