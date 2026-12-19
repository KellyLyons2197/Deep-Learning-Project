"""Make the result figures for the report and the app.

Reads results/tfidf.json, results/finbert.json and results/runs/*.json
and writes PNGs to results/figures/ plus a summary table results/summary.csv.

    uv run python src/plots.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIG_DIR = RESULTS / "figures"
BEST_RUN = "roberta-base_lr2e-05_bs16"
LABELS = ["dovish", "hawkish", "neutral"]

# Colors (validated categorical palette, light mode) + neutral grays
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, TEXT, TEXT_2, GRID = "#b4b4b4", "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT_2,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlecolor": TEXT,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "legend.frameon": False,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def fmt_lr(lr: float) -> str:
    return f"{lr:.0e}".replace("e-0", "e-")


def pretty_name(run: dict) -> str:
    args = run["args"]
    model = {"roberta-base": "RoBERTa-base", "distilroberta-base": "DistilRoBERTa",
             "roberta-large": "RoBERTa-large"}.get(args["model"], args["model"])
    return f"{model} (lr {fmt_lr(args['lr'])})"


def collect() -> tuple[pd.DataFrame, dict]:
    rows, runs = [], {}
    for name, label, kind in [("tfidf.json", "TF-IDF + logistic regression", "baseline"),
                              ("finbert.json", "FinBERT, zero-shot", "baseline")]:
        s = load(RESULTS / name)["summary"]
        rows.append({"model": label, "kind": kind, "lr": None,
                     "macro_f1": s["macro_f1"]["mean"], "macro_f1_std": s["macro_f1"]["std"],
                     "weighted_f1": s["weighted_f1"]["mean"], "accuracy": s["accuracy"]["mean"],
                     "val_macro_f1": None})
    for path in sorted((RESULTS / "runs").glob("*.json")):
        run = load(path)
        runs[run["run_name"]] = run
        s = run["summary"]
        val = np.mean([v["best_val_macro_f1"] for v in run["per_seed"].values()])
        rows.append({"model": pretty_name(run), "kind": "fine-tuned", "lr": run["args"]["lr"],
                     "run_name": run["run_name"],
                     "macro_f1": s["macro_f1"]["mean"], "macro_f1_std": s["macro_f1"]["std"],
                     "weighted_f1": s["weighted_f1"]["mean"], "accuracy": s["accuracy"]["mean"],
                     "val_macro_f1": val})
    df = pd.DataFrame(rows).sort_values("macro_f1").reset_index(drop=True)
    return df, runs


def model_comparison(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.6))
    y = np.arange(len(df))
    best = df["macro_f1"].idxmax()
    colors = [BLUE if i == best else GRAY for i in range(len(df))]
    ax.barh(y, df["macro_f1"], xerr=df["macro_f1_std"], height=0.6, color=colors,
            error_kw={"ecolor": TEXT_2, "elinewidth": 1, "capsize": 3})
    for i, (v, s) in enumerate(zip(df["macro_f1"], df["macro_f1_std"])):
        ax.text(v + s + 0.008, i, f"{v:.3f}", va="center", fontsize=9,
                color=TEXT, fontweight="bold" if i == best else "normal")
    ax.set_yticks(y, df["model"])
    ax.set_xlim(0, 0.8)
    ax.set_xlabel("Test macro-F1 (mean of 3 splits, bars = ±1 std)")
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("Fine-tuned RoBERTa beats both baselines", loc="left")
    fig.savefig(FIG_DIR / "model_comparison.png")
    plt.close(fig)


def lr_comparison(df: pd.DataFrame) -> None:
    sub = df[df["run_name"].fillna("").str.startswith("roberta-base_")].sort_values("lr")
    if sub.empty:
        return
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    x = np.arange(len(sub))
    ax.errorbar(x - 0.06, sub["macro_f1"], yerr=sub["macro_f1_std"], fmt="o", ms=8,
                color=BLUE, ecolor=BLUE, elinewidth=2, capsize=4, label="Test (±1 std)")
    ax.plot(x + 0.06, sub["val_macro_f1"], "s", ms=8, color=ORANGE, label="Validation (best epoch)")
    for xi, v in zip(x, sub["macro_f1"]):
        ax.text(xi - 0.14, v, f"{v:.3f}", ha="right", va="center", fontsize=9, color=TEXT)
    ax.set_xticks(x, [fmt_lr(lr) for lr in sub["lr"]])
    ax.set_xlim(-0.6, len(sub) - 0.4)
    ax.set_xlabel("Learning rate (RoBERTa-base)")
    ax.set_ylabel("Macro-F1 (mean of 3 splits)")
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left")
    ax.set_title("2e-5 is best on validation and test", loc="left")
    fig.savefig(FIG_DIR / "lr_comparison.png")
    plt.close(fig)


def learning_curves(run: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.4))
    for color, (seed, res) in zip([BLUE, ORANGE, AQUA], run["per_seed"].items()):
        hist = pd.DataFrame(res["history"])
        ax1.plot(hist["epoch"], hist["train_loss"], "-o", lw=2, ms=4, color=color,
                 label=f"split {seed}")
        ax2.plot(hist["epoch"], hist["val_macro_f1"], "-o", lw=2, ms=4, color=color)
        best = hist.loc[hist["val_macro_f1"].idxmax()]
        ax2.plot(best["epoch"], best["val_macro_f1"], "o", ms=11, mfc="none",
                 mec=color, mew=2)
    ax1.set_title("Training loss keeps falling...", loc="left")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-entropy loss")
    ax1.legend()
    ax2.set_title("...but validation F1 levels off", loc="left")
    ax2.set_xlabel("Epoch  (circle = best epoch, kept by early stopping)")
    ax2.set_ylabel("Validation macro-F1")
    for ax in (ax1, ax2):
        ax.grid(True, color=GRID)
        ax.set_axisbelow(True)
    fig.suptitle(f"Learning curves: {pretty_name(run)}", x=0.01, ha="left",
                 fontweight="bold", color=TEXT)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "learning_curves.png")
    plt.close(fig)


def confusion(run: dict) -> None:
    cm = sum(np.array(r["confusion_matrix"]) for r in run["per_seed"].values())
    row_pct = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{row_pct[i, j]:.0%}\n({cm[i, j]})", ha="center", va="center",
                    fontsize=10, color="white" if row_pct[i, j] > 0.5 else TEXT)
    ax.set_xticks(range(3), LABELS)
    ax.set_yticks(range(3), LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"Confusion matrix, {pretty_name(run)}\n(all 3 test splits, row %)",
                 loc="left", fontsize=11)
    fig.savefig(FIG_DIR / "confusion_matrix.png")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df, runs = collect()
    metrics = ["macro_f1", "macro_f1_std", "weighted_f1", "accuracy", "val_macro_f1"]
    df[metrics] = df[metrics].round(4)
    df.drop(columns=["kind"]).to_csv(RESULTS / "summary.csv", index=False)
    print(df[["model", "macro_f1", "macro_f1_std", "val_macro_f1"]].round(3).to_string(index=False))

    model_comparison(df)
    lr_comparison(df)
    if BEST_RUN in runs:
        learning_curves(runs[BEST_RUN])
        confusion(runs[BEST_RUN])
    print(f"\nsaved figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
