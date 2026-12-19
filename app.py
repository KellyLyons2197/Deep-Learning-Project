"""Streamlit demo: classify the policy tone of Federal Reserve statements.

    uv run streamlit run app.py

Uses the fine-tuned model in models/roberta-base_lr2e-05_bs16/ if it exists
(created by `python src/train.py --model roberta-base --lr 2e-5 --save-model`);
otherwise downloads the same model from the Hugging Face Hub (HF_MODEL_ID).
"""

import html
import json
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from data import LABEL_NAMES, SEEDS, download, load_split  # noqa: E402
from prepare_recent import split_sentences  # noqa: E402

HF_MODEL_ID = "HF_USERNAME/fed-tone-roberta"  # <- replace with your Hugging Face repo
LOCAL_MODEL_DIR = Path(os.environ.get("FED_MODEL_DIR", ROOT / "models" / "roberta-base_lr2e-05_bs16"))
MODEL_SOURCE = str(LOCAL_MODEL_DIR) if (LOCAL_MODEL_DIR / "config.json").exists() else HF_MODEL_ID
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
COLORS = {"dovish": "#257de0", "hawkish": "#f47230", "neutral": "#8c8c8c"}

EXAMPLE = (
    "Recent indicators suggest that growth of economic activity moderated in the first half "
    "of the year. Job gains have slowed, and the unemployment rate has edged up but remains low. "
    "Inflation has moved up and remains somewhat elevated. In support of its goals and in light of "
    "the shift in the balance of risks, the Committee decided to lower the target range for the "
    "federal funds rate by 1/4 percentage point."
)

st.set_page_config(page_title="Fed Tone Classifier", layout="wide")


# ---------------------------------------------------------------- models
@st.cache_resource
def load_roberta():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_SOURCE)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_SOURCE).eval()
    return tok, model


@st.cache_resource
def load_tfidf():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    download()
    train, _ = load_split(SEEDS[0])
    pipe = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    )
    return pipe.fit(train["sentence"], train["label"])


@st.cache_resource
def load_finbert():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from baseline_finbert import MODEL_NAME
    return (AutoTokenizer.from_pretrained(MODEL_NAME),
            AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).eval())


@torch.no_grad()
def roberta_probs(texts: list[str]) -> torch.Tensor:
    tok, model = load_roberta()
    out = []
    for i in range(0, len(texts), 32):
        enc = tok(texts[i : i + 32], padding=True, truncation=True, max_length=128,
                  return_tensors="pt")
        out.append(torch.softmax(model(**enc).logits, dim=-1))
    return torch.cat(out)


def word_importance(sentence: str, label_id: int) -> list[tuple[str, float]]:
    """Occlusion: drop each word in turn and see how much the probability of the
    predicted label falls. Big drop = that word pushed the model toward its answer."""
    words = sentence.split()
    variants = [" ".join(words[:i] + words[i + 1 :]) for i in range(len(words))]
    probs = roberta_probs([sentence] + variants)[:, label_id]
    return [(w, float(probs[0] - p)) for w, p in zip(words, probs[1:])]


def highlight(scored: list[tuple[str, float]], color: str) -> str:
    top = max((s for _, s in scored), default=0) or 1.0
    spans = []
    for word, score in scored:
        alpha = max(0.0, score) / top
        style = f"background-color: {color}{int(alpha * 200):02x}; padding: 2px 3px; border-radius: 4px;"
        spans.append(f'<span style="{style}">{html.escape(word)}</span>')
    return " ".join(spans)


def label_chip(label: str) -> str:
    return (f'<span style="background:{COLORS[label]}; color:white; padding:3px 10px; '
            f'border-radius:12px; font-weight:600;">{label}</span>')


# ---------------------------------------------------------------- layout
st.title("Reading the Fed's tone")
st.caption("Fine-tuned RoBERTa classifies each sentence of a Federal Reserve statement as "
           "**hawkish** (leaning toward tighter policy), **dovish** (leaning toward looser "
           "policy) or **neutral**. Trained on the Trillion Dollar Words dataset (Shah et al., 2023).")

tab_try, tab_results, tab_recent = st.tabs(
    ["Try a statement", "Model results", "Recent statements (2024-2026)"])

with tab_try:
    try:
        with st.spinner("Loading the model (first run downloads it, ~500 MB)..."):
            load_roberta()
    except Exception as e:
        st.error(f"Could not load the model from `{MODEL_SOURCE}` ({e}).\n\n"
                 "Either train it locally (`python src/train.py --model roberta-base "
                 "--lr 2e-5 --save-model`) or check HF_MODEL_ID in app.py.")
        st.stop()

    text = st.text_area("Paste an FOMC statement or a few sentences", EXAMPLE, height=160)
    compare = st.checkbox("Also show the baselines (TF-IDF and FinBERT)")
    sentences = [s for s in split_sentences(text) if len(s.split()) >= 3]

    if sentences:
        probs = roberta_probs(sentences)
        preds = [LABEL_NAMES[i] for i in probs.argmax(dim=-1).tolist()]
        tone = float((probs[:, 1] - probs[:, 0]).mean())

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Tone score", f"{tone:+.2f}", help="Mean of P(hawkish) - P(dovish) over "
                  "sentences: -1 = fully dovish, +1 = fully hawkish")
        for col, lab in zip([c2, c3, c4], ["hawkish", "dovish", "neutral"]):
            col.metric(f"{lab.title()} sentences", preds.count(lab))

        table = pd.DataFrame({
            "sentence": sentences,
            "RoBERTa": preds,
            "confidence": probs.max(dim=-1).values.numpy(),
            "P(dovish)": probs[:, 0].numpy(),
            "P(hawkish)": probs[:, 1].numpy(),
            "P(neutral)": probs[:, 2].numpy(),
        })
        if compare:
            table["TF-IDF"] = [LABEL_NAMES[i] for i in load_tfidf().predict(sentences)]
            from baseline_finbert import predict as finbert_predict
            fb_tok, fb_model = load_finbert()
            table["FinBERT"] = [LABEL_NAMES[i] for i in
                                finbert_predict(sentences, fb_tok, fb_model, "cpu")]
        prob_col = st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")
        st.dataframe(table, hide_index=True, width="stretch",
                     column_config={"sentence": st.column_config.TextColumn(width="large"),
                                    "confidence": prob_col, "P(dovish)": prob_col,
                                    "P(hawkish)": prob_col, "P(neutral)": prob_col})

        st.subheader("Why did the model decide that?")
        idx = st.selectbox("Pick a sentence", range(len(sentences)),
                           format_func=lambda i: f"{i + 1}. {sentences[i][:90]}")
        label = preds[idx]
        st.markdown(f"Prediction: {label_chip(label)} &nbsp; ({float(probs[idx].max()):.0%} "
                    f"confident)", unsafe_allow_html=True)
        scores = word_importance(sentences[idx], probs[idx].argmax().item())
        st.markdown(f'<div style="line-height:2.2; font-size:1.05rem;">'
                    f'{highlight(scores, COLORS[label])}</div>', unsafe_allow_html=True)
        st.caption("Darker = removing that word lowers the model's confidence in its "
                   "prediction the most (occlusion).")
    else:
        st.info("Enter at least one sentence.")

with tab_results:
    summary_path = RESULTS / "summary.csv"
    if summary_path.exists():
        st.subheader("Test macro-F1 on the original dataset (1996-2022, mean of 3 splits)")
        summary = pd.read_csv(summary_path)
        st.dataframe(summary[["model", "macro_f1", "macro_f1_std", "weighted_f1", "accuracy",
                              "val_macro_f1"]].sort_values("macro_f1", ascending=False),
                     hide_index=True, width="stretch")
    figs = [("model_comparison.png", "Model comparison"), ("lr_comparison.png", "Learning rate"),
            ("learning_curves.png", "Learning curves"), ("confusion_matrix.png", "Confusion matrix")]
    cols = st.columns(2)
    for i, (name, caption) in enumerate(figs):
        if (FIGURES / name).exists():
            cols[i % 2].image(str(FIGURES / name), caption=caption, width="stretch")
    if not FIGURES.exists():
        st.info("Run `uv run python src/plots.py` to create the result figures.")

with tab_recent:
    recent_json, recent_csv = RESULTS / "recent.json", RESULTS / "recent_predictions.csv"
    if recent_json.exists() and recent_csv.exists():
        res = json.loads(recent_json.read_text())
        st.subheader(f"Do the models still work on new Fed language? ({res['n_sentences']} "
                     "hand-labeled sentences)")
        rows = [{"model": name, "recent macro-F1": m["macro_f1"],
                 "original macro-F1": m.get("original_macro_f1")}
                for name, m in res["models"].items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        if "llm_vs_me" in res:
            st.caption(f"LLM-suggested vs. my final labels: "
                       f"{res['llm_vs_me']['agreement']:.0%} agreement, "
                       f"Cohen's kappa {res['llm_vs_me']['cohen_kappa']:.2f}")
        preds = pd.read_csv(recent_csv)
        date = st.selectbox("Statement", sorted(preds["date"].unique(), reverse=True))
        show = preds[preds["date"] == date][["sentence", "label", "pred_roberta"] +
                                            [c for c in ["pred_finbert", "pred_tfidf"]
                                             if c in preds]]
        show = show.assign(roberta_correct=show["pred_roberta"] == show["label"])
        st.dataframe(show, hide_index=True, width="stretch")
    else:
        st.info("Run `uv run python src/evaluate_recent.py` to create these results.")