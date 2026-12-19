"""Fine-tune a pretrained transformer (RoBERTa) to classify FOMC sentences
as dovish (0) / hawkish (1) / neutral (2).

The training loop is written in plain PyTorch (no Hugging Face Trainer):
    forward pass -> cross-entropy loss -> loss.backward() -> optimizer.step()

For each of the 3 train/test splits:
  1. hold out 10% of the training set as a validation set
  2. train for up to --epochs epochs
  3. after each epoch, compute validation macro-F1; keep the best weights
  4. stop early if validation macro-F1 hasn't improved for --patience epochs
  5. evaluate the best weights on the test set

Example (on a GPU, e.g. Google Colab):
    python src/train.py --model roberta-base --lr 2e-5
"""

import argparse
import copy
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from baseline_tfidf import evaluate
from data import LABEL_NAMES, SEEDS, download, load_split

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"


class SentenceDataset(Dataset):
    def __init__(self, sentences, labels):
        self.sentences = list(sentences)
        self.labels = list(labels)

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        return self.sentences[idx], self.labels[idx]


def make_loader(df, tokenizer, batch_size, max_len, shuffle):
    def collate(batch):
        sentences, labels = zip(*batch)
        enc = tokenizer(
            list(sentences),
            padding=True,  # pad to the longest sentence in this batch
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        enc["labels"] = torch.tensor(labels, dtype=torch.long)
        return enc

    dataset = SentenceDataset(df["sentence"], df["label"])
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


@torch.no_grad()
def predict(model, loader, device) -> tuple[list[int], list[int]]:
    model.eval()
    preds, labels = [], []
    for batch in loader:
        labels.extend(batch.pop("labels").tolist())
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(**batch).logits
        preds.extend(logits.argmax(dim=-1).tolist())
    return labels, preds


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_split(seed, args, device):
    set_seed(seed)
    train_full, test = load_split(seed)
    train, val = train_test_split(
        train_full, test_size=0.1, stratify=train_full["label"], random_state=seed
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=3)
    model.to(device)

    train_loader = make_loader(train, tokenizer, args.batch_size, args.max_len, shuffle=True)
    val_loader = make_loader(val, tokenizer, 64, args.max_len, shuffle=False)
    test_loader = make_loader(test, tokenizer, 64, args.max_len, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )
    loss_fn = torch.nn.CrossEntropyLoss()

    best_f1, best_state, best_epoch, bad_epochs = -1.0, None, 0, 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        start, running_loss = time.time(), 0.0
        for batch in train_loader:
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}

            logits = model(**batch).logits
            loss = loss_fn(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += loss.item()

        train_loss = running_loss / len(train_loader)
        y_val, p_val = predict(model, val_loader, device)
        val_f1 = evaluate(y_val, p_val)["macro_f1"]
        history.append({"epoch": epoch, "train_loss": train_loss, "val_macro_f1": val_f1})
        print(
            f"  seed {seed} epoch {epoch}: train_loss={train_loss:.4f} "
            f"val_macro_f1={val_f1:.3f} ({time.time() - start:.0f}s)"
        )

        if val_f1 > best_f1:
            best_f1, best_epoch, bad_epochs = val_f1, epoch, 0
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"  early stopping (best epoch {best_epoch})")
                break

    model.load_state_dict(best_state)
    y_test, p_test = predict(model, test_loader, device)
    metrics = evaluate(y_test, p_test)
    metrics.update({"best_epoch": best_epoch, "best_val_macro_f1": best_f1, "history": history})
    return metrics, model, tokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="roberta-base")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument(
        "--save-model", action="store_true", help="save the first split's model to models/"
    )
    args = parser.parse_args()

    download()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    if device == "cpu":
        print("warning: no GPU found, training will be slow (use Google Colab)")

    run_name = f"{args.model.split('/')[-1]}_lr{args.lr:g}_bs{args.batch_size}"
    per_seed = {}
    for i, seed in enumerate(args.seeds):
        print(f"\n=== {run_name} | split seed {seed} ===")
        metrics, model, tokenizer = train_one_split(seed, args, device)
        per_seed[seed] = metrics
        print(
            f"  TEST: accuracy={metrics['accuracy']:.3f} macro-F1={metrics['macro_f1']:.3f} "
            f"weighted-F1={metrics['weighted_f1']:.3f}"
        )
        if args.save_model and i == 0:
            out_dir = MODELS_DIR / run_name
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)
            print(f"  saved model to {out_dir}")
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    summary = {}
    for metric in ["accuracy", "macro_f1", "weighted_f1"]:
        values = [per_seed[s][metric] for s in args.seeds]
        summary[metric] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
    print(
        f"\n{run_name}: mean macro-F1={summary['macro_f1']['mean']:.3f} "
        f"(+/- {summary['macro_f1']['std']:.3f}) over {len(args.seeds)} split(s)"
    )

    runs_dir = RESULTS_DIR / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    out = {
        "run_name": run_name,
        "args": vars(args),
        "labels": LABEL_NAMES,
        "summary": summary,
        "per_seed": {str(s): v for s, v in per_seed.items()},
    }
    (runs_dir / f"{run_name}.json").write_text(json.dumps(out, indent=2))

    log_path = RESULTS_DIR / "experiments.csv"
    new_file = not log_path.exists()
    with log_path.open("a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(
                ["run_name", "model", "lr", "batch_size", "n_splits",
                 "macro_f1_mean", "macro_f1_std", "weighted_f1_mean", "accuracy_mean"]
            )
        writer.writerow([
            run_name, args.model, args.lr, args.batch_size, len(args.seeds),
            round(summary["macro_f1"]["mean"], 4), round(summary["macro_f1"]["std"], 4),
            round(summary["weighted_f1"]["mean"], 4), round(summary["accuracy"]["mean"], 4),
        ])
    print(f"saved {runs_dir / (run_name + '.json')} and appended to {log_path}")


if __name__ == "__main__":
    main()
