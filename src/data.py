"""Download and load the Trillion Dollar Words FOMC dataset.

Source: Shah, Paturi & Chava (ACL 2023), "Trillion Dollar Words: A New Financial
Dataset, Task & Market Analysis". https://github.com/gtfintechlab/fomc-hawkish-dovish
License: CC BY-NC 4.0

We use the "combine" files (meeting minutes + speeches + press conferences).
The authors provide 3 train/test splits made with different random seeds;
we report results averaged over all three, like the paper does.

Labels: 0 = dovish, 1 = hawkish, 2 = neutral
"""

from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
BASE_URL = (
    "https://raw.githubusercontent.com/gtfintechlab/fomc-hawkish-dovish/main/"
    "training_data/test-and-training"
)
SEEDS = [5768, 78516, 944601]
LABEL_NAMES = {0: "dovish", 1: "hawkish", 2: "neutral"}


def _file_name(split: str, seed: int) -> str:
    return f"lab-manual-combine-{split}-{seed}.xlsx"


def download(force: bool = False) -> None:
    """Download the train and test files for every seed into data/raw/."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        for split, folder in [("train", "training_data"), ("test", "test_data")]:
            name = _file_name(split, seed)
            path = RAW_DIR / name
            if path.exists() and not force:
                continue
            print(f"downloading {name}")
            urlretrieve(f"{BASE_URL}/{folder}/{name}", path)


def load_split(seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train, test) DataFrames with columns: sentence, year, label."""
    cols = ["sentence", "year", "label"]
    train = pd.read_excel(RAW_DIR / _file_name("train", seed))[cols]
    test = pd.read_excel(RAW_DIR / _file_name("test", seed))[cols]
    return train, test


def main() -> None:
    download()
    for seed in SEEDS:
        train, test = load_split(seed)
        counts = train["label"].map(LABEL_NAMES).value_counts().to_dict()
        print(f"seed {seed}: train={len(train)} test={len(test)} train labels={counts}")

    train, test = load_split(SEEDS[0])
    full = pd.concat([train, test])
    print(f"\ntotal sentences: {len(full)}, years {full['year'].min()}-{full['year'].max()}")
    print("\nexample sentences:")
    for label, name in LABEL_NAMES.items():
        example = full[full["label"] == label]["sentence"].iloc[0]
        print(f"  [{name}] {example}")


if __name__ == "__main__":
    main()
