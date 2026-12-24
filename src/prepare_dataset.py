"""Merge the Kaggle Fake/Real News CSVs and remove the shortcuts a model could cheat with.

Two problems in the raw data inflate every score reported on it:

1. Source leakage. Almost every real article comes from Reuters and opens with a dateline
   such as "WASHINGTON (Reuters) - ". A model only has to spot that word.
2. Duplicates. The same article appears more than once, so a random split puts copies in
   both the training and the test set.

    python src/prepare_dataset.py                # cleaned data (default)
    python src/prepare_dataset.py --keep-leaks   # original behaviour, for comparison
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

# "WASHINGTON (Reuters) - ", "BEIJING/SEOUL (Reuters) - ", or a bare "(Reuters) - "
DATELINE = re.compile(r"^.{0,120}?\(Reuters\)\s*[-–—]*\s*", re.DOTALL)
SOURCE_WORDS = re.compile(r"\b(?:reuters|21st century wire|21wire)\b", re.IGNORECASE)
# Photo credits and embed boilerplate that only one of the two sources uses.
BOILERPLATE = re.compile(
    r"(?:featured image|photo)\s+(?:via|by|courtesy)\b.*$|pic\.twitter\.com/\S+|https?://\S+",
    re.IGNORECASE | re.MULTILINE,
)
# Headline tags such as "[VIDEO]" or "(IMAGES)" appear only in the fake set.
HEADLINE_TAG = re.compile(r"[\[(][^\])]*(?:video|image|tweet|watch|photo|audio)[^\])]*[\])]", re.IGNORECASE)


def strip_source_markers(text: str) -> str:
    """Remove text that identifies the publisher rather than the content."""
    text = DATELINE.sub("", text)
    text = BOILERPLATE.sub(" ", text)
    text = HEADLINE_TAG.sub(" ", text)
    text = SOURCE_WORDS.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_raw(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Return the two CSVs as one frame. label: 0 = fake, 1 = real."""
    fake = pd.read_csv(data_dir / "Fake.csv").assign(label=0)
    real = pd.read_csv(data_dir / "True.csv").assign(label=1)
    df = pd.concat([fake, real], ignore_index=True)
    df[["title", "text"]] = df[["title", "text"]].fillna("")
    return df


def build(df: pd.DataFrame, keep_leaks: bool = False, seed: int = 42) -> pd.DataFrame:
    if keep_leaks:
        out = pd.DataFrame({"text": df["title"] + " " + df["text"], "label": df["label"]})
    else:
        title = df["title"].map(strip_source_markers)
        body = df["text"].map(strip_source_markers)
        out = pd.DataFrame({"text": (title + " " + body).str.strip(), "body": body, "label": df["label"]})
        out = out[out["body"].str.len() > 0]
        # Compare bodies without case or punctuation, so near-identical reposts also collapse.
        key = out["body"].str.lower().str.replace(r"[^a-z0-9]+", "", regex=True)
        out = out[~key.duplicated()].drop(columns="body")
    return out.sample(frac=1, random_state=seed).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--keep-leaks", action="store_true", help="skip the cleaning, to reproduce the inflated scores")
    args = parser.parse_args()

    raw = load_raw()
    out = build(raw, keep_leaks=args.keep_leaks)
    path = DATA_DIR / ("merged_raw.csv" if args.keep_leaks else "merged_clean.csv")
    out.to_csv(path, index=False)
    print(f"{len(raw):,} rows in, {len(out):,} out ({(out.label == 1).mean():.1%} real) -> {path}")


if __name__ == "__main__":
    main()
