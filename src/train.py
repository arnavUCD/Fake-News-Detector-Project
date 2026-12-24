"""Train and evaluate the two classifiers on one fixed 80/10/10 split.

    python src/train.py                       # both models, cleaned data
    python src/train.py --models tfidf        # quick run, no PyTorch needed
    python src/train.py --data raw            # the leaky version, for comparison
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import DistilBertEmbedder, make_tfidf

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR, RESULTS_DIR = ROOT / "model", ROOT / "results"
SEED = 42


def split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    train, rest = train_test_split(df, test_size=0.20, random_state=SEED, stratify=df["label"])
    val, test = train_test_split(rest, test_size=0.50, random_state=SEED, stratify=rest["label"])
    return {"train": train, "val": val, "test": test}


def score(y_true, p_real) -> dict[str, float]:
    pred = (p_real >= 0.5).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, pred, average="binary")
    return {
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "roc_auc": round(float(roc_auc_score(y_true, p_real)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["tfidf", "distilbert"], choices=["tfidf", "distilbert"])
    parser.add_argument("--data", default="clean", choices=["clean", "raw"])
    args = parser.parse_args()

    df = pd.read_csv(ROOT / "data" / f"merged_{args.data}.csv").dropna(subset=["text"])
    parts = split(df)
    y = {name: part["label"].to_numpy() for name, part in parts.items()}
    print({name: len(part) for name, part in parts.items()})
    RESULTS_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)

    report: dict = {"split": {name: len(part) for name, part in parts.items()}}
    for name in args.models:
        if name == "tfidf":
            vectorizer = make_tfidf()
            X = {"train": vectorizer.fit_transform(parts["train"]["text"])}
            X |= {s: vectorizer.transform(parts[s]["text"]) for s in ("val", "test")}
            clf = LogisticRegression(max_iter=3000, C=4.0)
        else:
            embedder = DistilBertEmbedder()
            X = {s: embedder.transform(parts[s]["text"].tolist(), progress=s == "train") for s in parts}
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.1))
        clf.fit(X["train"], y["train"])
        proba = {s: clf.predict_proba(X[s])[:, 1] for s in ("val", "test")}
        report[name] = {s: score(y[s], proba[s]) for s in proba}
        print(name, json.dumps(report[name]))

        if args.data == "clean":
            bundle = {"classifier": clf, "vectorizer": vectorizer if name == "tfidf" else None}
            joblib.dump(bundle, MODEL_DIR / f"{name}.joblib", compress=3)
            cm = confusion_matrix(y["test"], (proba["test"] >= 0.5).astype(int))
            ConfusionMatrixDisplay(cm, display_labels=["Fake", "Real"]).plot(cmap="Blues", colorbar=False)
            plt.title(f"{'TF-IDF' if name == 'tfidf' else 'DistilBERT'} · held-out test set")
            plt.tight_layout()
            plt.savefig(RESULTS_DIR / f"confusion_{name}.png", dpi=150)
            plt.close()
            if name == "tfidf":
                words, coef = np.array(vectorizer.get_feature_names_out()), clf.coef_[0]
                order = np.argsort(coef)
                report[name]["top_fake_terms"] = words[order[:15]].tolist()
                report[name]["top_real_terms"] = words[order[-15:][::-1]].tolist()

    path = RESULTS_DIR / f"metrics_{args.data}.json"
    if path.exists():
        report = json.loads(path.read_text()) | report
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
