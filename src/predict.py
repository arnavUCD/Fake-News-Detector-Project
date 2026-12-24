"""Score one article.

    python src/predict.py "Headline and body text"
    python src/predict.py --file article.txt --model distilbert
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib

from prepare_dataset import strip_source_markers

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"


def credibility(p_real: float) -> str:
    if p_real >= 0.75:
        return "Likely real"
    return "Uncertain" if p_real >= 0.40 else "Likely fake"


def predict(text: str, model: str = "tfidf") -> dict:
    text = strip_source_markers(text)
    if not text:
        raise ValueError("no text left to score")
    bundle = joblib.load(MODEL_DIR / f"{model}.joblib")
    if model == "tfidf":
        features = bundle["vectorizer"].transform([text])
    else:
        from features import DistilBertEmbedder

        features = DistilBertEmbedder().transform([text])
    p_real = float(bundle["classifier"].predict_proba(features)[0, 1])
    return {"p_real": round(p_real, 4), "label": credibility(p_real)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("text", nargs="?")
    source.add_argument("--file", type=Path)
    parser.add_argument("--model", default="tfidf", choices=["tfidf", "distilbert"])
    args = parser.parse_args()
    print(predict(args.file.read_text() if args.file else args.text, args.model))
