"""Text representations: sparse TF-IDF and frozen DistilBERT embeddings."""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

DISTILBERT = "distilbert-base-uncased"
MAX_TOKENS = 256


def make_tfidf() -> TfidfVectorizer:
    return TfidfVectorizer(max_features=50_000, stop_words="english", ngram_range=(1, 2), sublinear_tf=True)


class DistilBertEmbedder:
    """Mean-pooled last-layer DistilBERT embeddings (768 per article). The transformer is not fine-tuned."""

    def __init__(self, model_name: str = DISTILBERT, max_tokens: int = MAX_TOKENS, batch_size: int = 32):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        self.max_tokens, self.batch_size = max_tokens, batch_size

    def transform(self, texts: list[str], progress: bool = False) -> np.ndarray:
        torch = self.torch
        # Batch articles of similar length together so little time goes into padding.
        order = np.argsort([len(t) for t in texts])[::-1]
        out = np.empty((len(texts), self.model.config.hidden_size), dtype=np.float32)
        for start in range(0, len(order), self.batch_size):
            idx = order[start : start + self.batch_size]
            batch = self.tokenizer(
                [texts[i] for i in idx], truncation=True, max_length=self.max_tokens, padding=True, return_tensors="pt"
            ).to(self.device)
            with torch.inference_mode():
                hidden = self.model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            out[idx] = ((hidden * mask).sum(1) / mask.sum(1).clamp(min=1)).float().cpu().numpy()
            if progress and (start // self.batch_size) % 50 == 0:
                print(f"  embedded {start + len(idx):,}/{len(order):,}", flush=True)
        return out
