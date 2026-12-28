"""Embeddings + cosine retrieval.

Preferred embedder: sentence-transformers
``paraphrase-multilingual-MiniLM-L12-v2`` (open source, CPU friendly).
If sentence-transformers / torch are not installed, a dependency-free
TF-IDF embedder (word uni+bigrams) is used instead, so the project still
runs end to end on a bare machine. The active embedder is recorded in the
saved index and reported in the UI / README results.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from .chunk import Chunk

ST_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class TfidfEmbedder:
    name = "tfidf-word-1-2gram (fallback, no torch)"
    # cosine scores for TF-IDF are much lower than for MiniLM
    refusal_threshold = 0.10

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray | None = None

    def _features(self, text: str) -> list[str]:
        toks = tokenize(text)
        feats = toks + [f"{a} {b}" for a, b in zip(toks, toks[1:])]
        # character 3-grams: OCR garbles words ("Widneeday", "votunterr"),
        # and sub-word features still match the correctly spelled query
        for tok in toks:
            padded = f"#{tok}#"
            feats += [padded[i:i + 3] for i in range(len(padded) - 2)]
        return feats

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        docs = [self._features(t) for t in texts]
        df: Counter = Counter()
        for feats in docs:
            df.update(set(feats))
        self.vocab = {term: i for i, term in enumerate(sorted(df))}
        n = len(docs)
        self.idf = np.log((1 + n) / (1 + np.array(
            [df[t] for t in sorted(df)], dtype=np.float64))) + 1.0
        return np.vstack([self._vectorise(f) for f in docs])

    def _vectorise(self, feats: list[str]) -> np.ndarray:
        vec = np.zeros(len(self.vocab), dtype=np.float64)
        for term, count in Counter(feats).items():
            idx = self.vocab.get(term)
            if idx is not None:
                vec[idx] = (1.0 + np.log(count)) * self.idf[idx]
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def transform(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._vectorise(self._features(t)) for t in texts])


class SentenceTransformerEmbedder:
    name = ST_MODEL
    refusal_threshold = 0.25

    def __init__(self, model_name: str = ST_MODEL) -> None:
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device="cpu")

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        return self.transform(texts)

    def transform(self, texts: list[str]) -> np.ndarray:
        vecs = np.asarray(self.model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float64)
        return vecs


def make_embedder(prefer_sentence_transformer: bool = True):
    if prefer_sentence_transformer:
        try:
            return SentenceTransformerEmbedder()
        except Exception:
            pass  # fall through to TF-IDF; caller reports embedder.name
    return TfidfEmbedder()


class Index:
    """Hybrid retrieval: embedding cosine + TF-IDF cosine.

    Pure semantic retrieval misses exact names/numbers that OCR garbled
    (e.g. a volunteer's name); pure lexical retrieval misses paraphrases.
    Combining both (0.6 semantic / 0.4 lexical) was measurably better on
    our sample questions. With the TF-IDF fallback embedder the score is
    simply the TF-IDF cosine.
    """

    def __init__(self, chunks: list[Chunk], embedder, vectors: np.ndarray):
        self.chunks = chunks
        self.embedder = embedder
        self.vectors = vectors
        self.lexical = TfidfEmbedder()
        self.lexical_vectors = self.lexical.fit_transform(
            [c.text for c in chunks])

    @classmethod
    def build(cls, chunks: list[Chunk], embedder=None) -> "Index":
        embedder = embedder or make_embedder()
        vectors = embedder.fit_transform([c.text for c in chunks])
        return cls(chunks, embedder, vectors)

    def search(self, query: str, top_k: int = 4) -> list[tuple[Chunk, float]]:
        q = self.embedder.transform([query])[0]
        scores = self.vectors @ q
        if not isinstance(self.embedder, TfidfEmbedder):
            lex_q = self.lexical.transform([query])[0]
            scores = 0.6 * scores + 0.4 * (self.lexical_vectors @ lex_q)
        order = np.argsort(-scores)[:top_k]
        return [(self.chunks[i], float(scores[i])) for i in order]

    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "chunks.json").write_text(json.dumps(
            [c.to_dict() for c in self.chunks], indent=2, ensure_ascii=False),
            encoding="utf-8")
        np.savez_compressed(out_dir / "index.npz", vectors=self.vectors)
        (out_dir / "index_meta.json").write_text(json.dumps(
            {"embedder": self.embedder.name,
             "n_chunks": len(self.chunks)}, indent=2), encoding="utf-8")
