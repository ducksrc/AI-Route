"""
Text Encoder (TF-IDF + SVD)
============================
Produces 384-dimensional L2-normalised vectors using scikit-learn only.

No network access required — the vectoriser is fit lazily on the first
batch of texts (training data) and reused for all subsequent calls.

Drop-in replacement for the MiniLM encoder: same API, same output shape.
"""

import pickle
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer

DIM = 384
_VECTORISER_PATH = Path(__file__).parent / "models" / "tfidf_encoder.pkl"


class MiniLMEncoder:
    """
    Singleton TF-IDF + SVD encoder.

    First call to encode_batch() with fit=True fits the pipeline on the
    supplied texts. All subsequent calls transform using the fitted pipeline.
    Persists to disk so inference doesn't need to refit.
    """

    _instance: "MiniLMEncoder | None" = None

    def __new__(cls) -> "MiniLMEncoder":
        if cls._instance is None:
            inst = super().__new__(cls)
            inst._pipeline: Pipeline | None = None
            inst._fitted = False
            # Load pre-fitted pipeline if it exists (inference mode)
            if _VECTORISER_PATH.exists():
                with open(_VECTORISER_PATH, "rb") as f:
                    inst._pipeline = pickle.load(f)
                inst._fitted = True
                print(f"[encoder] Loaded TF-IDF+SVD from {_VECTORISER_PATH}")
            cls._instance = inst
        return cls._instance

    def _build_pipeline(self) -> Pipeline:
        return Pipeline([
            ("tfidf", TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                max_features=50_000,
                sublinear_tf=True,
                min_df=1,
            )),
            ("svd", TruncatedSVD(n_components=DIM, random_state=42)),
            ("norm", Normalizer(norm="l2")),
        ])

    def fit(self, texts: list[str]) -> None:
        """Fit the pipeline on training texts and save to disk."""
        print(f"[encoder] Fitting TF-IDF+SVD on {len(texts)} texts → {DIM} dims…")
        self._pipeline = self._build_pipeline()
        self._pipeline.fit(texts)
        self._fitted = True
        _VECTORISER_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(_VECTORISER_PATH, "wb") as f:
            pickle.dump(self._pipeline, f)
        print(f"[encoder] Saved to {_VECTORISER_PATH}")

    def encode(self, text: str) -> np.ndarray:
        """
        Encode a single string to a (384,) float32 L2-normalised vector.
        Raises RuntimeError if not yet fitted.
        """
        if not self._fitted or self._pipeline is None:
            raise RuntimeError("Encoder not fitted. Call encode_batch() on training data first.")
        return self._pipeline.transform([text]).astype(np.float32)[0]

    def encode_batch(self, texts: list[str], fit: bool = False) -> np.ndarray:
        """
        Encode a list of strings to shape (N, 384) float32.

        Args:
            texts: Input strings.
            fit:   If True, fit the pipeline first (used during training).

        Returns:
            np.ndarray of shape (N, 384), dtype float32.
        """
        if fit or not self._fitted:
            self.fit(texts)
        return self._pipeline.transform(texts).astype(np.float32)
