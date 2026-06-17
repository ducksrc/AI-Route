"""
Text Encoder (MiniLM)
=====================
Produces 384-dimensional L2-normalised sentence embeddings using the real
``sentence-transformers/all-MiniLM-L6-v2`` weights shipped locally under
``backend/minilm`` (raw HuggingFace transformers format).

Embeddings are computed with mean pooling over the last hidden state
(masked by the attention mask), matching the sentence-transformers recipe,
followed by L2 normalisation.

No network access is required — the model is loaded from local disk.
"""

from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

DIM = 384
_MAX_TOKENS = 256

# Local model directory candidates (raw transformers format).
_THIS_DIR = Path(__file__).resolve().parent
_MODEL_CANDIDATES = [
    _THIS_DIR.parent / "minilm",          # backend/minilm
    _THIS_DIR / "models" / "minilm",      # backend/router/models/minilm
]


def _resolve_model_path() -> Path:
    for candidate in _MODEL_CANDIDATES:
        if (candidate / "config.json").exists():
            return candidate
    raise FileNotFoundError(
        "Local MiniLM weights not found. Expected a transformers model "
        f"directory at one of: {[str(p) for p in _MODEL_CANDIDATES]}"
    )


def _mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Mean-pool token embeddings using the attention mask."""
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


class MiniLMEncoder:
    """
    Singleton MiniLM sentence encoder.

    Loads the local transformer once and reuses it for all calls. Output is a
    384-dimensional float32 L2-normalised vector per input string.
    """

    _instance: "MiniLMEncoder | None" = None

    def __new__(cls) -> "MiniLMEncoder":
        if cls._instance is None:
            inst = super().__new__(cls)
            model_path = _resolve_model_path()
            inst._device = torch.device("cpu")
            inst._tokenizer = AutoTokenizer.from_pretrained(str(model_path))
            inst._model = AutoModel.from_pretrained(str(model_path))
            inst._model.to(inst._device)
            inst._model.eval()
            print(f"[encoder] Loaded MiniLM from {model_path}")
            cls._instance = inst
        return cls._instance

    @torch.inference_mode()
    def _embed(self, texts: list[str]) -> np.ndarray:
        encoded = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=_MAX_TOKENS,
            return_tensors="pt",
        ).to(self._device)

        output = self._model(**encoded)
        pooled = _mean_pool(output.last_hidden_state, encoded["attention_mask"])
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        return pooled.cpu().numpy().astype(np.float32)

    def fit(self, texts: list[str]) -> None:
        """No-op — kept for API compatibility (MiniLM is pre-trained)."""
        return None

    def encode(self, text: str) -> np.ndarray:
        """Encode a single string to a (384,) float32 L2-normalised vector."""
        return self._embed([text])[0]

    def encode_batch(self, texts: list[str], fit: bool = False) -> np.ndarray:
        """
        Encode a list of strings to shape (N, 384) float32.

        Args:
            texts: Input strings.
            fit:   Ignored (MiniLM is pre-trained); kept for API compatibility.

        Returns:
            np.ndarray of shape (N, 384), dtype float32.
        """
        if not texts:
            return np.zeros((0, DIM), dtype=np.float32)
        return self._embed(list(texts))
