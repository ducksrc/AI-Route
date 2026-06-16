"""
XGBoost Router Training Script
================================
Trains a multi-class XGBoost classifier on MiniLM embeddings + scalar features.

Run from the router/ directory:
    cd adaptive-ai-gateway/router
    python train.py

Outputs (saved to router/models/):
    router_model.pkl     — trained XGBClassifier
    label_encoder.pkl    — sklearn LabelEncoder
    feature_stats.json   — dataset stats for reference

Training time: ~30-60 seconds on CPU
"""

import os
import sys
import json
import pickle
import time
import numpy as np

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
from xgboost import XGBClassifier

# ── Path setup ─────────────────────────────────────────────────────────────────
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR  = os.path.join(SCRIPT_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

sys.path.insert(0, os.path.dirname(SCRIPT_DIR))  # project root
sys.path.insert(0, SCRIPT_DIR)                    # router/

from embeddings import MiniLMEncoder
from features   import build_features
from data.training_data import TRAINING_DATA


def _print_section(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def build_dataset(
    data: list[tuple[str, str]],
    encoder: MiniLMEncoder,
) -> tuple[np.ndarray, list[str]]:
    """
    Encode all training prompts and build feature vectors.

    Args:
        data:    List of (prompt, label) tuples.
        encoder: Fitted MiniLMEncoder.

    Returns:
        X: np.ndarray of shape (N, 772)
        y: list of label strings
    """
    prompts = [p for p, _ in data]
    labels  = [l for _, l in data]

    _print_section("Encoding prompts with MiniLM")
    print(f"  Total prompts : {len(prompts)}")
    print(f"  Batch size    : 64")

    t0 = time.time()
    embeddings = encoder.encode_batch(prompts, fit=True)
    elapsed    = time.time() - t0
    print(f"  Encoding time : {elapsed:.1f}s")
    print(f"  Embedding dim : {embeddings.shape[1]}")

    zero_session = np.zeros(384, dtype=np.float32)

    X = np.array(
        [
            build_features(embeddings[i], zero_session, prompts[i])
            for i in range(len(prompts))
        ],
        dtype=np.float32,
    )

    print(f"  Feature vector: {X.shape[1]} dimensions")
    print(f"  Dataset shape : {X.shape}")
    return X, labels


def train(X: np.ndarray, y_encoded: np.ndarray) -> XGBClassifier:
    """
    Train XGBoost classifier with optimized hyperparameters.
    """
    _print_section("Training XGBoost Classifier")

    model = XGBClassifier(
        n_estimators        = 300,
        max_depth           = 6,
        learning_rate       = 0.08,
        subsample           = 0.85,
        colsample_bytree    = 0.85,
        min_child_weight    = 3,
        gamma               = 0.1,
        reg_alpha           = 0.1,
        reg_lambda          = 1.0,
        use_label_encoder   = False,
        eval_metric         = "mlogloss",
        random_state        = 42,
        n_jobs              = -1,
    )

    t0 = time.time()
    model.fit(X, y_encoded)
    elapsed = time.time() - t0
    print(f"  Training time : {elapsed:.1f}s")
    return model


def evaluate(
    model:   XGBClassifier,
    X:       np.ndarray,
    y_enc:   np.ndarray,
    le:      LabelEncoder,
) -> dict:
    """
    Run cross-validation and print full classification report.
    """
    _print_section("Evaluation")

    # Cross-validation
    cv_scores = cross_val_score(model, X, y_enc, cv=5, scoring="accuracy", n_jobs=-1)
    print(f"\n  5-Fold CV Accuracy : {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
    print(f"  CV Scores          : {[f'{s:.3f}' for s in cv_scores]}")

    # Full-dataset report (sanity check — not a held-out score)
    y_pred = model.predict(X)
    print(f"\n  Classification Report (training set):")
    print(classification_report(y_enc, y_pred, target_names=le.classes_))

    print(f"\n  Confusion Matrix:")
    cm = confusion_matrix(y_enc, y_pred)
    for i, row in enumerate(cm):
        print(f"    {le.classes_[i]:15s} | {row}")

    return {
        "cv_accuracy_mean": float(cv_scores.mean()),
        "cv_accuracy_std":  float(cv_scores.std()),
        "cv_scores":        [float(s) for s in cv_scores],
        "n_samples":        int(len(X)),
        "n_features":       int(X.shape[1]),
        "classes":          list(le.classes_),
    }


def save_artifacts(
    model:  XGBClassifier,
    le:     LabelEncoder,
    stats:  dict,
) -> None:
    """
    Persist trained model, label encoder and metadata.
    """
    _print_section("Saving Artifacts")

    model_path = os.path.join(MODELS_DIR, "router_model.pkl")
    le_path    = os.path.join(MODELS_DIR, "label_encoder.pkl")
    stats_path = os.path.join(MODELS_DIR, "feature_stats.json")

    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    print(f"  ✓ router_model.pkl   → {model_path}")

    with open(le_path, "wb") as f:
        pickle.dump(le, f)
    print(f"  ✓ label_encoder.pkl  → {le_path}")

    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"  ✓ feature_stats.json → {stats_path}")


def main() -> None:
    overall_start = time.time()

    _print_section("Adaptive AI Gateway — Router Training")
    print(f"  Training examples : {len(TRAINING_DATA)}")
    print(f"  Labels            : small_model | medium_model | large_model")

    # Distribution summary
    from collections import Counter
    dist = Counter(l for _, l in TRAINING_DATA)
    for label, count in sorted(dist.items()):
        print(f"    {label:15s} : {count} examples")

    # Build dataset
    encoder = MiniLMEncoder()
    X, y    = build_dataset(TRAINING_DATA, encoder)

    # Encode labels
    le      = LabelEncoder()
    y_enc   = le.fit_transform(y)
    print(f"\n  Label mapping: {dict(zip(le.classes_, le.transform(le.classes_)))}")

    # Train
    model = train(X, y_enc)

    # Evaluate
    stats = evaluate(model, X, y_enc, le)

    # Save
    save_artifacts(model, le, stats)

    total = time.time() - overall_start
    _print_section(f"Done in {total:.1f}s")
    print(f"\n  Run inference with:")
    print(f"    python infer.py \"Your prompt here\"")
    print()


if __name__ == "__main__":
    main()
