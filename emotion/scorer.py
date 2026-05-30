"""Batch emotion classifier scoring for steering evaluation.

Modes (``label_mode``):
- ``isear7`` — aggregate GoEmotions 28 → 7 ISEAR columns ``p_anger``, …
- ``goemotions28`` — raw 28 label probabilities ``p_go_{label}``
- ``both`` — all columns (28 + 7 mapped)
"""
from __future__ import annotations

from typing import Literal

import pandas as pd

from emotion.classifier_encoder import DEFAULT_MODEL, GO_EMOTIONS_TO_ISEAR, aggregate_scores
from emotion.classifier_encoder import ClassifierBasedEncoder
from emotion.space import ISEAR_EMOTIONS

LabelMode = Literal["isear7", "goemotions28", "both"]

# Canonical GoEmotions 28 (SamLowe/roberta-base-go_emotions label order).
GOEMOTIONS_28: tuple[str, ...] = (
    "admiration",
    "amusement",
    "anger",
    "annoyance",
    "approval",
    "caring",
    "confusion",
    "curiosity",
    "desire",
    "disappointment",
    "disapproval",
    "disgust",
    "embarrassment",
    "excitement",
    "fear",
    "gratitude",
    "grief",
    "joy",
    "love",
    "nervousness",
    "optimism",
    "pride",
    "realization",
    "relief",
    "remorse",
    "sadness",
    "surprise",
    "neutral",
)


class EmotionScorer:
    """Score text batches → probability columns for steering metrics."""

    ISEAR_COLS = [f"p_{e}" for e in ISEAR_EMOTIONS]
    GO28_COLS = [f"p_go_{e}" for e in GOEMOTIONS_28]

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: int | str | None = None,
        label_mode: LabelMode = "isear7",
    ):
        self.model_name = model_name
        self.label_mode = label_mode
        self._encoder = ClassifierBasedEncoder(model_name=model_name, device=device, normalize=False)

    @property
    def output_columns(self) -> list[str]:
        if self.label_mode == "isear7":
            return list(self.ISEAR_COLS)
        if self.label_mode == "goemotions28":
            return list(self.GO28_COLS)
        return list(self.GO28_COLS) + list(self.ISEAR_COLS)

    def score_texts(self, texts: list[str], batch_size: int = 32) -> pd.DataFrame:
        if not texts:
            return pd.DataFrame(columns=self.output_columns)
        rows: list[dict[str, float]] = []
        for i in range(0, len(texts), batch_size):
            for label_scores in self._predict_batch(texts[i : i + batch_size]):
                rows.append(self._scores_to_row(label_scores))
        df = pd.DataFrame(rows)
        for col in self.output_columns:
            if col not in df.columns:
                df[col] = 0.0
        return df[self.output_columns]

    def _predict_batch(self, texts: list[str]) -> list[dict[str, float]]:
        clf = self._encoder._load()
        preds_list = clf(texts, truncation=True, batch_size=len(texts))
        out: list[dict[str, float]] = []
        for preds in preds_list:
            if preds and isinstance(preds[0], list):
                preds = preds[0]
            out.append({p["label"]: float(p["score"]) for p in preds})
        return out

    def _scores_to_row(self, label_scores: dict[str, float]) -> dict[str, float]:
        row: dict[str, float] = {}
        if self.label_mode in ("goemotions28", "both"):
            for lab in GOEMOTIONS_28:
                row[f"p_go_{lab}"] = label_scores.get(lab, 0.0)
        if self.label_mode in ("isear7", "both"):
            vec = aggregate_scores(
                label_scores,
                GO_EMOTIONS_TO_ISEAR,
                self._encoder.space,
                normalize=True,
            )
            for j, lab in enumerate(ISEAR_EMOTIONS):
                row[f"p_{lab}"] = float(vec[j])
        return row

    def validate_columns(self, df: pd.DataFrame) -> None:
        missing = [c for c in self.output_columns if c not in df.columns]
        if missing:
            raise ValueError(f"classifier missing columns: {missing}")

    @staticmethod
    def target_probability(row: pd.Series, target_emotion: str) -> float:
        """P(target) from ISEAR-mapped columns (always available if mode includes isear7)."""
        col = f"p_{target_emotion}"
        if col in row.index:
            return float(row[col])
        raise KeyError(f"{col} missing — use label_mode isear7 or both for steering metrics")

    @staticmethod
    def other_mean(row: pd.Series, target_emotion: str) -> float:
        others = [float(row[f"p_{e}"]) for e in ISEAR_EMOTIONS if e != target_emotion and f"p_{e}" in row.index]
        return float(sum(others) / len(others)) if others else 0.0
