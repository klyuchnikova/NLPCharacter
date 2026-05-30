"""Batch emotion classifier scoring for steering evaluation."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from emotion.classifier_encoder import ClassifierBasedEncoder, aggregate_scores
from emotion.classifier_profiles import (
    GOEMOTIONS_28,
    PROFILES,
    ClassifierProfile,
    canonicalize_label,
    resolve_profile,
)
from emotion.space import ISEAR_EMOTIONS

LabelMode = Literal["isear7", "goemotions28", "both"]


class EmotionScorer:
    """Score text batches → probability columns for steering metrics."""

    ISEAR_COLS = [f"p_{e}" for e in ISEAR_EMOTIONS]
    GO28_COLS = [f"p_go_{e}" for e in GOEMOTIONS_28]

    def __init__(
        self,
        model_name: str | None = None,
        device: int | str | None = None,
        label_mode: LabelMode = "isear7",
        profile: str | ClassifierProfile | None = None,
    ):
        if profile is not None:
            self.profile = profile if isinstance(profile, ClassifierProfile) else resolve_profile(profile)
        else:
            self.profile = PROFILES["goemotions_isear7"]
            if model_name and model_name != self.profile.model_name:
                # Ad-hoc model override keeps default mapping.
                self.profile = ClassifierProfile(
                    name="custom",
                    model_name=model_name,
                    label_map=PROFILES["goemotions_isear7"].label_map,
                )
        self.model_name = self.profile.model_name
        self.label_mode = label_mode
        self._encoder = ClassifierBasedEncoder(
            model_name=self.model_name,
            label_map=self.profile.label_map,
            device=device,
            normalize=False,
            multilabel=self.profile.multilabel,
        )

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
            canon: dict[str, float] = {}
            for p in preds:
                name = canonicalize_label(p["label"])
                canon[name] = canon.get(name, 0.0) + float(p["score"])
            out.append(canon)
        return out

    def _mapped_vector(self, label_scores: dict[str, float]) -> np.ndarray:
        if self.profile.native_target:
            vec = np.zeros(len(ISEAR_EMOTIONS), dtype=np.float32)
            for i, target in enumerate(ISEAR_EMOTIONS):
                vec[i] = sum(label_scores.get(src, 0.0) for src in self.profile.label_map.get(target, []))
            return vec
        return aggregate_scores(
            label_scores,
            self.profile.label_map,
            self._encoder.space,
            normalize=self.profile.normalize_mapped,
        )

    def _scores_to_row(self, label_scores: dict[str, float]) -> dict[str, float]:
        row: dict[str, float] = {}
        if self.label_mode in ("goemotions28", "both"):
            for lab in GOEMOTIONS_28:
                row[f"p_go_{lab}"] = label_scores.get(lab, 0.0)
        if self.label_mode in ("isear7", "both"):
            vec = self._mapped_vector(label_scores)
            for j, lab in enumerate(ISEAR_EMOTIONS):
                row[f"p_{lab}"] = float(vec[j])
        return row

    def validate_columns(self, df: pd.DataFrame) -> None:
        missing = [c for c in self.output_columns if c not in df.columns]
        if missing:
            raise ValueError(f"classifier missing columns: {missing}")

    @staticmethod
    def target_probability(row: pd.Series, target_emotion: str) -> float:
        col = f"p_{target_emotion}"
        if col in row.index:
            return float(row[col])
        raise KeyError(f"{col} missing — use label_mode isear7 or both for steering metrics")

    @staticmethod
    def other_mean(row: pd.Series, target_emotion: str) -> float:
        others = [float(row[f"p_{e}"]) for e in ISEAR_EMOTIONS if e != target_emotion and f"p_{e}" in row.index]
        return float(sum(others) / len(others)) if others else 0.0
