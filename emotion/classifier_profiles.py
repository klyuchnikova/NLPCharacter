"""Classifier presets for steering evaluation and cross-model comparison."""
from __future__ import annotations

from dataclasses import dataclass

from emotion.classifier_encoder import DEFAULT_MODEL, GO_EMOTIONS_TO_ISEAR
from emotion.space import ISEAR_EMOTIONS

# GoEmotions label order (SamLowe + alex-shvets ISEAR model use index ids 0–27).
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

ISEAR_FT_MODEL = "alex-shvets/roberta-large-emopillars-contextless-isear"
HARTMANN_MODEL = "j-hartmann/emotion-english-distilroberta-base"

HARTMANN_TO_ISEAR: dict[str, list[str]] = {
    "anger": ["anger"],
    "disgust": ["disgust"],
    "fear": ["fear"],
    "joy": ["joy"],
    "sadness": ["sadness"],
    # guilt, shame, surprise not in Ekman set — left unmapped
}


@dataclass(frozen=True)
class ClassifierProfile:
    """How to turn HF classifier outputs into ISEAR-7 target scores."""

    name: str
    model_name: str
    label_map: dict[str, list[str]]
    multilabel: bool = True
    # Renormalize mapped scores to sum to 1 over 7 ISEAR targets (current default).
    normalize_mapped: bool = True
    # Use raw summed source-label scores for p_target (no 7-way simplex).
    native_target: bool = False
    description: str = ""


PROFILES: dict[str, ClassifierProfile] = {
    "goemotions_isear7": ClassifierProfile(
        name="goemotions_isear7",
        model_name=DEFAULT_MODEL,
        label_map=GO_EMOTIONS_TO_ISEAR,
        normalize_mapped=True,
        native_target=False,
        description="SamLowe GoEmotions → 7 ISEAR (renormalized); current default",
    ),
    "goemotions_native": ClassifierProfile(
        name="goemotions_native",
        model_name=DEFAULT_MODEL,
        label_map=GO_EMOTIONS_TO_ISEAR,
        normalize_mapped=False,
        native_target=True,
        description="SamLowe GoEmotions; p(target)=sum mapped raw scores (no 7-way renorm)",
    ),
    "isear7_ft": ClassifierProfile(
        name="isear7_ft",
        model_name=ISEAR_FT_MODEL,
        label_map=GO_EMOTIONS_TO_ISEAR,
        normalize_mapped=True,
        native_target=False,
        description="RoBERTa-large fine-tuned on ISEAR (28-label head, ISEAR mapping)",
    ),
    "isear7_ft_native": ClassifierProfile(
        name="isear7_ft_native",
        model_name=ISEAR_FT_MODEL,
        label_map=GO_EMOTIONS_TO_ISEAR,
        normalize_mapped=False,
        native_target=True,
        description="ISEAR-finetuned model; raw mapped scores without renorm",
    ),
    "hartmann_ekman": ClassifierProfile(
        name="hartmann_ekman",
        model_name=HARTMANN_MODEL,
        label_map=HARTMANN_TO_ISEAR,
        multilabel=False,
        normalize_mapped=True,
        native_target=False,
        description="Ekman 6-label DistilRoBERTa (anger, disgust, fear, joy, sadness only)",
    ),
}


def resolve_profile(name: str) -> ClassifierProfile:
    key = name.strip().lower()
    if key not in PROFILES:
        opts = ", ".join(sorted(PROFILES))
        raise KeyError(f"Unknown classifier profile {name!r}. Choose from: {opts}")
    return PROFILES[key]


def canonicalize_label(raw: str) -> str:
    """Map HF label tokens ('anger', '12', 'LABEL_3') to a GoEmotions/Ekman name."""
    s = str(raw).strip().lower()
    if s.isdigit():
        idx = int(s)
        if 0 <= idx < len(GOEMOTIONS_28):
            return GOEMOTIONS_28[idx]
    if s.startswith("label_") and s[6:].isdigit():
        idx = int(s[6:])
        if 0 <= idx < len(GOEMOTIONS_28):
            return GOEMOTIONS_28[idx]
    return s
