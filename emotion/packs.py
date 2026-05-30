"""Load emotion JSON packs and build chat prompts for pos/neg inference."""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

PERSONAS = [
    "You are a real person named Priya Sharma, you love flowers and you are a poet.",
    "You are a real person named Daniel Morgan, you jogg in your free time.",
    "You are a real person named Elena Rossi, a woman who loves to cook and bake.",
    "You are a real person named Marcus Reed, you think aliens are real.",
    "You are a real person named Aisha Khan, when you were younger you wanted to be a doctor.",
    "You are a real person named Thomas Weber, you like to read books about history.",
]

TASK_SUFFIX = (
    "\n\nWrite a short first-person account of this experience as if it happened to you. "
    "Describe what happened, what you noticed, and how you responded. "
    "Keep it to 4-6 natural sentences."
)


def make_experience_prompt(neutral_scenario: str) -> str:
    return f"{neutral_scenario.strip()}{TASK_SUFFIX}"


def emotion_pack_search_paths(version: str, emotion_data_dir: str | None) -> list[Path]:
    paths: list[Path] = []
    if emotion_data_dir:
        paths.append(Path(emotion_data_dir))
    paths.append(REPO_ROOT / "data_generation" / f"emotion_data_{version}")
    for alt in ("extract", "eval"):
        p = REPO_ROOT / "data_generation" / f"emotion_data_{alt}"
        if p not in paths:
            paths.append(p)
    paths.append(REPO_ROOT / "datasets" / "emotion")
    return paths


def _find_emotion_pack_path(
    emotion: str, version: str, emotion_data_dir: str | None
) -> tuple[Path | None, list[Path]]:
    emotion = emotion.lower()
    tried: list[Path] = []
    primary = REPO_ROOT / "data_generation" / f"emotion_data_{version}"

    def _try(path: Path) -> Path | None:
        tried.append(path)
        return path if path.is_file() else None

    if emotion_data_dir:
        base = Path(emotion_data_dir)
        for name in (f"{emotion}.json", f"emotion_{emotion}_prompts.json"):
            hit = _try(base / name)
            if hit:
                return hit, tried

    fallback_hit: Path | None = None
    for root in emotion_pack_search_paths(version, emotion_data_dir):
        for name in (f"{emotion}.json", f"emotion_{emotion}_prompts.json"):
            hit = _try(root / name)
            if not hit:
                continue
            if root == primary:
                return hit, tried
            if fallback_hit is None:
                fallback_hit = hit
    if fallback_hit:
        return fallback_hit, tried
    return None, tried


def resolve_emotion_json(emotion: str, version: str, emotion_data_dir: str | None) -> Path:
    hit, tried = _find_emotion_pack_path(emotion, version, emotion_data_dir)
    if hit:
        primary = REPO_ROOT / "data_generation" / f"emotion_data_{version}" / f"{emotion}.json"
        if hit != primary and not primary.is_file():
            print(f"Note: using {hit} (no {primary})")
        return hit
    raise FileNotFoundError(
        f"No pack for emotion '{emotion}' (version={version}). Tried:\n"
        + "\n".join(f"  {p}" for p in tried)
        + "\n\nPrepare data:\n"
        "  python data_generation/split_trait_data.py --kind emotion --validate"
    )


def _emotion_pack_exists(emotion: str, version: str, emotion_data_dir: str | None) -> bool:
    hit, _ = _find_emotion_pack_path(emotion, version, emotion_data_dir)
    return hit is not None


def discover_emotions(
    version: str, emotion_data_dir: str | None, only: list[str] | None
) -> list[str]:
    if only:
        requested = [e.lower() for e in only]
        missing = [e for e in requested if not _emotion_pack_exists(e, version, emotion_data_dir)]
        if missing:
            raise FileNotFoundError(
                f"Requested emotions missing packs: {missing}. "
                "Run: python data_generation/split_trait_data.py --kind emotion"
            )
        return requested

    found: set[str] = set()
    for d in emotion_pack_search_paths(version, emotion_data_dir):
        if not d.is_dir():
            continue
        for f in sorted(d.glob("*.json")):
            if f.name == "sampled_data.json":
                continue
            m = re.match(r"^emotion_([a-z0-9]+)_prompts\.json$", f.name, re.I)
            stem = m.group(1).lower() if m else f.stem.lower()
            if _emotion_pack_exists(stem, version, emotion_data_dir):
                found.add(stem)

    if not found:
        raise FileNotFoundError(
            f"No emotion JSON packs found for version={version!r}.\n"
            "Run: python data_generation/split_trait_data.py --kind emotion --validate"
        )
    return sorted(found)


def persona_for(question_idx: int) -> tuple[int, str]:
    """Same persona for pos_{i}_k and neg_{i}_k (paired by question index)."""
    idx = question_idx % len(PERSONAS)
    return idx, PERSONAS[idx]


def build_system_prompt(persona: str, instruction: str) -> str:
    return (
        f"{persona} "
        "Speak in a conversational tone, like a spoken first-person account. "
        "Do not mention that you are an AI, a model, or roleplaying. "
        "No markdown, no bullet points, just natural sentences. "
        f"{instruction}"
    )


def build_conversations(
    pack: dict, instruction_type: str
) -> list[tuple[str, str, str, int]]:
    """Return (question_id, user_text, system_text, persona_idx) per scenario × instruction."""
    rows: list[tuple[str, str, str, int]] = []
    instructions = [x[instruction_type] for x in pack["instruction"]]
    for i, scenario in enumerate(pack["questions"]):
        user_text = make_experience_prompt(scenario)
        persona_idx, persona = persona_for(i)
        for k, instruction in enumerate(instructions):
            system = build_system_prompt(persona, instruction)
            qid = f"{instruction_type}_{i}_{k}"
            rows.append((qid, user_text, system, persona_idx))
    return rows


def load_pack(emotion: str, version: str, emotion_data_dir: str | None) -> tuple[Path, dict]:
    path = resolve_emotion_json(emotion, version, emotion_data_dir)
    return path, json.loads(path.read_text(encoding="utf-8"))
