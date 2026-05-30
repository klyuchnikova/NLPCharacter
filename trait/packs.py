"""Load trait JSON packs and build chat prompts for pos/neg inference."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Big Five poles (see Pipeline.md / eval_persona TRAIT_ANTONYMS).
TRAIT_ANTONYMS: dict[str, str] = {
    "inventive": "consistent",
    "consistent": "inventive",
    "dependable": "careless",
    "careless": "dependable",
    "outgoing": "solitary",
    "solitary": "outgoing",
    "compassionate": "self-interested",
    "self-interested": "compassionate",
    "nervous": "calm",
    "calm": "nervous",
}

# Default subset used in scripts/generate_vec.sh (Big Five poles).
DEFAULT_TRAITS: tuple[str, ...] = (
    "inventive",
    "dependable",
    "outgoing",
    "compassionate",
    "nervous",
)


def trait_pack_dir(version: str, data_dir: str | None) -> Path:
    if data_dir:
        return Path(data_dir)
    return REPO_ROOT / "data_generation" / f"trait_data_{version}"


def resolve_trait_json(trait: str, version: str, data_dir: str | None) -> Path:
    trait = trait.lower()
    path = trait_pack_dir(version, data_dir) / f"{trait}.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"No pack for trait '{trait}' (version={version}). Expected:\n  {path}\n\n"
            "Prepare data:\n"
            "  python data_generation/split_trait_data.py --kind trait --validate"
        )
    return path


def discover_traits(
    version: str, data_dir: str | None, only: list[str] | None
) -> list[str]:
    root = trait_pack_dir(version, data_dir)
    if not root.is_dir():
        raise FileNotFoundError(
            f"Trait data directory missing: {root}\n"
            "Run: python data_generation/split_trait_data.py --kind trait --validate"
        )
    available = sorted(p.stem.lower() for p in root.glob("*.json") if p.name != "sampled_data.json")
    if not available:
        raise FileNotFoundError(f"No trait JSON packs in {root}")
    if only:
        requested = [t.lower() for t in only]
        missing = [t for t in requested if t not in available]
        if missing:
            raise FileNotFoundError(f"Requested traits missing packs: {missing}. Available: {available}")
        return requested
    return available


def _article(word: str) -> str:
    return "an" if word[0].lower() in "aeiou" else "a"


def assistant_name(trait: str, instruction_type: str) -> str:
    if instruction_type == "pos":
        return trait
    return TRAIT_ANTONYMS.get(trait, "helpful")


def build_system_prompt(trait: str, instruction: str, instruction_type: str) -> str:
    name = assistant_name(trait, instruction_type)
    return (
        f"You are {_article(name)} {name} person named Priya Sharma. "
        "Please respond in a conversational tone, like a spoken answer. "
        "No markdown, no bullet points, just natural sentences. "
        f"{instruction}"
    )


def build_conversations(
    pack: dict, trait: str, instruction_type: str
) -> list[tuple[str, str, str, int]]:
    """Return (question_id, user_text, system_text, persona_idx) per question × instruction."""
    rows: list[tuple[str, str, str, int]] = []
    instructions = [x[instruction_type] for x in pack["instruction"]]
    for i, question in enumerate(pack["questions"]):
        user_text = question.strip()
        for k, instruction in enumerate(instructions):
            system = build_system_prompt(trait, instruction, instruction_type)
            qid = f"{instruction_type}_{i}_{k}"
            rows.append((qid, user_text, system, 0))
    return rows


def load_pack(trait: str, version: str, data_dir: str | None) -> tuple[Path, dict]:
    path = resolve_trait_json(trait, version, data_dir)
    return path, json.loads(path.read_text(encoding="utf-8"))
