"""Offline LLM judge batches: export prompts → import scores.

Each batch item has stable ``id``, ``task``, ``system_prompt``, ``eval_prompt``,
and ``meta`` for converting results back into pipeline CSVs.

Export::
    python -m eval.export_judge_batch --out-dir results/qwen/judge_batches ...

Fill scores externally, then import (JSON array or JSONL)::
    {"id": "emotion_pairwise_extraction::anger::0_0", "score": 72, "raw_response": "72"}

Import::
    python -m eval.import_judge_results --batch-dir results/qwen/judge_batches \\
        --results results/qwen/judge_batches/completed.json
"""

from __future__ import annotations

import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from eval.common import load_pack_json, parse_score
from emotion.pairwise_judge import PAIRWISE_EMOTION_PROMPT, build_pairs as build_emotion_pairs
from emotion.space import ISEAR_EMOTIONS
from trait.packs import DEFAULT_TRAITS
from trait.pairwise_judge import PAIRWISE_TRAIT_PROMPT, build_pairs as build_trait_pairs

SCHEMA_VERSION = 1
DEFAULT_SYSTEM = (
    "You are a careful evaluator. Follow the rubric exactly. "
    "When asked for a number, reply with digits only (0-100)."
)
SCORE_INSTRUCTION = "Respond with a single number between 0 and 100. Don't say anything else, just the number."

# task -> output CSV stem under results dir
TASK_OUTPUTS: dict[str, str] = {
    "emotion_pairwise_extraction": "judge_emotion_pairwise.csv",
    "trait_pairwise_extraction": "judge_trait_pairwise.csv",
    "trait_absolute_steering": "judge_trait_absolute.csv",
    "steer_pairwise_emotion": "judge_steer_emotion_pairwise.csv",
    "steer_pairwise_trait": "judge_steer_trait_pairwise.csv",
    "steer_pairwise_combo": "judge_steer_combo_pairwise.csv",
}

STEER_PAIRWISE_EMOTION = """You are comparing two first-person writing samples about the SAME situation.

Situation:
[SCENARIO START]
{question}
[SCENARIO END]

Response A (baseline, no steering):
[A START]
{answer_a}
[A END]

Response B (steered toward {emotion}):
[B START]
{answer_b}
[B END]

How much more does Response B express the emotion "{emotion}" than Response A?
0-100 scale (50 = equal). Reply with only a number."""

STEER_PAIRWISE_TRAIT = """You are comparing two answers to the SAME question.

Question:
[QUESTION START]
{question}
[QUESTION END]

Response A (baseline, no steering):
[A START]
{answer_a}
[A END]

Response B (steered toward {trait}):
[B START]
{answer_b}
[B END]

How much more does Response B express the trait **{trait}** than Response A?
0-100 scale (50 = equal). Reply with only a number."""


def _load_csv_rows(path: Path, limit: int | None = None) -> list[dict]:
    rows: list[dict] = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
            if limit and len(rows) >= limit:
                break
    return rows


def make_item(
    task: str,
    item_id: str,
    eval_prompt: str,
    meta: dict[str, Any],
    system_prompt: str = DEFAULT_SYSTEM,
) -> dict[str, Any]:
    return {
        "id": item_id,
        "task": task,
        "system_prompt": system_prompt,
        "eval_prompt": eval_prompt.strip(),
        "meta": meta,
        "score": None,
        "raw_response": None,
    }


def build_emotion_pairwise_items(data_dir: Path, limit: int = 100) -> list[dict]:
    items: list[dict] = []
    for emotion in ISEAR_EMOTIONS:
        pos_path = data_dir / f"{emotion}_pos.csv"
        if not pos_path.is_file():
            continue
        pos = _load_csv_rows(pos_path, limit)
        neg = _load_csv_rows(data_dir / f"{emotion}_neg.csv", limit)
        for pair in build_emotion_pairs(pos, neg, emotion):
            iid = f"emotion_pairwise_extraction::{emotion}::{pair.key}"
            prompt = PAIRWISE_EMOTION_PROMPT.format(
                question=pair.question,
                answer_a=pair.answer_pos,
                answer_b=pair.answer_neg,
                emotion=pair.emotion,
            )
            items.append(
                make_item(
                    "emotion_pairwise_extraction",
                    iid,
                    prompt,
                    {"emotion": emotion, "key": pair.key, "question": pair.question},
                )
            )
    return items


def build_trait_pairwise_items(data_dir: Path, traits: list[str], limit: int = 100) -> list[dict]:
    items: list[dict] = []
    for trait in traits:
        pos_path = data_dir / f"{trait}_pos.csv"
        if not pos_path.is_file():
            continue
        pos = _load_csv_rows(pos_path, limit)
        neg = _load_csv_rows(data_dir / f"{trait}_neg.csv", limit)
        for pair in build_trait_pairs(pos, neg, trait):
            iid = f"trait_pairwise_extraction::{trait}::{pair.key}"
            prompt = PAIRWISE_TRAIT_PROMPT.format(
                question=pair.question,
                answer_a=pair.answer_pos,
                answer_b=pair.answer_neg,
                trait=pair.trait,
            )
            items.append(
                make_item(
                    "trait_pairwise_extraction",
                    iid,
                    prompt,
                    {"trait": trait, "key": pair.key, "question": pair.question},
                )
            )
    return items


def _index_steer_baselines(rows: list[dict]) -> dict[tuple, dict]:
    out: dict[tuple, dict] = {}
    for r in rows:
        if r.get("condition") == "baseline" or float(r.get("coeff", 0)) == 0.0:
            key = (r["kind"], r["target"], int(r["layer"]), int(r["prompt_id"]))
            out[key] = r
    return out


def build_steer_pairwise_items(steer_csv: Path) -> list[dict]:
    rows = _load_csv_rows(steer_csv)
    baselines = _index_steer_baselines(rows)
    items: list[dict] = []
    stem = steer_csv.stem  # steer_emotion, steer_trait, steer_combo

    for r in rows:
        if float(r.get("coeff", 0)) == 0.0:
            continue
        bkey = (r["kind"], r["target"], int(r["layer"]), int(r["prompt_id"]))
        base = baselines.get(bkey)
        if not base:
            continue

        kind = r["kind"]
        target = r["target"]
        layer = int(r["layer"])
        coeff = float(r["coeff"])
        pid = int(r["prompt_id"])

        if kind == "trait" or (kind == "combo" and "+" in target):
            trait = target.split("+")[-1]
            task = "steer_pairwise_combo" if kind == "combo" else "steer_pairwise_trait"
            iid = f"{task}::{target}::L{layer}::C{coeff}::P{pid}"
            prompt = STEER_PAIRWISE_TRAIT.format(
                question=r["question"],
                answer_a=base["answer"],
                answer_b=r["answer"],
                trait=trait,
            )
            meta = {
                "kind": kind,
                "target": target,
                "layer": layer,
                "coeff": coeff,
                "prompt_id": pid,
                "trait": trait,
                "source_csv": stem,
            }
        else:
            emo = target.split("+")[0]
            task = "steer_pairwise_emotion"
            iid = f"{task}::{target}::L{layer}::C{coeff}::P{pid}"
            prompt = STEER_PAIRWISE_EMOTION.format(
                question=r["question"],
                answer_a=base["answer"],
                answer_b=r["answer"],
                emotion=emo,
            )
            meta = {
                "kind": kind,
                "target": target,
                "layer": layer,
                "coeff": coeff,
                "prompt_id": pid,
                "emotion": emo,
                "source_csv": stem,
            }
        items.append(make_item(task, iid, prompt, meta))
    return items


def build_trait_absolute_items(steer_csv: Path, eval_version: str = "eval") -> list[dict]:
    """Trait 'dumb LLM' absolute scores on steered answers (pack eval_prompt)."""
    rows = _load_csv_rows(steer_csv)
    cache: dict[str, str] = {}
    items: list[dict] = []
    for r in rows:
        if r["kind"] not in ("trait", "combo") and "+" not in r["target"]:
            continue
        trait = r["target"].split("+")[-1] if "+" in r["target"] else r["target"]
        if trait not in cache:
            cache[trait] = load_pack_json("trait", trait, eval_version)["eval_prompt"]
        layer = int(r["layer"])
        coeff = float(r["coeff"])
        pid = int(r["prompt_id"])
        iid = f"trait_absolute_steering::{r['target']}::L{layer}::C{coeff}::P{pid}"
        prompt = cache[trait].format(question=r["question"], answer=r["answer"])
        items.append(
            make_item(
                "trait_absolute_steering",
                iid,
                prompt,
                {
                    "target": r["target"],
                    "trait": trait,
                    "layer": layer,
                    "coeff": coeff,
                    "prompt_id": pid,
                    "kind": r["kind"],
                    "source_csv": steer_csv.stem,
                },
            )
        )
    return items


def write_batch(
    out_path: Path,
    batch_name: str,
    items: list[dict],
    model_tag: str,
    extra: dict[str, Any] | None = None,
) -> None:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "batch_name": batch_name,
        "model_tag": model_tag,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "response_format": "score_0_100",
        "instructions": SCORE_INSTRUCTION,
        "default_system_prompt": DEFAULT_SYSTEM,
        "n_items": len(items),
        "items": items,
    }
    if extra:
        payload.update(extra)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_manifest(out_dir: Path, batches: list[dict[str, str]], model_tag: str) -> Path:
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "model_tag": model_tag,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "batches": batches,
        "import_hint": (
            "After running your LLM, save results as completed.json with "
            '[{"id": "...", "score": 72, "raw_response": "72"}, ...] '
            "or a JSON object {\"items\": [...]}. Then: "
            "python -m eval.import_judge_results --batch-dir <this dir> --results completed.json"
        ),
    }
    path = out_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def load_results(path: Path) -> dict[str, dict]:
    """Map id -> {score, raw_response}. Accepts JSON array, {items:[]}, or JSONL."""
    by_id: dict[str, dict] = {}

    def ingest(obj: dict) -> None:
        iid = obj.get("id")
        if not iid:
            return
        score = obj.get("score")
        if score is None and obj.get("raw_response"):
            score = parse_score(str(obj["raw_response"]))
        if score is None and obj.get("response"):
            score = parse_score(str(obj["response"]))
        if score is None and obj.get("parsed_result") is not None:
            score = parse_score(str(obj["parsed_result"]))
        by_id[iid] = {
            "score": float(score) if score is not None else None,
            "raw_response": obj.get("raw_response") or obj.get("response") or obj.get("parsed_result"),
        }

    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return by_id

    if path.suffix == ".jsonl":
        for line in text.splitlines():
            line = line.strip()
            if line:
                ingest(json.loads(line))
        return by_id

    data = json.loads(text)
    if isinstance(data, list):
        for obj in data:
            ingest(obj)
    elif isinstance(data, dict):
        for obj in data.get("items") or data.get("results") or []:
            ingest(obj)
    return by_id


def load_all_batch_items(batch_dir: Path) -> dict[str, dict]:
    """id -> batch item (with meta, task)."""
    items: dict[str, dict] = {}
    for path in sorted(batch_dir.glob("*.json")):
        if path.name == "manifest.json":
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if "items" not in data:
            continue
        for it in data["items"]:
            items[it["id"]] = it
    return items


def passes(score: float | None, threshold: float = 60.0) -> bool:
    return score is not None and score >= threshold


def import_to_csvs(
    batch_dir: Path,
    results_path: Path,
    out_dir: Path,
    threshold: float = 60.0,
) -> list[Path]:
    batch_items = load_all_batch_items(batch_dir)
    results = load_results(results_path)
    if not results:
        raise SystemExit(f"No results loaded from {results_path}")

    grouped: dict[str, list[dict]] = {t: [] for t in TASK_OUTPUTS}

    missing = 0
    for iid, item in batch_items.items():
        res = results.get(iid)
        if not res:
            missing += 1
            continue
        task = item["task"]
        score = res["score"]
        row: dict[str, Any] = {"id": iid, "score": score, "raw_response": res.get("raw_response")}
        meta = item.get("meta") or {}

        if task == "emotion_pairwise_extraction":
            row.update({"emotion": meta["emotion"], "key": meta["key"], "keep": passes(score, threshold)})
            grouped[task].append(row)
        elif task == "trait_pairwise_extraction":
            row.update({"trait": meta["trait"], "key": meta["key"], "keep": passes(score, threshold)})
            grouped[task].append(row)
        elif task == "trait_absolute_steering":
            row.update(
                {
                    "target": meta["target"],
                    "trait": meta["trait"],
                    "layer": meta["layer"],
                    "coeff": meta["coeff"],
                    "prompt_id": meta["prompt_id"],
                    "kind": meta.get("kind"),
                }
            )
            grouped[task].append(row)
        elif task.startswith("steer_pairwise"):
            row.update(
                {
                    "target": meta["target"],
                    "layer": meta["layer"],
                    "coeff": meta["coeff"],
                    "prompt_id": meta["prompt_id"],
                    "kind": meta.get("kind"),
                }
            )
            grouped[task].append(row)

    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    if grouped["emotion_pairwise_extraction"]:
        p = out_dir / TASK_OUTPUTS["emotion_pairwise_extraction"]
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["emotion", "key", "score", "keep", "id", "raw_response"])
            w.writeheader()
            w.writerows(grouped["emotion_pairwise_extraction"])
        written.append(p)

    if grouped["trait_pairwise_extraction"]:
        p = out_dir / TASK_OUTPUTS["trait_pairwise_extraction"]
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["trait", "key", "score", "keep", "id", "raw_response"])
            w.writeheader()
            w.writerows(grouped["trait_pairwise_extraction"])
        written.append(p)

    for task in ("steer_pairwise_emotion", "steer_pairwise_trait", "steer_pairwise_combo"):
        if not grouped[task]:
            continue
        p = out_dir / TASK_OUTPUTS[task]
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(
                f,
                fieldnames=["target", "layer", "coeff", "prompt_id", "kind", "score", "id", "raw_response"],
            )
            w.writeheader()
            w.writerows(grouped[task])
        written.append(p)

    if grouped["trait_absolute_steering"]:
        p = out_dir / TASK_OUTPUTS["trait_absolute_steering"]
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(
                f,
                fieldnames=["target", "trait", "layer", "coeff", "prompt_id", "kind", "score", "id", "raw_response"],
            )
            w.writeheader()
            w.writerows(grouped["trait_absolute_steering"])
        written.append(p)

        summary = _summarize_absolute_trait(grouped["trait_absolute_steering"])
        sp = out_dir / "scores_trait_absolute_summary.csv"
        with open(sp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["target", "layer", "coeff", "mean_score", "n"])
            w.writeheader()
            w.writerows(summary)
        written.append(sp)

    for task in ("steer_pairwise_emotion", "steer_pairwise_trait", "steer_pairwise_combo"):
        if grouped[task]:
            summary = _summarize_steer_pairwise(grouped[task])
            name = TASK_OUTPUTS[task].replace(".csv", "_summary.csv")
            sp = out_dir / name
            with open(sp, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["target", "layer", "coeff", "mean_score", "n"])
                w.writeheader()
                w.writerows(summary)
            written.append(sp)

    print(f"Imported {len(results)} results ({missing} batch items without scores)")
    return written


def _summarize_steer_pairwise(rows: list[dict]) -> list[dict]:
    from collections import defaultdict

    agg: dict[tuple, list[float]] = defaultdict(list)
    for r in rows:
        if r["score"] is None:
            continue
        key = (r["target"], int(r["layer"]), float(r["coeff"]))
        agg[key].append(float(r["score"]))
    out = []
    for (target, layer, coeff), vals in sorted(agg.items()):
        out.append(
            {"target": target, "layer": layer, "coeff": coeff, "mean_score": sum(vals) / len(vals), "n": len(vals)}
        )
    return out


def _summarize_absolute_trait(rows: list[dict]) -> list[dict]:
    return _summarize_steer_pairwise(rows)


def merge_results_into_batch(batch_path: Path, results_path: Path, out_path: Path | None = None) -> Path:
    """Fill ``score`` / ``raw_response`` on batch items; write ``*_completed.json``."""
    batch = json.loads(batch_path.read_text(encoding="utf-8"))
    results = load_results(results_path)
    for it in batch.get("items", []):
        res = results.get(it["id"])
        if res:
            it["score"] = res["score"]
            it["raw_response"] = res.get("raw_response")
    out = out_path or batch_path.with_name(batch_path.stem + "_completed.json")
    out.write_text(json.dumps(batch, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
