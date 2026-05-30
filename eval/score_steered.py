"""Score steered generations: cheap metric ('dumb test') + pairwise LLM judge.

Reads CSV from ``eval.steer_eval`` and writes summary tables.

**Dumb test (emotions):** GoEmotions encoder target score (no API).
**Dumb test (traits):** pack ``eval_prompt`` via LLM 0-100 (needs OPENROUTER_API_KEY).
**Pairwise LLM:** baseline vs steered — how much more does steered express the target?

Usage:
    python -m eval.score_steered --csv results/steer_emotion.csv --mode dumb
    python -m eval.score_steered --csv results/steer_emotion.csv --mode pairwise
    python -m eval.score_steered --csv results/steer_trait.csv --mode both --out results/trait_scores.csv
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import sys
from collections import defaultdict
from pathlib import Path

from eval.common import judge_model, load_pack_json, make_openai_client, parse_score
from emotion import metrics
from emotion.classifier_encoder import ClassifierBasedEncoder

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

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


def load_steer_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def index_baseline(rows: list[dict]) -> dict[tuple, dict]:
    """Key: (kind, target, layer, prompt_id) -> baseline row."""
    out = {}
    for r in rows:
        if r.get("condition") == "baseline" or float(r.get("coeff", 0)) == 0.0:
            key = (r["kind"], r["target"], int(r["layer"]), int(r["prompt_id"]))
            out[key] = r
    return out


def score_emotion_dumb(rows: list[dict], encoder: ClassifierBasedEncoder) -> dict:
    agg: dict[tuple, list[float]] = defaultdict(list)
    for r in rows:
        if r["kind"] not in ("emotion", "combo"):
            continue
        label = r["target"].split("+")[0]
        s = metrics.target_score(encoder.encode(r["answer"]), label, encoder.space)
        agg[(r["target"], int(r["layer"]), float(r["coeff"]))].append(s)
    return {k: sum(v) / len(v) for k, v in agg.items() if v}


async def score_trait_dumb(rows: list[dict], client, model: str, eval_version: str) -> dict:
    cache_prompt: dict[str, str] = {}
    sem = asyncio.Semaphore(8)
    agg: dict[tuple, list[float]] = defaultdict(list)

    async def one(r):
        trait = r["target"].split("+")[-1] if "+" in r["target"] else r["target"]
        if r["kind"] == "emotion" and "+" not in r["target"]:
            return
        if trait not in cache_prompt:
            pack = load_pack_json("trait", trait, eval_version)
            cache_prompt[trait] = pack["eval_prompt"]
        prompt = cache_prompt[trait].format(question=r["question"], answer=r["answer"])
        async with sem:
            for attempt in range(4):
                try:
                    resp = await client.chat.completions.create(
                        model=model, messages=[{"role": "user", "content": prompt}], max_tokens=8, temperature=0
                    )
                    s = parse_score(resp.choices[0].message.content)
                    if s is not None:
                        key = (r["target"], int(r["layer"]), float(r["coeff"]))
                        agg[key].append(s)
                    return
                except Exception:
                    if attempt == 3:
                        raise
                    await asyncio.sleep(2.0**attempt)

    await asyncio.gather(*[one(r) for r in rows if r["kind"] in ("trait", "combo") or "+" in r["target"]])
    return {k: sum(v) / len(v) for k, v in agg.items() if v}


async def score_pairwise_steered(rows: list[dict], client, model: str) -> dict:
    baselines = index_baseline(rows)
    sem = asyncio.Semaphore(8)
    agg: dict[tuple, list[float]] = defaultdict(list)

    async def one(r):
        if float(r.get("coeff", 0)) == 0.0:
            return
        key = (r["kind"], r["target"], int(r["layer"]), int(r["prompt_id"]))
        base = baselines.get(key)
        if not base:
            return
        if r["kind"] == "trait" or (r["kind"] == "combo" and "+" in r["target"] and r["target"].split("+")[1]):
            trait = r["target"].split("+")[-1] if "+" in r["target"] else r["target"]
            content = STEER_PAIRWISE_TRAIT.format(
                question=r["question"], answer_a=base["answer"], answer_b=r["answer"], trait=trait
            )
        else:
            emo = r["target"].split("+")[0] if "+" in r["target"] else r["target"]
            content = STEER_PAIRWISE_EMOTION.format(
                question=r["question"], answer_a=base["answer"], answer_b=r["answer"], emotion=emo
            )
        async with sem:
            for attempt in range(4):
                try:
                    resp = await client.chat.completions.create(
                        model=model, messages=[{"role": "user", "content": content}], max_tokens=8, temperature=0
                    )
                    s = parse_score(resp.choices[0].message.content)
                    if s is not None:
                        agg[(r["target"], int(r["layer"]), float(r["coeff"]))].append(s)
                    return
                except Exception:
                    if attempt == 3:
                        raise
                    await asyncio.sleep(2.0**attempt)

    await asyncio.gather(*[one(r) for r in rows])
    return {k: sum(v) / len(v) for k, v in agg.items() if v}


def print_summary(title: str, scores: dict) -> None:
    print(f"\n{title}")
    print(f"{'target':<20} {'layer':>5} {'coeff':>6} {'mean':>8} {'n':>4}")
    for (target, layer, coeff), mean in sorted(scores.items()):
        print(f"{target:<20} {layer:>5} {coeff:>6.1f} {mean:>8.2f}")


async def main_async(args) -> None:
    rows = load_steer_csv(args.csv)
    out_rows: list[dict] = []

    if args.mode in ("dumb", "both"):
        if any(r["kind"] in ("emotion", "combo") for r in rows):
            enc = ClassifierBasedEncoder()
            emo_scores = score_emotion_dumb(rows, enc)
            print_summary("Dumb test (GoEmotions encoder)", emo_scores)
            for (target, layer, coeff), mean in emo_scores.items():
                out_rows.append(
                    {"metric": "dumb_encoder", "target": target, "layer": layer, "coeff": coeff, "mean_score": mean}
                )

        if any(r["kind"] in ("trait", "combo") for r in rows):
            client = make_openai_client()
            trait_scores = await score_trait_dumb(rows, client, args.model or judge_model(), args.eval_version)
            print_summary("Dumb test (trait eval_prompt LLM)", trait_scores)
            for (target, layer, coeff), mean in trait_scores.items():
                out_rows.append(
                    {"metric": "dumb_llm_trait", "target": target, "layer": layer, "coeff": coeff, "mean_score": mean}
                )

    if args.mode in ("pairwise", "both"):
        client = make_openai_client()
        pw = await score_pairwise_steered(rows, client, args.model or judge_model())
        print_summary("Pairwise LLM (steered vs baseline)", pw)
        for (target, layer, coeff), mean in pw.items():
            out_rows.append(
                {"metric": "pairwise_llm", "target": target, "layer": layer, "coeff": coeff, "mean_score": mean}
            )

    if args.out and out_rows:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["metric", "target", "layer", "coeff", "mean_score"])
            w.writeheader()
            w.writerows(out_rows)
        print(f"\nwrote {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Score steered CSV (dumb + pairwise LLM).")
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--mode", choices=("dumb", "pairwise", "both"), default="both")
    ap.add_argument("--model", default=None)
    ap.add_argument("--eval-version", default="eval")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
