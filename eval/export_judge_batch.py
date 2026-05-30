#!/usr/bin/env python3
"""Export offline LLM judge batches (JSON) for manual / external inference.

Creates JSON files under ``--out-dir`` with stable ``id``, ``system_prompt``,
``eval_prompt``, and ``meta`` per item. Upload ``completed.json`` results and
run ``eval.import_judge_results`` to resume the pipeline.

Example:
    python -m eval.export_judge_batch \\
        --model-tag Qwen2.5-3B-Instruct \\
        --emotion-dir eval_emotion/Qwen2.5-3B-Instruct \\
        --trait-dir eval_trait/Qwen2.5-3B-Instruct \\
        --out-dir results/Qwen2.5-3B-Instruct/judge_batches \\
        --stage all --limit 100
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.judge_batch import (
    build_emotion_pairwise_items,
    build_steer_pairwise_items,
    build_trait_absolute_items,
    build_trait_pairwise_items,
    write_batch,
    write_manifest,
)
from trait.packs import DEFAULT_TRAITS


def main() -> None:
    ap = argparse.ArgumentParser(description="Export offline judge prompt batches as JSON.")
    ap.add_argument("--model-tag", required=True)
    ap.add_argument("--emotion-dir", type=Path, default=None)
    ap.add_argument("--trait-dir", type=Path, default=None)
    ap.add_argument("--steer-emotion", type=Path, default=None)
    ap.add_argument("--steer-trait", type=Path, default=None)
    ap.add_argument("--steer-combo", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--stage", choices=("extraction", "steering", "all"), default="all")
    ap.add_argument("--limit", type=int, default=100, help="max CSV rows per side for extraction judges")
    ap.add_argument("--traits", default="bigfive", help="bigfive | all | comma-separated names")
    ap.add_argument("--also-jsonl", action="store_true", help="write flat .jsonl alongside .json")
    ap.add_argument("--combined", action="store_true", help="also write all_judge_items.json")
    args = ap.parse_args()

    if args.traits == "bigfive":
        traits = list(DEFAULT_TRAITS)
    elif args.traits == "all":
        from trait.packs import discover_traits

        traits = discover_traits("extract", None, None)
    else:
        traits = [t.strip() for t in args.traits.split(",")]

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_batches: list[dict[str, str]] = []

    if args.stage in ("extraction", "all"):
        if args.emotion_dir:
            items = build_emotion_pairwise_items(args.emotion_dir, args.limit)
            path = out_dir / "batch_emotion_pairwise_extraction.json"
            write_batch(path, "emotion_pairwise_extraction", items, args.model_tag)
            manifest_batches.append(
                {"file": path.name, "task": "emotion_pairwise_extraction", "n_items": str(len(items))}
            )
            print(f"wrote {path} ({len(items)} items)")
            if args.also_jsonl:
                _write_jsonl(path, out_dir / "batch_emotion_pairwise_extraction.jsonl")

        if args.trait_dir:
            items = build_trait_pairwise_items(args.trait_dir, traits, args.limit)
            path = out_dir / "batch_trait_pairwise_extraction.json"
            write_batch(path, "trait_pairwise_extraction", items, args.model_tag)
            manifest_batches.append(
                {"file": path.name, "task": "trait_pairwise_extraction", "n_items": str(len(items))}
            )
            print(f"wrote {path} ({len(items)} items)")
            if args.also_jsonl:
                _write_jsonl(path, out_dir / "batch_trait_pairwise_extraction.jsonl")

    if args.stage in ("steering", "all"):
        steer_map = [
            ("steer_emotion", args.steer_emotion),
            ("steer_trait", args.steer_trait),
            ("steer_combo", args.steer_combo),
        ]
        for label, csv_path in steer_map:
            if not csv_path or not csv_path.is_file():
                continue
            pw_items = build_steer_pairwise_items(csv_path)
            if pw_items:
                path = out_dir / f"batch_{label}_pairwise.json"
                write_batch(path, pw_items[0]["task"], pw_items, args.model_tag, {"source_csv": csv_path.name})
                manifest_batches.append({"file": path.name, "task": pw_items[0]["task"], "n_items": str(len(pw_items))})
                print(f"wrote {path} ({len(pw_items)} items)")

            if label in ("steer_trait", "steer_combo"):
                abs_items = build_trait_absolute_items(csv_path)
                if abs_items:
                    path = out_dir / f"batch_{label}_absolute.json"
                    write_batch(path, "trait_absolute_steering", abs_items, args.model_tag, {"source_csv": csv_path.name})
                    manifest_batches.append(
                        {"file": path.name, "task": "trait_absolute_steering", "n_items": str(len(abs_items))}
                    )
                    print(f"wrote {path} ({len(abs_items)} items)")

    manifest = write_manifest(out_dir, manifest_batches, args.model_tag)

    if args.combined and manifest_batches:
        all_items: list[dict] = []
        for entry in manifest_batches:
            data = json.loads((out_dir / entry["file"]).read_text(encoding="utf-8"))
            all_items.extend(data.get("items", []))
        combined_path = out_dir / "all_judge_items.json"
        write_batch(combined_path, "all", all_items, args.model_tag)
        print(f"wrote {combined_path} ({len(all_items)} items total)")
        if args.also_jsonl:
            _write_jsonl(combined_path, out_dir / "all_judge_items.jsonl")

    template = out_dir / "completed.template.json"
    template.write_text(
        json.dumps(
            [
                {
                    "id": "emotion_pairwise_extraction::anger::0_0",
                    "score": 72,
                    "raw_response": "72",
                }
            ],
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nmanifest: {manifest}")
    print(f"template: {template}")
    print(
        "\nNext: run your LLM on each item's system_prompt + eval_prompt, save scores to completed.json, then:\n"
        f"  python -m eval.import_judge_results --batch-dir {out_dir} --results {out_dir}/completed.json"
    )


def _write_jsonl(batch_json: Path, out_jsonl: Path) -> None:
    data = json.loads(batch_json.read_text(encoding="utf-8"))
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for it in data["items"]:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
