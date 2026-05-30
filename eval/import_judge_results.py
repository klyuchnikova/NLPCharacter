#!/usr/bin/env python3
"""Import offline LLM judge results back into pipeline CSVs.

Accepts ``completed.json`` (array or {items:[]}) or ``completed.jsonl``::

    {"id": "emotion_pairwise_extraction::anger::0_0", "score": 72, "raw_response": "72"}

Also accepts ``parsed_result`` or ``response`` instead of ``raw_response``.

Example:
    python -m eval.import_judge_results \\
        --batch-dir results/Qwen2.5-3B-Instruct/judge_batches \\
        --results results/Qwen2.5-3B-Instruct/judge_batches/completed.json \\
        --out-dir results/Qwen2.5-3B-Instruct
"""
from __future__ import annotations

import argparse
from pathlib import Path

from eval.judge_batch import import_to_csvs, merge_results_into_batch


def main() -> None:
    ap = argparse.ArgumentParser(description="Import offline judge results → CSVs.")
    ap.add_argument("--batch-dir", type=Path, required=True, help="dir with batch_*.json exports")
    ap.add_argument("--results", type=Path, required=True, help="completed.json or .jsonl")
    ap.add_argument("--out-dir", type=Path, default=None, help="defaults to parent of batch-dir")
    ap.add_argument("--threshold", type=float, default=60.0)
    ap.add_argument(
        "--merge-completed",
        action="store_true",
        help="also write batch_*_completed.json with scores filled in",
    )
    args = ap.parse_args()

    out_dir = args.out_dir or args.batch_dir.parent
    written = import_to_csvs(args.batch_dir, args.results, out_dir, args.threshold)
    print("Wrote:")
    for p in written:
        print(f"  {p}")

    if args.merge_completed:
        for batch_path in sorted(args.batch_dir.glob("batch_*.json")):
            if batch_path.name.endswith("_completed.json"):
                continue
            out = merge_results_into_batch(batch_path, args.results)
            print(f"  merged {out}")


if __name__ == "__main__":
    main()
