"""Run pairwise trait judge over pos/neg inference CSVs."""

from __future__ import annotations

import argparse
import asyncio
import csv
import sys
from pathlib import Path

from eval.common import judge_model, make_openai_client
from trait.packs import DEFAULT_TRAITS, discover_traits
from trait.pairwise_judge import build_pairs, passes, score_pair_text

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


def load_rows(path: Path, limit: int | None = None) -> list[dict]:
    rows: list[dict] = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
            if limit and len(rows) >= limit:
                break
    return rows


async def run_trait(data_dir, trait, client, model, limit, concurrency):
    pos = load_rows(data_dir / f"{trait}_pos.csv", limit)
    neg = load_rows(data_dir / f"{trait}_neg.csv", limit)
    pairs = build_pairs(pos, neg, trait)
    sem = asyncio.Semaphore(concurrency)

    async def one(p):
        async with sem:
            return p, await score_pair_text(p, client, model)

    return await asyncio.gather(*[one(p) for p in pairs])


async def main_async(args) -> None:
    client = make_openai_client()
    model = args.model or judge_model()
    if args.trait == "all":
        traits = discover_traits(args.version, None, None)
    elif args.trait == "bigfive":
        traits = list(DEFAULT_TRAITS)
    else:
        traits = [args.trait]

    out_rows = []
    print(f"{'trait':<16} {'pairs':>5} {'scored':>6} {'mean':>6} {'kept>=%d' % args.threshold:>8}")
    for tr in traits:
        pos_path = Path(args.data_dir) / f"{tr}_pos.csv"
        if not pos_path.is_file():
            print(f"{tr:<16} skip (no CSV)")
            continue
        results = await run_trait(Path(args.data_dir), tr, client, model, args.limit, args.concurrency)
        scored = [s for _, s in results if s is not None]
        mean = sum(scored) / len(scored) if scored else 0.0
        kept = sum(1 for _, s in results if passes(s, args.threshold))
        print(f"{tr:<16} {len(results):>5} {len(scored):>6} {mean:>6.1f} {kept:>8}")
        for p, s in results:
            out_rows.append({"trait": tr, "key": p.key, "score": s, "keep": passes(s, args.threshold)})

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["trait", "key", "score", "keep"])
            w.writeheader()
            w.writerows(out_rows)
        print(f"wrote {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Pairwise trait judge on pos/neg CSVs.")
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--trait", default="bigfive", help="trait name, 'bigfive', or 'all'")
    ap.add_argument("--version", default="extract")
    ap.add_argument("--model", default=None)
    ap.add_argument("--limit", type=int, default=100, help="max CSV rows per side (default 100)")
    ap.add_argument("--threshold", type=float, default=60.0)
    ap.add_argument("--concurrency", type=int, default=5)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
