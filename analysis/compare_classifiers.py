#!/usr/bin/env python3
"""Rescore steering generations with multiple classifier profiles and compare gains.

Example:
    python -m analysis.compare_classifiers \\
        --generations results/qwen-3b-instruct/emotion_steering_classifier/generations.csv \\
        --profiles goemotions_isear7,goemotions_native,isear7_ft \\
        --figures-dir figures/classifier_compare
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from analysis.plot_steering_scores import COEFF_ORDER, ISEAR_ORDER, LAYER_ORDER, plot_heatmap_grid
from emotion.classifier_profiles import PROFILES, resolve_profile
from emotion.scorer import EmotionScorer
from eval_emotion_steering import score_generations, summarize_scores

DEFAULT_PROFILES = ("goemotions_isear7", "goemotions_native", "isear7_ft")


def peak_gains(summary: pd.DataFrame, split: str = "emotion_eval") -> pd.DataFrame:
    sub = summary[(summary["split"] == split) & (summary["coefficient"] != 0.0)]
    rows = []
    for emo in ISEAR_ORDER:
        e = sub[sub["target_emotion"] == emo]
        if e.empty:
            continue
        best = e.loc[e["gain_vs_unsteered"].idxmax()]
        rows.append(
            {
                "emotion": emo,
                "layer": int(best["layer"]),
                "coefficient": float(best["coefficient"]),
                "gain_vs_unsteered": float(best["gain_vs_unsteered"]),
                "mean_p_target": float(best["mean_p_target"]),
            }
        )
    return pd.DataFrame(rows)


def plot_peak_gain_bars(peaks: dict[str, pd.DataFrame], out_path: Path) -> None:
    profiles = list(peaks.keys())
    x = np.arange(len(ISEAR_ORDER))
    width = 0.8 / max(len(profiles), 1)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for i, prof in enumerate(profiles):
        df = peaks[prof].set_index("emotion").reindex(ISEAR_ORDER)
        offset = (i - (len(profiles) - 1) / 2) * width
        ax.bar(x + offset, df["gain_vs_unsteered"].fillna(0), width=width, label=prof)
    ax.axhline(0, c="0.4", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(ISEAR_ORDER, rotation=30, ha="right")
    ax.set_ylabel(r"Peak $\Delta_{\mathrm{base}}$")
    ax.set_title("Peak steering gain by classifier profile")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _parse_device(device: str | None) -> int | str | None:
    if device is None:
        return None
    if device.isdigit():
        return int(device)
    return device


def compare_profiles(
    generations_path: Path,
    profiles: list[str],
    figures_dir: Path,
    coefficients: list[float],
    batch_size: int,
    device: int | str | None,
) -> dict:
    gen_df = pd.read_csv(generations_path)
    results: dict = {"profiles": {}, "peaks": {}}

    for name in profiles:
        prof = resolve_profile(name)
        print(f"\n=== {name}: {prof.description} ===")
        scorer = EmotionScorer(profile=prof, device=device, label_mode="isear7")
        scores = score_generations(gen_df, scorer, batch_size)
        summary = summarize_scores(scores, coefficients)
        peaks = peak_gains(summary)
        results["profiles"][name] = {
            "description": prof.description,
            "model": prof.model_name,
            "summary_rows": len(summary),
        }
        results["peaks"][name] = peaks
        print(peaks.to_string(index=False))

        prof_dir = figures_dir / name
        plot_heatmap_grid(
            summary[summary["split"] == "emotion_eval"],
            prof_dir / "gain_heatmap.png",
            metric="gain_vs_unsteered",
            title=f"{name}: $\\Delta_{{\\mathrm{{base}}}}$",
            cmap="RdBu_r",
            center=0.0,
            vmin=-0.15,
            vmax=0.35,
        )
        print(f"Wrote {prof_dir / 'gain_heatmap.png'}")

    plot_peak_gain_bars(results["peaks"], figures_dir / "peak_gain_by_classifier.png")
    print(f"\nWrote {figures_dir / 'peak_gain_by_classifier.png'}")

    # Combined CSV
    combined = []
    for name, peaks in results["peaks"].items():
        p = peaks.copy()
        p["profile"] = name
        combined.append(p)
    combined_df = pd.concat(combined, ignore_index=True)
    out_csv = figures_dir / "peak_gains_by_classifier.csv"
    combined_df.to_csv(out_csv, index=False)
    print(f"Wrote {out_csv}")

    manifest = figures_dir / "manifest.json"
    manifest.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare steering metrics across classifier profiles.")
    ap.add_argument(
        "--generations",
        type=Path,
        default=Path("results/qwen-3b-instruct/emotion_steering_classifier/generations.csv"),
    )
    ap.add_argument(
        "--profiles",
        default=",".join(DEFAULT_PROFILES),
        help=f"Comma-separated profile names. Available: {', '.join(sorted(PROFILES))}",
    )
    ap.add_argument("--figures-dir", type=Path, default=Path("figures/classifier_compare"))
    ap.add_argument("--coefficients", default="-2,-1,0,1,2,4")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default=None, help="cuda:0 or 0")
    args = ap.parse_args()

    if not args.generations.is_file():
        raise SystemExit(f"Missing {args.generations}")

    coeffs = [float(x) for x in args.coefficients.split(",")]
    profiles = [p.strip() for p in args.profiles.split(",") if p.strip()]
    compare_profiles(
        args.generations,
        profiles,
        args.figures_dir,
        coeffs,
        args.batch_size,
        _parse_device(args.device),
    )


if __name__ == "__main__":
    main()
