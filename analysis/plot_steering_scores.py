#!/usr/bin/env python3
"""Plots for classifier-based emotion steering eval (summary.csv).

Produces per-emotion target score $S(e,\\ell,\\alpha)$ vs layer and layer×coeff heatmaps.

Example:
    python -m analysis.plot_steering_scores \\
        --summary results/qwen-3b-instruct/emotion_steering_classifier/summary.csv \\
        --figures-dir figures
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import numpy as np
import pandas as pd
import seaborn as sns

ISEAR_ORDER = ["anger", "disgust", "fear", "guilt", "joy", "sadness", "shame"]
COEFF_ORDER = [-2.0, -1.0, 0.0, 1.0, 2.0, 4.0]
LAYER_ORDER = [8, 12, 16, 20]

# Distinct colors for steering coefficients (negative → neutral → positive)
COEFF_COLORS = {
    -2.0: "#2166ac",
    -1.0: "#67a9cf",
    0.0: "#999999",
    1.0: "#ef8a62",
    2.0: "#d6604d",
    4.0: "#b2182b",
}


def load_summary(path: Path, split: str = "emotion_eval") -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["split"] == split].copy()
    df["target_emotion"] = pd.Categorical(df["target_emotion"], categories=ISEAR_ORDER, ordered=True)
    df["layer"] = pd.Categorical(df["layer"], categories=LAYER_ORDER, ordered=True)
    df["coefficient"] = pd.Categorical(df["coefficient"], categories=COEFF_ORDER, ordered=True)
    return df


def _coeff_label(c: float) -> str:
    if c == int(c):
        c = int(c)
    return rf"$\alpha={c}$"


def plot_score_vs_layer(
    df: pd.DataFrame,
    out_path: Path,
    *,
    metric: str = "mean_p_target",
    ylabel: str = r"Target emotion score $S(e,\ell,\alpha)$",
    title: str = "Classifier target score vs. injection layer",
) -> None:
    """7-panel grid: one emotion per row, score vs layer, one line per α."""
    emotions = [e for e in ISEAR_ORDER if e in set(df["target_emotion"])]
    n = len(emotions)
    fig, axes = plt.subplots(n, 1, figsize=(7.5, 2.1 * n), sharex=True)
    if n == 1:
        axes = [axes]

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.0)

    for ax, emo in zip(axes, emotions):
        sub = df[df["target_emotion"] == emo]
        for coeff in COEFF_ORDER:
            csub = sub[sub["coefficient"] == coeff]
            if csub.empty:
                continue
            xs = [int(x) for x in csub["layer"]]
            ys = csub[metric].astype(float).tolist()
            ax.plot(
                xs,
                ys,
                marker="o",
                ms=5,
                lw=1.8,
                color=COEFF_COLORS.get(float(coeff), "#333333"),
                label=_coeff_label(float(coeff)),
            )
        ax.set_ylabel(emo.capitalize())
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True, alpha=0.35)

    axes[-1].set_xlabel("Injection layer $\\ell$")
    axes[0].set_title(title)

    handles = [
        mlines.Line2D([], [], color=COEFF_COLORS[c], marker="o", lw=1.8, label=_coeff_label(c))
        for c in COEFF_ORDER
    ]
    fig.legend(handles=handles, loc="upper center", ncol=len(COEFF_ORDER), bbox_to_anchor=(0.5, 1.02), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_gain_vs_layer(
    df: pd.DataFrame,
    out_path: Path,
) -> None:
    plot_score_vs_layer(
        df,
        out_path,
        metric="gain_vs_unsteered",
        ylabel=r"Gain $\Delta_{\mathrm{base}}(e,\ell,\alpha)$",
        title=r"Target gain vs. unsteered baseline ($\alpha=0$ at same layer)",
    )


def plot_emotion_heatmap(
    df: pd.DataFrame,
    emotion: str,
    metric: str,
    out_path: Path,
    *,
    title: str,
    cmap: str = "YlOrRd",
    center: float | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
) -> None:
    sub = df[df["target_emotion"] == emotion]
    pivot = sub.pivot(index="layer", columns="coefficient", values=metric)
    pivot = pivot.reindex(index=LAYER_ORDER, columns=COEFF_ORDER)
    col_labels = [str(int(c)) if c == int(c) else str(c) for c in COEFF_ORDER]

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    sns.heatmap(
        pivot.astype(float),
        ax=ax,
        annot=True,
        fmt=".2f",
        cmap=cmap,
        center=center,
        vmin=vmin,
        vmax=vmax,
        linewidths=0.4,
        cbar_kws={"label": metric},
        xticklabels=col_labels,
        yticklabels=[str(x) for x in LAYER_ORDER],
    )
    ax.set_xlabel(r"Steering coefficient $\alpha$")
    ax.set_ylabel(r"Layer $\ell$")
    ax.set_title(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_heatmap_grid(
    df: pd.DataFrame,
    out_path: Path,
    *,
    metric: str = "mean_p_target",
    title: str = r"$S(e,\ell,\alpha)$ by emotion",
    cmap: str = "YlOrRd",
    center: float | None = None,
    vmin: float = 0.0,
    vmax: float = 1.0,
) -> None:
    """3×3 grid of layer×coeff heatmaps (7 emotions + empty slots)."""
    emotions = [e for e in ISEAR_ORDER if e in set(df["target_emotion"])]
    ncols = 3
    nrows = int(np.ceil(len(emotions) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.4 * nrows))
    axes = np.atleast_1d(axes).flatten()

    for ax, emo in zip(axes, emotions):
        sub = df[df["target_emotion"] == emo]
        pivot = sub.pivot(index="layer", columns="coefficient", values=metric)
        pivot = pivot.reindex(index=LAYER_ORDER, columns=COEFF_ORDER)
        col_labels = [str(int(c)) if c == int(c) else str(c) for c in COEFF_ORDER]
        sns.heatmap(
            pivot.astype(float),
            ax=ax,
            annot=True,
            fmt=".2f",
            cmap=cmap,
            center=center,
            vmin=vmin,
            vmax=vmax,
            linewidths=0.3,
            cbar=False,
            xticklabels=col_labels,
            yticklabels=[str(x) for x in LAYER_ORDER],
        )
        ax.set_title(emo.capitalize())
        ax.set_xlabel(r"$\alpha$")
        ax.set_ylabel(r"$\ell$")

    for ax in axes[len(emotions) :]:
        ax.axis("off")

    fig.suptitle(title, y=1.01, fontsize=13)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_all(
    summary_path: Path,
    figures_dir: Path,
    split: str = "emotion_eval",
) -> list[Path]:
    df = load_summary(summary_path, split=split)
    out_dir = figures_dir / "steering"
    written: list[Path] = []

    p = out_dir / "score_vs_layer.png"
    plot_score_vs_layer(df, p)
    written.append(p)

    p = out_dir / "gain_vs_layer.png"
    plot_gain_vs_layer(df, p)
    written.append(p)

    p = out_dir / "score_heatmap_grid.png"
    plot_heatmap_grid(
        df,
        p,
        metric="mean_p_target",
        title=r"Target score $S(e,\ell,\alpha)$ (evaluation prompts)",
        cmap="YlOrRd",
        vmin=0.0,
        vmax=1.0,
    )
    written.append(p)

    p = out_dir / "gain_heatmap_grid.png"
    plot_heatmap_grid(
        df,
        p,
        metric="gain_vs_unsteered",
        title=r"Gain $\Delta_{\mathrm{base}}(e,\ell,\alpha)$ vs. unsteered",
        cmap="RdBu_r",
        center=0.0,
        vmin=-0.15,
        vmax=0.35,
    )
    written.append(p)

    per_emo_dir = out_dir / "by_emotion"
    for emo in ISEAR_ORDER:
        if emo not in set(df["target_emotion"]):
            continue
        p = per_emo_dir / f"{emo}_score_heatmap.png"
        plot_emotion_heatmap(
            df,
            emo,
            "mean_p_target",
            p,
            title=f"{emo.capitalize()}: $S(e,\\ell,\\alpha)$",
            cmap="YlOrRd",
            vmin=0.0,
            vmax=1.0,
        )
        written.append(p)

        p = per_emo_dir / f"{emo}_gain_heatmap.png"
        plot_emotion_heatmap(
            df,
            emo,
            "gain_vs_unsteered",
            p,
            title=f"{emo.capitalize()}: $\\Delta_{{\\mathrm{{base}}}}$",
            cmap="RdBu_r",
            center=0.0,
            vmin=-0.15,
            vmax=0.35,
        )
        written.append(p)

    # Copies at figures/ root for easy LaTeX \\includegraphics
    top_names = {
        "score_vs_layer.png": "steering_score_vs_layer.png",
        "gain_vs_layer.png": "steering_gain_vs_layer.png",
        "score_heatmap_grid.png": "steering_score_heatmap.png",
        "gain_heatmap_grid.png": "steering_gain_heatmap.png",
    }
    for src_name, dst_name in top_names.items():
        src = out_dir / src_name
        dst = figures_dir / dst_name
        dst.write_bytes(src.read_bytes())
        written.append(dst)

    return written


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot steering eval scores by layer and emotion.")
    ap.add_argument(
        "--summary",
        type=Path,
        default=Path("results/qwen-3b-instruct/emotion_steering_classifier/summary.csv"),
    )
    ap.add_argument("--figures-dir", type=Path, default=Path("figures"))
    ap.add_argument("--split", default="emotion_eval", choices=("emotion_eval", "neutral"))
    args = ap.parse_args()

    if not args.summary.is_file():
        raise SystemExit(f"Summary not found: {args.summary}")

    paths = plot_all(args.summary, args.figures_dir, split=args.split)
    for p in paths:
        print(f"Wrote {p}")


if __name__ == "__main__":
    main()
