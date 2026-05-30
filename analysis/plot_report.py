#!/usr/bin/env python3
"""Report figures: pairwise-judge score distributions and steering-vector cosine heatmaps.

Examples:
    python analysis/plot_report.py \\
        --judge-json results/qwen-3b-instruct/deepseek_prompts_markup_extract.json \\
        --collision-csv results/Qwen2.5-3B-Instruct_emotion_trait_collision.csv \\
        --figures-dir figures \\
        --latex-dir docs/latex

    python analysis/plot_report.py \\
        --emotion-dir emotion_vectors/Qwen2.5-3B-Instruct \\
        --trait-dir persona_vectors/Qwen2.5-3B-Instruct \\
        --layer -1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from analysis.compare_vector_spaces import cosine, load_layer_vector

ISEAR_ORDER = ["anger", "disgust", "fear", "guilt", "joy", "sadness", "shame"]
TRAIT_ORDER = ["compassionate", "dependable", "inventive", "nervous", "outgoing"]


def load_judge_scores(path: Path) -> pd.DataFrame:
    with path.open(encoding="utf-8") as f:
        items = json.load(f)
    rows = []
    for item in items:
        raw = item.get("gpt_answer") or item.get("score")
        if raw is None:
            continue
        score = float(raw)
        task = item["task"]
        meta = item.get("meta") or {}
        if task == "emotion_pairwise_extraction":
            label = meta["emotion"]
            kind = "emotion"
        elif task == "trait_pairwise_extraction":
            label = meta["trait"]
            kind = "trait"
        else:
            continue
        rows.append(
            {
                "task": task,
                "kind": kind,
                "label": label,
                "score": score,
                "key": meta.get("key"),
                "id": item.get("id"),
            }
        )
    return pd.DataFrame(rows)


def summarize_judge_scores(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["kind", "label"])["score"]
    out = g.agg(["count", "mean", "std", "median", "min", "max"]).reset_index()
    out["std"] = out["std"].fillna(0.0)
    return out.sort_values(["kind", "label"])


def plot_judge_distributions(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)

    for kind, order, fname in (
        ("emotion", ISEAR_ORDER, "judge_scores_emotion.png"),
        ("trait", TRAIT_ORDER, "judge_scores_trait.png"),
    ):
        sub = df[df["kind"] == kind].copy()
        if sub.empty:
            continue
        labels = [x for x in order if x in set(sub["label"])]
        if not labels:
            labels = sorted(sub["label"].unique())
        sub["label"] = pd.Categorical(sub["label"], categories=labels, ordered=True)

        fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(labels)), 4.2))
        sns.violinplot(
            data=sub,
            x="label",
            y="score",
            order=labels,
            inner="quartile",
            cut=0,
            linewidth=0.8,
            ax=ax,
            color="#6baed6" if kind == "emotion" else "#74c476",
        )
        sns.stripplot(
            data=sub,
            x="label",
            y="score",
            order=labels,
            color="0.25",
            alpha=0.25,
            size=2,
            jitter=0.25,
            ax=ax,
        )
        ax.axhline(50, ls="--", c="0.45", lw=0.8, label="tie (50)")
        ax.set_ylim(-2, 102)
        ax.set_xlabel(kind.capitalize())
        ax.set_ylabel("Pairwise judge score (A vs B, 0–100)")
        ax.set_title(f"DeepSeek pairwise extraction scores ({kind})")
        ax.legend(loc="lower right", frameon=False)
        fig.tight_layout()
        path = out_dir / fname
        fig.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        saved.append(path)

    if not df.empty:
        fig, ax = plt.subplots(figsize=(5.5, 4))
        sns.kdeplot(data=df, x="score", hue="kind", fill=True, alpha=0.35, ax=ax)
        ax.axvline(50, ls="--", c="0.45", lw=0.8)
        ax.set_xlabel("Pairwise judge score")
        ax.set_title("Overall score density")
        ax.legend(title="")
        fig.tight_layout()
        path = out_dir / "judge_scores_overall.png"
        fig.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        saved.append(path)

    return saved


def load_vectors_from_dir(directory: Path, layer: int, suffix: str = "_response_avg_diff.pt") -> dict[str, np.ndarray]:
    vecs: dict[str, np.ndarray] = {}
    for path in sorted(directory.glob(f"*{suffix}")):
        name = path.name[: -len(suffix)]
        vec = load_layer_vector(path, layer)
        if vec is not None:
            vecs[name] = vec
    return vecs


def cosine_matrix(names: list[str], vecs: dict[str, np.ndarray]) -> pd.DataFrame:
    n = len(names)
    mat = np.full((n, n), np.nan)
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if a in vecs and b in vecs:
                mat[i, j] = cosine(vecs[a], vecs[b])
    return pd.DataFrame(mat, index=names, columns=names)


def plot_heatmap(
    mat: pd.DataFrame,
    title: str,
    out_path: Path,
    *,
    vmin: float = -1.0,
    vmax: float = 1.0,
    cmap: str = "RdBu_r",
    annot: bool = True,
) -> None:
    fig_w = max(5.5, 0.55 * mat.shape[1] + 2)
    fig_h = max(4.5, 0.55 * mat.shape[0] + 1.5)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    sns.heatmap(
        mat.astype(float),
        ax=ax,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        annot=annot,
        fmt=".2f",
        linewidths=0.4,
        cbar_kws={"label": "cosine similarity"},
    )
    ax.set_title(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def build_collision_matrix(
    emotion_dir: Path | None,
    trait_dir: Path | None,
    collision_csv: Path | None,
    layer: int,
) -> pd.DataFrame:
    if collision_csv is not None and collision_csv.is_file():
        raw = pd.read_csv(collision_csv, index_col=0)
        return raw

    if emotion_dir is None or trait_dir is None:
        raise ValueError("Provide --collision-csv or both --emotion-dir and --trait-dir")

    emo_vecs = load_vectors_from_dir(emotion_dir, layer)
    trait_vecs = load_vectors_from_dir(trait_dir, layer)
    emotions = [e for e in ISEAR_ORDER if e in emo_vecs] or sorted(emo_vecs)
    traits = [t for t in TRAIT_ORDER if t in trait_vecs] or sorted(trait_vecs)

    rows = []
    for emo in emotions:
        for tr in traits:
            rows.append({"emotion": emo, "trait": tr, "cosine": cosine(emo_vecs[emo], trait_vecs[tr])})
    df = pd.DataFrame(rows)
    return df.pivot(index="emotion", columns="trait", values="cosine")


def export_judge_latex(summary: pd.DataFrame, out_path: Path) -> None:
    lines = [
        "% Auto-generated by analysis/plot_report.py",
        "\\begin{table}[!tbh]",
        "    \\centering",
        "    \\small",
        "    \\begin{tabular}{llrrrr}",
        "    \\hline",
        "    Kind & Label & $n$ & Mean & Median & Std \\\\",
        "    \\hline",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"    {row['kind']} & {row['label']} & {int(row['count'])} & "
            f"{row['mean']:.1f} & {row['median']:.1f} & {row['std']:.1f} \\\\"
        )
    lines.extend(
        [
            "    \\hline",
            "    \\end{tabular}",
            "    \\caption{Pairwise DeepSeek judge scores on Qwen2.5-3B extraction pairs "
            "(0 = B more expressive, 50 = tie, 100 = A more expressive).}",
            "    \\label{tab:judge_scores}",
            "\\end{table}",
        ]
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_collision_latex(collision: pd.DataFrame, out_path: Path, layer: int) -> None:
    traits = list(collision.columns)
    lines = [
        "% Auto-generated by analysis/plot_report.py",
        "\\begin{table}[!tbh]",
        "    \\centering",
        "    \\small",
        "    \\begin{tabular}{l" + "r" * len(traits) + "}",
        "    \\hline",
        "    Emotion & " + " & ".join(traits) + " \\\\",
        "    \\hline",
    ]
    for emo, row in collision.iterrows():
        vals = " & ".join(f"{row[t]:+.2f}" for t in traits)
        lines.append(f"    {emo} & {vals} \\\\")
    lines.extend(
        [
            "    \\hline",
            "    \\end{tabular}",
            f"    \\caption{{Cosine similarity between emotion and trait steering vectors "
            f"(layer index {layer}).}}",
            "    \\label{tab:emotion_trait_collision}",
            "\\end{table}",
        ]
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate report plots and LaTeX fragments.")
    ap.add_argument(
        "--judge-json",
        type=Path,
        default=Path("results/qwen-3b-instruct/deepseek_prompts_markup_extract.json"),
    )
    ap.add_argument("--collision-csv", type=Path, default=None)
    ap.add_argument("--emotion-dir", type=Path, default=None)
    ap.add_argument("--trait-dir", type=Path, default=None)
    ap.add_argument("--layer", type=int, default=-1, help="Layer for vector heatmaps (-1 = last)")
    ap.add_argument("--figures-dir", type=Path, default=Path("figures"))
    ap.add_argument("--latex-dir", type=Path, default=Path("docs/latex"))
    ap.add_argument("--skip-judge", action="store_true")
    ap.add_argument("--skip-vectors", action="store_true")
    args = ap.parse_args()

    if not args.skip_judge and args.judge_json.is_file():
        judge_df = load_judge_scores(args.judge_json)
        summary = summarize_judge_scores(judge_df)
        print(summary.to_string(index=False))
        paths = plot_judge_distributions(judge_df, args.figures_dir)
        for p in paths:
            print(f"Wrote {p}")
        export_judge_latex(summary, args.latex_dir / "judge_scores.tex")
        print(f"Wrote {args.latex_dir / 'judge_scores.tex'}")
    elif not args.skip_judge:
        print(f"Skip judge plots: {args.judge_json} not found")

    if args.skip_vectors:
        return

    collision = build_collision_matrix(
        args.emotion_dir,
        args.trait_dir,
        args.collision_csv,
        args.layer,
    )
    if collision.empty:
        print("Skip vector heatmaps: no collision matrix available")
        return

    plot_heatmap(
        collision,
        f"Emotion × trait vector cosine (layer {args.layer})",
        args.figures_dir / "emotion_trait_collision.png",
    )
    print(f"Wrote {args.figures_dir / 'emotion_trait_collision.png'}")
    export_collision_latex(collision, args.latex_dir / "emotion_trait_collision.tex", args.layer)
    print(f"Wrote {args.latex_dir / 'emotion_trait_collision.tex'}")

    if args.emotion_dir and args.emotion_dir.is_dir():
        emo_vecs = load_vectors_from_dir(args.emotion_dir, args.layer)
        emo_names = [e for e in ISEAR_ORDER if e in emo_vecs] or sorted(emo_vecs)
        emo_mat = cosine_matrix(emo_names, emo_vecs)
        plot_heatmap(
            emo_mat,
            f"Emotion–emotion vector cosine (layer {args.layer})",
            args.figures_dir / "emotion_emotion_cosine.png",
        )
        print(f"Wrote {args.figures_dir / 'emotion_emotion_cosine.png'}")

    if args.trait_dir and args.trait_dir.is_dir():
        trait_vecs = load_vectors_from_dir(args.trait_dir, args.layer)
        trait_names = [t for t in TRAIT_ORDER if t in trait_vecs] or sorted(trait_vecs)
        trait_mat = cosine_matrix(trait_names, trait_vecs)
        plot_heatmap(
            trait_mat,
            f"Trait–trait vector cosine (layer {args.layer})",
            args.figures_dir / "trait_trait_cosine.png",
        )
        print(f"Wrote {args.figures_dir / 'trait_trait_cosine.png'}")


if __name__ == "__main__":
    main()
