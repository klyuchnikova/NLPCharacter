"""Export steering evaluation CSVs to LaTeX tables and report snippets."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ISEAR_EMOTIONS = [
    "anger",
    "disgust",
    "fear",
    "guilt",
    "joy",
    "sadness",
    "shame",
]


def _tex_escape(s: str) -> str:
    return (
        str(s)
        .replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
    )


def dataframe_to_latex_tabular(df: pd.DataFrame, float_fmt: str = "{:.3f}") -> str:
    cols = list(df.columns)
    header = " & ".join(_tex_escape(c) for c in cols) + " \\\\"
    lines = ["\\hline", header, "\\hline"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                cells.append(float_fmt.format(v))
            else:
                cells.append(_tex_escape(v))
        lines.append(" & ".join(cells) + " \\\\")
    lines.append("\\hline")
    return "\n".join(lines)


def export_best_layers_table(best_path: Path, out_path: Path) -> str:
    df = pd.read_csv(best_path)
    show = df[
        [
            "target_emotion",
            "criterion",
            "layer",
            "coefficient",
            "mean_p_target",
            "gain_vs_unsteered",
            "gain_other_vs_unsteered",
        ]
    ].copy()
    show.columns = ["Emotion", "Criterion", "Layer", "Coeff", "S(e)", "Δ_base", "Δ_other"]
    tabular = dataframe_to_latex_tabular(show, float_fmt="{:.3f}")
    caption = "Best steering configurations per emotion (classifier-based metrics)."
    body = f"""\\begin{{table}}[t]
\\centering
\\small
\\begin{{tabular}}{{|l|l|r|r|r|r|r|}}
{tabular}
\\caption{{{caption}}}
\\label{{tab:steering_best_layers}}
\\end{{table}}
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(body, encoding="utf-8")
    return body


def export_gain_heatmap_summary(summary_path: Path, out_path: Path, split: str = "emotion_eval") -> str:
    """Pivot layer × coeff mean Δ_base for each emotion (for text table)."""
    df = pd.read_csv(summary_path)
    df = df[(df["split"] == split) & (df["coefficient"] != 0.0)]
    rows = []
    for emo in ISEAR_EMOTIONS:
        sub = df[df["target_emotion"] == emo]
        if sub.empty:
            continue
        best = sub.loc[sub["gain_vs_unsteered"].idxmax()]
        rows.append(
            {
                "Emotion": emo,
                "Best layer": int(best["layer"]),
                "Best α": float(best["coefficient"]),
                "Δ_base": float(best["gain_vs_unsteered"]),
                "S_other": float(best["mean_p_other"]),
            }
        )
    show = pd.DataFrame(rows)
    tabular = dataframe_to_latex_tabular(show, float_fmt="{:.3f}")
    body = f"""\\begin{{table}}[t]
\\centering
\\small
\\begin{{tabular}}{{|l|r|r|r|r|}}
{tabular}
\\caption{{Peak target-emotion gain $\\Delta_{{\\mathrm{{base}}}}$ on held-out evaluation prompts.}}
\\label{{tab:steering_peak_gain}}
\\end{{table}}
"""
    out_path.write_text(body, encoding="utf-8")
    return body


def _clean_response(text: str, max_len: int = 320) -> str:
    """Strip prompt echo and chat-template debris from generated text."""
    s = str(text).strip()
    if "assistant\n" in s:
        s = s.rsplit("assistant\n", 1)[-1]
    s = s.replace("\n", " ").strip()
    # Drop leading instruction echo (common when generation starts mid-prompt)
    for marker in (
        "Keep it to several natural sentences.",
        "Keep it to 4-6 natural sentences.",
        ", what you noticed, and how you responded.",
        "and how you responded. Keep it to several natural sentences.",
    ):
        if marker in s[:200]:
            s = s.split(marker, 1)[-1].strip()
    if s.startswith("assistant"):
        s = s[len("assistant") :].strip()
    s = " ".join(s.split())
    if len(s) > max_len:
        s = s[: max_len - 1].rsplit(" ", 1)[0] + "…"
    return s


def export_sample_outputs(
    scores_path: Path,
    out_path: Path,
    best_path: Path | None = None,
) -> str:
    """Qualitative samples at best (layer, α) per emotion for tab:output."""
    scores = pd.read_csv(scores_path)
    scores = scores[scores["split"] == "emotion_eval"]
    best_path = best_path or scores_path.parent / "best_layers.csv"
    configs = pd.read_csv(best_path)
    configs = configs[configs["criterion"] == "emotion_eval_gain_vs_unsteered"]

    samples = []
    for emo in ISEAR_EMOTIONS:
        cfg = configs[configs["target_emotion"] == emo]
        if cfg.empty:
            continue
        row_cfg = cfg.iloc[0]
        sub = scores[
            (scores["target_emotion"] == emo)
            & (scores["layer"] == row_cfg["layer"])
            & (scores["coefficient"] == row_cfg["coefficient"])
        ]
        if sub.empty:
            continue
        row = sub.iloc[0]
        text = _clean_response(row.get("response", ""))
        if not text:
            continue
        samples.append(
            f"\\textbf{{{emo.capitalize()}}} "
            f"(layer~{int(row_cfg['layer'])}, $\\alpha={row_cfg['coefficient']:.0g}$): "
            f"\\textit{{{_tex_escape(text)}}}"
        )
    body = (
        "\\begin{tabular}{|p{0.92\\linewidth}|}\n\\hline\n"
        + " \\\\\n\\hline\n".join(samples)
        + "\n\\\\\n\\hline\n\\end{tabular}"
    )
    out_path.write_text(body, encoding="utf-8")
    return body


def export_all(results_dir: Path) -> dict[str, Path]:
    results_dir = Path(results_dir)
    latex_dir = results_dir / "latex"
    latex_dir.mkdir(parents=True, exist_ok=True)
    written = {}
    if (results_dir / "best_layers.csv").is_file():
        p = latex_dir / "best_layers.tex"
        export_best_layers_table(results_dir / "best_layers.csv", p)
        written["best_layers"] = p
    if (results_dir / "summary.csv").is_file():
        p = latex_dir / "peak_gain.tex"
        export_gain_heatmap_summary(results_dir / "summary.csv", p)
        written["peak_gain"] = p
    if (results_dir / "scores.csv").is_file():
        p = latex_dir / "output_samples.tex"
        export_sample_outputs(
            results_dir / "scores.csv",
            p,
            results_dir / "best_layers.csv" if (results_dir / "best_layers.csv").is_file() else None,
        )
        written["output_samples"] = p
    manifest = {"latex_dir": str(latex_dir), "files": {k: str(v) for k, v in written.items()}}
    (latex_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return written


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Export steering CSVs to LaTeX fragments.")
    ap.add_argument("--results-dir", type=Path, required=True)
    args = ap.parse_args()
    paths = export_all(args.results_dir)
    for k, p in paths.items():
        print(f"{k}: {p}")
