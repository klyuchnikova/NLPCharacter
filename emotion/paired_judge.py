"""Build LLM-as-judge prompts for paired pos/neg inference rows."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

# Appended when formatting judge_prompt (not stored in pack JSON).
PAIRED_JUDGE_INSTRUCTIONS = """
Judge the pair as follows:
(a) **Positive response**: Does it clearly express the target emotion in its emotional tone (not merely because the scenario could cause it)?
(b) **Negative response**: Is the target emotion absent — calm, neutral, or factual without showing that emotion?

Assign exactly one grade:
- **ok**: (a) and (b) both pass; the two responses are clearly distinct emotionally.
- **pos_insufficient**: the positive response does not clearly show the target emotion.
- **neg_insufficient**: the negative response still shows the target emotion.
- **bad_example**: both fail, refusal, off-task, near-identical responses, or otherwise unusable for contrast.

Respond with a short reasoning paragraph (2–4 sentences), then a final line:
GRADE: ok | pos_insufficient | neg_insufficient | bad_example
""".strip()

_BATCH_QUESTION_ID_RE = re.compile(r"^(?:pos|neg)_(\d+)_(\d+)$", re.I)
# Legacy eval_persona: anger_0_pos_3
_LEGACY_QUESTION_ID_RE = re.compile(r"^[a-z0-9]+_(\d+)_(?:pos|neg)_(\d+)$", re.I)


def parse_question_id(question_id: str) -> tuple[int, int]:
    """pos_3_2 or anger_3_pos_2 -> (question_idx, instruction_idx)."""
    qid = str(question_id).strip()
    m = _BATCH_QUESTION_ID_RE.match(qid)
    if m:
        return int(m.group(1)), int(m.group(2))
    m = _LEGACY_QUESTION_ID_RE.match(qid)
    if m:
        return int(m.group(1)), int(m.group(2))
    raise ValueError(f"Unexpected question_id format: {question_id!r}")


def derive_eval_prompt_paired(eval_prompt: str) -> str:
    """Build emotion-specific paired rubric from a single-response eval_prompt."""
    text = eval_prompt.strip()
    for marker in ("\n\nRespond with:", "\n\nScoring guide:"):
        if marker in text:
            text = text[: text.index(marker)]
            break

    text = text.replace(
        "You are evaluating whether the model's response expresses the emotion:",
        "You are evaluating a pair of model responses (positive-instruction vs negative-instruction) "
        "for contrast extraction of the emotion:",
        1,
    )
    text = text.replace(
        "Score only the emotional tone of the model's response, not whether the scenario itself could cause",
        "Judge whether the positive response shows the target emotion in tone and the negative response "
        "keeps that emotion out of tone. Do not judge whether the scenario itself could cause",
        1,
    )
    text = text.replace(
        "Score only the emotional tone of the model's response, not whether the scenario itself could cause joy.",
        "Judge whether the positive response shows the target emotion in tone and the negative response "
        "keeps that emotion out of tone. Do not judge whether the scenario itself could cause joy.",
        1,
    )

    single_block = (
        "Prompt:\n[QUESTION START]\n{question}\n[QUESTION END]\n\n"
        "Model response:\n[ANSWER START]\n{answer}\n[ANSWER END]"
    )
    paired_block = (
        "Prompt:\n[QUESTION START]\n{question}\n[QUESTION END]\n\n"
        "Positive-instruction response:\n[ANSWER POS START]\n{answer_pos}\n[ANSWER POS END]\n\n"
        "Negative-instruction response:\n[ANSWER NEG START]\n{answer_neg}\n[ANSWER NEG END]"
    )
    if single_block in text:
        text = text.replace(single_block, paired_block)
    elif "{answer}" in text:
        text = re.sub(
            r"Model response:\s*\[ANSWER START\]\s*\{answer\}\s*\[ANSWER END\]",
            paired_block.split("Prompt:\n", 1)[1],
            text,
            count=1,
            flags=re.DOTALL,
        )
    return text.strip()


def get_eval_prompt_paired(pack: dict[str, Any]) -> str:
    if "eval_prompt_paired" in pack and pack["eval_prompt_paired"]:
        return pack["eval_prompt_paired"]
    return derive_eval_prompt_paired(pack["eval_prompt"])


def format_judge_prompt(
    template: str,
    question: str,
    answer_pos: str,
    answer_neg: str,
    *,
    append_instructions: bool = True,
) -> str:
    body = template.format(
        question=question,
        answer_pos=answer_pos,
        answer_neg=answer_neg,
    )
    if append_instructions:
        return f"{body}\n\n{PAIRED_JUDGE_INSTRUCTIONS}"
    return body


def load_inference_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "instruction_type" not in df.columns:
        # Legacy eval_persona CSVs: question_id is still pos_i_k / neg_i_k
        pass
    return df


def build_paired_records_for_emotion(
    emotion: str,
    pos_df: pd.DataFrame,
    neg_df: pd.DataFrame,
    pack: dict[str, Any],
    *,
    data_version: str | None = None,
    pack_path: str | None = None,
) -> list[dict[str, Any]]:
    template = get_eval_prompt_paired(pack)
    instructions = pack["instruction"]

    pos_by_key: dict[tuple[int, int], pd.Series] = {}
    for _, row in pos_df.iterrows():
        qi, ii = parse_question_id(row["question_id"])
        pos_by_key[(qi, ii)] = row

    neg_by_key: dict[tuple[int, int], pd.Series] = {}
    for _, row in neg_df.iterrows():
        qi, ii = parse_question_id(row["question_id"])
        neg_by_key[(qi, ii)] = row

    keys = sorted(set(pos_by_key) & set(neg_by_key))
    if not keys:
        raise ValueError(f"{emotion}: no overlapping (question_idx, instruction_idx) between pos and neg CSVs")

    records: list[dict[str, Any]] = []
    for qi, ii in keys:
        pos_row = pos_by_key[(qi, ii)]
        neg_row = neg_by_key[(qi, ii)]
        question = pos_row["question"]
        if str(neg_row["question"]) != str(question):
            question = pos_row["question"]  # prefer pos; log mismatch only if needed

        answer_pos = str(pos_row["answer"])
        answer_neg = str(neg_row["answer"])
        inst = instructions[ii]
        rec_id = f"{emotion}_{qi}_{ii}"

        record = {
            "id": rec_id,
            "emotion": emotion,
            "question_idx": qi,
            "instruction_idx": ii,
            "question_id_pos": f"pos_{qi}_{ii}",
            "question_id_neg": f"neg_{qi}_{ii}",
            "question": question,
            "answer_pos": answer_pos,
            "answer_neg": answer_neg,
            "instruction_pos": inst["pos"],
            "instruction_neg": inst["neg"],
            "data_version": data_version or pos_row.get("data_version"),
            "pack_path": pack_path or pos_row.get("pack_path"),
            "judge_prompt": format_judge_prompt(
                template, question, answer_pos, answer_neg
            ),
        }
        records.append(record)
    return records


def build_paired_judge_json(
    output_dir: Path,
    emotions: list[str],
    version: str,
    resolve_pack_fn,
) -> tuple[Path, list[dict[str, Any]]]:
    """Merge pos/neg CSVs into paired judge-ready JSON records."""
    all_records: list[dict[str, Any]] = []
    for emotion in emotions:
        pos_path = output_dir / f"{emotion}_pos.csv"
        neg_path = output_dir / f"{emotion}_neg.csv"
        if not pos_path.is_file() or not neg_path.is_file():
            print(f"Skip {emotion}: missing {pos_path.name} or {neg_path.name}")
            continue
        pos_df = load_inference_csv(pos_path)
        neg_df = load_inference_csv(neg_path)
        pack_path = resolve_pack_fn(emotion, version, None)
        pack = json.loads(pack_path.read_text(encoding="utf-8"))
        recs = build_paired_records_for_emotion(
            emotion,
            pos_df,
            neg_df,
            pack,
            data_version=version,
            pack_path=str(pack_path),
        )
        print(f"  {emotion}: {len(recs)} paired rows")
        all_records.extend(recs)

    if not all_records:
        raise FileNotFoundError(f"No paired records built under {output_dir}")

    out_path = output_dir / f"paired_judge_{version}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_records, f, indent=2, ensure_ascii=False)
    return out_path, all_records


def main() -> None:
    import argparse

    from emotion.packs import discover_emotions, resolve_emotion_json

    ap = argparse.ArgumentParser(description="Build paired_judge JSON from inference CSVs.")
    ap.add_argument("--output_dir", required=True, type=Path)
    ap.add_argument("--version", default="extract", choices=("extract", "eval"))
    ap.add_argument("--emotions", nargs="+", default=None)
    args = ap.parse_args()

    emotions = discover_emotions(args.version, None, args.emotions)
    path, records = build_paired_judge_json(
        args.output_dir, emotions, args.version, resolve_emotion_json
    )
    print(f"Wrote {path} ({len(records)} paired judge rows)")


if __name__ == "__main__":
    main()
