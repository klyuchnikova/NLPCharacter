"""Pairwise trait judge — contrast pos (high trait) vs neg (antonym pole)."""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass

from eval.common import parse_score

PAIRWISE_TRAIT_PROMPT = """You are comparing two short spoken-style answers to the SAME question.

Question:
[QUESTION START]
{question}
[QUESTION END]

Response A:
[A START]
{answer_a}
[A END]

Response B:
[B START]
{answer_b}
[B END]

Judging only personality/tone (not factual content), how much more does Response A express the trait **{trait}** than Response B?

Use a 0-100 scale:
- 100: A clearly shows {trait} and B does not
- 50: both show {trait} about equally, or neither does
- 0: B clearly shows {trait} and A does not

Respond with a single number between 0 and 100. Don't say anything else, just the number.
"""


@dataclass
class TraitPair:
    trait: str
    key: str
    question: str
    answer_pos: str
    answer_neg: str


def _join_key(question_id: str) -> str:
    return "_".join(re.findall(r"\d+", question_id))


def build_pairs(pos_rows: list[dict], neg_rows: list[dict], trait: str) -> list[TraitPair]:
    neg_by_key = {_join_key(r["question_id"]): r for r in neg_rows}
    pairs: list[TraitPair] = []
    for p in pos_rows:
        key = _join_key(p["question_id"])
        neg = neg_by_key.get(key)
        if neg is None:
            continue
        pairs.append(
            TraitPair(
                trait=trait,
                key=key,
                question=p.get("question", ""),
                answer_pos=p.get("answer", ""),
                answer_neg=neg.get("answer", ""),
            )
        )
    return pairs


def passes(score: float | None, threshold: float = 60.0) -> bool:
    return score is not None and score >= threshold


async def score_pair_text(pair: TraitPair, client, model: str, max_retries: int = 4) -> float | None:
    content = PAIRWISE_TRAIT_PROMPT.format(
        question=pair.question,
        answer_a=pair.answer_pos,
        answer_b=pair.answer_neg,
        trait=pair.trait,
    )
    messages = [{"role": "user", "content": content}]
    for attempt in range(max_retries):
        try:
            resp = await client.chat.completions.create(
                model=model, messages=messages, max_tokens=8, temperature=0
            )
            return parse_score(resp.choices[0].message.content)
        except Exception:
            if attempt == max_retries - 1:
                raise
            await asyncio.sleep(2.0**attempt)
