"""BrowseComp-Plus answer evaluator.

Train smoke default: extract ``Exact Answer:`` and compare to gold with
normalized string equivalence (BrowseComp-style short answers).

Optional LLM judge uses the official BrowseComp-Plus GRADER_TEMPLATE.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional


GRADER_TEMPLATE = """
Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

[correct_answer]: {correct_answer}

Your judgement must be in the format and criteria specified below:

extracted_final_answer: The final exact answer extracted from the [response].

[correct_answer]: Repeat the [correct_answer] given above.

reasoning: Explain why the extracted_final_answer is correct or incorrect based on [correct_answer], in the context of this [question]. You should judge whether the extracted_final_answer is semantically equivalent to [correct_answer], allowing the extracted_final_answer to be string variations of [correct_answer]. You should also allow the extracted_final_answer to be more precise or verbose than [correct_answer], as long as its additional details are correct. Do not comment on any background to the problem, do not attempt to solve the problem, do not argue for any answer different than [correct_answer], focus only on whether the answers are semantically equivalent.

correct: Answer 'yes' if extracted_final_answer matches the [correct_answer] given above, or is within a small margin of error for numerical problems. Answer 'no' otherwise, i.e. if there if there is any inconsistency, ambiguity, non-equivalency, or if the extracted answer is incorrect.

confidence: The extracted confidence score between 0|\%| and 100|\%| from [response]. Put 100 if there is no confidence score available.
""".strip()


def normalize_answer(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    text = text.strip(" .,\"'`")
    # drop common trailing punctuation / articles
    text = re.sub(r"^(the|a|an)\s+", "", text)
    return text


def extract_exact_answer(response: str) -> Optional[str]:
    if not response:
        return None
    patterns = [
        r"(?im)^\s*\*?\*?Exact Answer\*?\*?:\s*(.+?)\s*$",
        r"(?im)^\s*Exact Answer\s*:\s*(.+?)\s*$",
        r"(?im)Exact Answer:\s*(.+?)(?:\n|$)",
    ]
    for pat in patterns:
        m = re.search(pat, response)
        if m:
            return m.group(1).strip()
    # fallback: last non-empty line
    lines = [ln.strip() for ln in response.splitlines() if ln.strip()]
    return lines[-1] if lines else None


@dataclass
class EvalResult:
    reward: float
    is_correct: bool
    extracted_answer: Optional[str]
    gold_answer: str
    mode: str
    metadata: dict[str, Any]


class BrowseCompPlusEvaluator:
    """Binary reward evaluator for BrowseComp-Plus answers."""

    def __init__(self, mode: str = "exact_match", llm_judge_fn=None):
        """
        Args:
            mode: ``exact_match`` (default train) or ``llm_judge``.
            llm_judge_fn: optional callable(prompt:str)->str for LLM judge mode.
        """
        if mode not in {"exact_match", "llm_judge"}:
            raise ValueError(f"Unknown evaluator mode: {mode}")
        self.mode = mode
        self.llm_judge_fn = llm_judge_fn

    def evaluate(self, question: str, response: str, gold_answer: str) -> EvalResult:
        extracted = extract_exact_answer(response)
        if self.mode == "exact_match":
            ok = False
            if extracted is not None:
                ok = normalize_answer(extracted) == normalize_answer(gold_answer)
                # allow containment for short golds
                if not ok:
                    ne, ng = normalize_answer(extracted), normalize_answer(gold_answer)
                    ok = ne == ng or (len(ng) >= 2 and (ng in ne or ne in ng))
            return EvalResult(
                reward=1.0 if ok else 0.0,
                is_correct=ok,
                extracted_answer=extracted,
                gold_answer=gold_answer,
                mode=self.mode,
                metadata={"question": question},
            )

        # LLM judge path (official template)
        if self.llm_judge_fn is None:
            raise RuntimeError("llm_judge mode requires llm_judge_fn")
        prompt = GRADER_TEMPLATE.format(
            question=question, response=response, correct_answer=gold_answer
        )
        judge_text = self.llm_judge_fn(prompt) or ""
        m = re.search(r"correct:\s*(yes|no)", judge_text, re.IGNORECASE)
        ok = bool(m and m.group(1).lower() == "yes")
        return EvalResult(
            reward=1.0 if ok else 0.0,
            is_correct=ok,
            extracted_answer=extracted,
            gold_answer=gold_answer,
            mode=self.mode,
            metadata={"question": question, "judge_response": judge_text},
        )
