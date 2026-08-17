#!/usr/bin/env python3
"""Re-judge holdout JSONL with local official BrowseComp-Plus judge (Qwen3-32B).

Reads our multi-agent holdout rows (final_answer / gold_answer / query_id),
formats each prediction as an Exact Answer response, and runs the official
GRADER_TEMPLATE via vLLM — same path as third_party/.../evaluate_run.py.

Example:
  # smoke
  CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/rejudge_holdout_qwen32b.py \\
    --input outputs/eval_golddoc_holdout.jsonl --limit 8 --tensor-parallel-size 4

  # full
  CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/rejudge_holdout_qwen32b.py \\
    --input outputs/eval_golddoc_holdout.jsonl \\
    --out outputs/eval_golddoc_holdout_qwen32b_judge.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BC = ROOT / "third_party" / "BrowseComp-Plus"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BC / "scripts_evaluation"))

from envs.browsecomp_plus.dataset import load_decrypted_jsonl  # noqa: E402

# Reuse official parsers when available
try:
    from evaluate_run import (  # type: ignore
        GRADER_TEMPLATE,
        create_judge_prompt,
        parse_judge_response,
    )
except Exception:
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

    def create_judge_prompt(question: str, response: str, correct_answer: str) -> str:
        return GRADER_TEMPLATE.format(
            question=question, response=response, correct_answer=correct_answer
        )

    def parse_judge_response(judge_response: str) -> dict:
        result = {
            "extracted_final_answer": None,
            "reasoning": None,
            "correct": None,
            "confidence": None,
            "parse_error": False,
        }
        if not judge_response:
            result["parse_error"] = True
            return result
        m = re.search(r"correct:\s*(yes|no)", judge_response, re.IGNORECASE)
        if m:
            result["correct"] = m.group(1).lower()
        else:
            result["parse_error"] = True
        return result


def _format_agent_response(final_answer: str | None) -> str:
    """BrowseComp-style response body for the judge."""
    ans = (final_answer or "").strip()
    if not ans:
        return ""
    return f"Exact Answer: {ans}"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Holdout JSONL from eval_holdout_multi_agent.py",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Per-row judge JSONL (default: <input>_qwen32b_judge.jsonl)",
    )
    ap.add_argument(
        "--summary",
        type=Path,
        default=None,
    )
    ap.add_argument(
        "--decrypted",
        type=Path,
        default=ROOT / "data" / "browsecomp_plus_decrypted.jsonl",
    )
    ap.add_argument("--model", type=str, default="Qwen/Qwen3-32B")
    ap.add_argument("--tensor-parallel-size", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-output-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=-1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.90,
    )
    args = ap.parse_args()

    out = args.out or args.input.with_name(args.input.stem + "_qwen32b_judge.jsonl")
    summary_path = args.summary or out.with_name(out.stem + "_summary.json")

    tasks = {
        str(t.get("query_id")): t for t in load_decrypted_jsonl(args.decrypted)
    }
    rows = _load_jsonl(args.input)
    rows = [r for r in rows if not r.get("error")]
    if args.limit:
        rows = rows[: args.limit]

    done: dict[str, dict[str, Any]] = {}
    if args.resume and out.exists():
        for r in _load_jsonl(out):
            done[str(r.get("query_id"))] = r
        print(f"[rejudge] resume keep={len(done)}")

    pending = [r for r in rows if str(r.get("query_id")) not in done]
    print(
        f"[rejudge] input={args.input} n={len(rows)} pending={len(pending)} "
        f"model={args.model} tp={args.tensor_parallel_size}"
    )

    # Build prompts
    items: list[dict[str, Any]] = []
    for r in pending:
        qid = str(r.get("query_id"))
        task = tasks.get(qid) or {}
        question = str(
            task.get("question") or task.get("query") or r.get("question") or ""
        )
        gold = str(
            r.get("gold_answer") or task.get("answer") or task.get("gold_answer") or ""
        )
        final = r.get("final_answer")
        response = _format_agent_response(str(final) if final is not None else "")
        items.append(
            {
                "query_id": qid,
                "question": question,
                "gold_answer": gold,
                "final_answer": final,
                "em_correct": bool(r.get("correct")),
                "response": response,
                "judge_prompt": create_judge_prompt(question, response, gold),
                "empty_response": not bool(response),
            }
        )

    out.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.resume and out.exists() else "w"

    # Empty / incomplete → judge no without LLM
    to_llm = [it for it in items if not it["empty_response"]]
    skipped = [it for it in items if it["empty_response"]]

    with out.open(mode, encoding="utf-8") as fout:
        for it in skipped:
            rec = {
                **{k: it[k] for k in (
                    "query_id", "question", "gold_answer", "final_answer",
                    "em_correct", "response",
                )},
                "llm_correct": False,
                "judge_result": {"parse_error": True, "error": "empty_response"},
                "judge_response": None,
                "judge_model": args.model,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done[it["query_id"]] = rec

        if to_llm:
            from vllm import LLM, SamplingParams

            print(f"[rejudge] loading vLLM {args.model} ...")
            # disable_custom_all_reduce: avoid flashinfer AllReduce import crash
            # (array.array[int] TypeError on some flashinfer builds).
            # max_model_len: judge prompts are short; default 40k wastes KV.
            llm = LLM(
                model=args.model,
                tensor_parallel_size=args.tensor_parallel_size,
                gpu_memory_utilization=args.gpu_memory_utilization,
                trust_remote_code=True,
                disable_custom_all_reduce=True,
                max_model_len=8192,
                enforce_eager=True,
            )
            sp_kwargs: dict[str, Any] = {
                "temperature": args.temperature,
                "top_p": args.top_p,
                "max_tokens": args.max_output_tokens,
            }
            if args.top_k is not None and args.top_k > 0:
                sp_kwargs["top_k"] = args.top_k
            sampling_params = SamplingParams(**sp_kwargs)

            for i in range(0, len(to_llm), args.batch_size):
                batch = to_llm[i : i + args.batch_size]
                messages_list = [
                    [{"role": "user", "content": it["judge_prompt"]}] for it in batch
                ]
                try:
                    outputs = llm.chat(
                        messages_list,
                        sampling_params,
                        chat_template_kwargs={"enable_thinking": False},
                    )
                except TypeError:
                    # older vLLM without chat_template_kwargs
                    outputs = llm.chat(messages_list, sampling_params)
                except Exception as e:
                    print(f"[rejudge] batch {i} failed: {e}")
                    for it in batch:
                        rec = {
                            **{k: it[k] for k in (
                                "query_id", "question", "gold_answer",
                                "final_answer", "em_correct", "response",
                            )},
                            "llm_correct": False,
                            "judge_result": {"parse_error": True, "error": str(e)[:300]},
                            "judge_response": None,
                            "judge_model": args.model,
                        }
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        done[it["query_id"]] = rec
                    continue

                for it, out_obj in zip(batch, outputs or []):
                    judge_text = ""
                    try:
                        judge_text = out_obj.outputs[0].text if out_obj.outputs else ""
                    except Exception:
                        judge_text = str(out_obj)
                    jr = parse_judge_response(judge_text)
                    # Official parser returns bool; fallback may return "yes"/"no".
                    c = jr.get("correct")
                    if isinstance(c, bool):
                        ok = c
                    else:
                        ok = str(c or "").strip().lower() in {"yes", "true", "1"}
                    rec = {
                        **{k: it[k] for k in (
                            "query_id", "question", "gold_answer", "final_answer",
                            "em_correct", "response",
                        )},
                        "llm_correct": bool(ok),
                        "judge_result": jr,
                        "judge_response": judge_text,
                        "judge_model": args.model,
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    done[it["query_id"]] = rec
                print(
                    f"[rejudge] judged {min(i + args.batch_size, len(to_llm))}/{len(to_llm)}",
                    flush=True,
                )

    # Summary over all rows for this input (resume-aware)
    all_rows = _load_jsonl(out) if out.exists() else list(done.values())
    # keep latest per qid
    by_id: dict[str, dict[str, Any]] = {}
    for r in all_rows:
        by_id[str(r.get("query_id"))] = r
    scored = list(by_id.values())
    n = len(scored)
    n_em = sum(1 for r in scored if r.get("em_correct"))
    n_llm = sum(1 for r in scored if r.get("llm_correct"))
    both = sum(1 for r in scored if r.get("em_correct") and r.get("llm_correct"))
    em_only = sum(1 for r in scored if r.get("em_correct") and not r.get("llm_correct"))
    llm_only = sum(1 for r in scored if r.get("llm_correct") and not r.get("em_correct"))
    summary = {
        "input": str(args.input),
        "out": str(out),
        "judge_model": args.model,
        "n": n,
        "em_accuracy": n_em / n if n else 0.0,
        "llm_accuracy": n_llm / n if n else 0.0,
        "n_em_correct": n_em,
        "n_llm_correct": n_llm,
        "n_both": both,
        "n_em_only": em_only,
        "n_llm_only": llm_only,
        "agreement": (both + sum(
            1 for r in scored
            if (not r.get("em_correct")) and (not r.get("llm_correct"))
        )) / n if n else 0.0,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("REJUDGE_QWEN32B_OK")


if __name__ == "__main__":
    main()
