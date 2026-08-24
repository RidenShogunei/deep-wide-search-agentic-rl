# Native Main–Sub Distillation (DeepSeek Harness + MiniMax)

## Why the old Sub SFT is misaligned

Old Sub SFT (`bc/convert_runs_to_sub_sft.py`) reshapes **single-agent** BrowseComp-Plus
official runs into Main-like goals + Sub tool turns + JSON reports. Problems:

- Queries are not generated under a real Main SPAWN / subgoal delegation.
- Post-hoc goals need not cause the observed queries.
- Main/Sub information boundaries may not match deployment.
- Sub imitates actions without explicit
  `information_gap → query → evidence assessment → continue/stop` supervision.
- Reports are not produced for a live Main that must read them and decide.
- Gold / evidence / answer audit fields were easy to conflate (`gdoc_hit`).

## New data contract

True native loop:

```text
question → Main SPAWN(subgoal) → isolated Sub session → multi-hop BM25
        → structured report → Main reads report → ANSWER / SPAWN again
```

### Main visible

- Question, prior Main history, received Sub reports, budget.
- Never: gold docs, evidence labels, gold answer.

### Sub visible

- Subgoal, shared question (matches online `multi_agent/sub_agent.py`), own search
  history, remaining tool budget.
- Never: answer, gold title/doc, evidence labels, oracle subgoal, Main-only state.

### Structured process (required)

Each Sub search decision stores:

`known_facts`, `information_gap`, `search_intent`, `query`,
`result_assessment`, `next_action`.

Raw model reasoning (e.g. MiniMax `<think>`) is kept in raw trajectory text when
present, but training must not rely on it alone.

## Harness + MiniMax integration

| Pin | Version |
|-----|---------|
| `deepseek-harness-sdk` | `0.1.1rc1` |
| `deepseek-harness-runtime-bin` | `0.1.1rc1` |
| npm `@deepseek-ai/dsh` | `0.1.1-rc.1` |

Recorded in `native_ma/versions.lock.json`.

- MiniMax is OpenAI-compatible (`MINIMAX_BASE_URL`, `MINIMAX_API_KEY`, `MINIMAX_MODEL`).
- Provider template: `native_ma/harness_config/settings.minimax.yaml.example`.
- Secrets only via `.env` (see `.env.example`); never commit keys.
- `AgentSession` creates **isolated** Main/Sub `session_id`s with durable message logs.
- DeepSeek Harness is the **default** backend. MiniMax is mounted through
  `llm-pi-ai` (`provider=minimax`) via `native_ma/harness_config/cordis.minimax.yml`.
  Do **not** point `DEEPSEEK_BASE_URL` at MiniMax — that breaks `llm-deepseek`.
  Direct MiniMax fallback is off by default; enable with `--allow-direct-fallback`.
  Verify with: `python scripts/native_ma/smoke_harness_minimax.py`
- Do **not** copy Harness source into this repo.

## BM25 bridge

- Reuses `BrowseCompPlusTools.from_bm25` (k=5, snip512).
- `native_ma/bm25_bridge.py` + `native_ma/bm25_cli.py`.
- Query identity: `query_sent == query_received` (smoke-tested).

## Trajectory layers

1. **Raw** (`*.raw.jsonl`): append-only events (inputs, decisions, tool calls/results,
   reports, Main follow-ups, metrics). Labels in sidecar `*.labels.json` only.
2. **Derived** (`derived_sft.jsonl`): Main / Sub-query / evidence-assessment / report
   SFT with `source_episode_id`, `source_event_id`, `schema_version`, `converter_version`.

## Leakage auditor

`native_ma/audit_leakage.py` checks pre-tool inputs for answer/title/docid injection
(excluding strings already present in the question), structural label keys, session
isolation, report provenance, Main consumption after report, and query rewrite.

Metrics are **split fields** (never a mixed `gdoc_hit`):

`gold_doc_hit@k`, `evidence_doc_hit@k`, `abd_hit@k`, `answer_visible@512`,
`next_hop_evidence_hit`, `report_evidence_retention`, `final_em`.

## How to run

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate Multi_ScienceWorld
cd ~/deep-wide-search-agentic-rl
export JAVA_HOME=$(dirname $(dirname $(readlink -f $(which java))))
# .env must contain MINIMAX_API_KEY (untracked)

pip install 'deepseek-harness-sdk==0.1.1rc1' -i https://pypi.org/simple/

python scripts/native_ma/smoke_minimax.py
python scripts/native_ma/smoke_bm25_bridge.py
python scripts/native_ma/smoke_harness_minimax.py
python scripts/native_ma/smoke_episode.py

# 3-episode smoke (Harness + MiniMax via llm-pi-ai; default)
python scripts/native_ma/run_pilot.py --n 3 --seed 42 \
  --out trajectories/native_ma/smoke

# MiniMax-direct only (no Harness runtime)
python scripts/native_ma/run_pilot.py --n 3 --seed 42 \
  --out trajectories/native_ma/smoke_direct --no-harness

# ≤20 pilot (train split only)
python scripts/native_ma/run_pilot.py --n 20 --seed 42 \
  --out trajectories/native_ma/pilot

python scripts/native_ma/report_pilot.py \
  --traj trajectories/native_ma/pilot \
  --out outputs/native_ma/pilot_report.json
```

## Pilot results

Artifacts (gitignored): `outputs/native_ma/pilot_report.json`,
`trajectories/native_ma/pilot/`, `trajectories/native_ma/smoke/`.

### Stage A (connection)

- MiniMax chat + system + tool calling: **OK** (`MiniMax-M3`, China base URL).
- BM25 identity (bridge + CLI): **OK**.
- Harness session init: **OK**; MiniMax via default deepseek route empty/error →
  automatic MiniMax-direct fallback with durable session logs.

### Stage B (3 smoke episodes, seed=42, ids 5/50/311)

- Isolated Main/Sub sessions: **yes**
- Live subgoals + multi-hop search + Main consumes reports: **yes**
- Audit pass rate after calibrated checks: **3/3**
- Rough means: see `outputs/native_ma/smoke_report.json`
  (EM ≈ 0.33 on n=3; not a quality target)

### Stage C (20-question pilot, seed=42, train-only)

Command:

```bash
python scripts/native_ma/run_pilot.py --n 20 --seed 42 \
  --out trajectories/native_ma/pilot --max-main-rounds 2 \
  --sub-max-searches 3 --no-harness
```

| Metric | Value |
|--------|-------|
| n | 20 |
| final_em (corrected) | **0.30** |
| gold_doc_hit@k | 0.40 |
| evidence_doc_hit@k | 0.40 |
| abd_hit@k | 0.30 |
| answer_visible@512 | 0.30 |
| next_hop_evidence_hit | 0.40 |
| report_evidence_retention | 0.25 |
| avg_n_search | 3.55 |
| avg_main_rounds | 1.95 |
| avg_sub_sessions | 1.70 |
| token prompt / completion | 966481 / 150466 |
| leakage audit pass | **20/20 (100%)** |
| process_clean_rate | **0.30** |
| derived SFT samples | 176 (main 39, query 116, report 20, assess 1) |

Notes on EM correction: the first pilot report showed EM≈0.65 because empty
`final_answer` strings were falsely marked correct by Exact-Match containment
(`"" in gold`). Reclassification forces empty answers to EM=0 → **0.30**.

Failure / quality flags after `scripts/native_ma/reclassify_summaries.py`:

- `main_no_answer` (empty or no Main ANSWER) — dominant process failure
- `wrong_answer` / `sub_no_report`
- quality flags: `no_search`, `main_fallback_answer`, `sub_all_reports_weak`

Follow-up hardening (post-pilot code): Main forced-SPAWN on first turn, stronger
Sub `result_assessment` prompts, end-of-episode `classify_episode_outcome`.

### Stage C′ (n=10 validation after hardening, seed=123)

```bash
python scripts/native_ma/run_pilot.py --n 10 --seed 123 \
  --out trajectories/native_ma/pilot_v2 --max-main-rounds 2 \
  --sub-max-searches 3 --no-harness
```

| Metric | pilot (n=20, corrected) | pilot_v2 (n=10) |
|--------|-------------------------|-----------------|
| final_em | 0.30 | **0.00** |
| process_clean_rate | 0.30 | **0.00** |
| leakage audit | 20/20 | **10/10** |
| post-tool `result_assessment` rate | ~low | **97.6%** (41/42) |
| `sub_evidence_assessment_sft` | 1 | **60** |
| answered_by_main_action | mixed | **10%** (1/10) |
| avg_n_search | 3.55 | 4.3 |
| evidence_doc_hit@k | 0.40 | 0.40 |

Interpretation:

- Assessment supervision is now usable (retry works; no placeholders).
- Main still rarely emits `ANSWER` within 2 rounds → almost all
  `main_no_answer` / empty-answer; EM collapses.
- Retrieval sometimes finds evidence (0.40) but reports stay weak and Main
  does not close the loop.

Follow-up just added: on the last Main round, if reports exist and Main still
SPAWN, force an ANSWER turn (then fall back to last report finding). Verified on
`smoke_force_answer` (2/2 `answered_by_main_action=true`). Still not enough for
full collection while Sub reports remain weak and EM≈0.

### Prompt alignment (v2) — BrowseComp-Plus Exact Answer style

`PROMPT_SCHEMA_VERSION=native_ma.prompt.v2` reframes Main/Sub after official
`QUERY_TEMPLATE_NO_GET_DOCUMENT` + online multi_agent claim/docid habits:

- Sub: short keyword queries, extract snippet claims + docids, Exact-Answer-like
  `answer_or_finding`, refuse empty REPORT bodies (retry + optional synthesize).
- Main: succinct span ANSWER; force final ANSWER when budget ends.

Smoke `smoke_prompt_v2b` (ids 5/311): EM **0.5**, nonempty reports, Main ANSWER
rate 1.0, evidence_doc_hit@k 1.0 on n=2.

### Stage C′′ (n=10, seed=123, prompt v2) vs pilot_v2

Same ids as pilot_v2; prompts + report-fill retry:

| Metric | pilot_v2 | **pilot_v3** |
|--------|----------|--------------|
| final_em | 0.00 | 0.00 |
| answered_by_main_action | 0.10 | **1.00** |
| report nonempty (claims/finding) | 0.21 | **0.60** |
| evidence_doc_hit@k | 0.40 | **0.50** |
| post-tool assessment rate | 0.98 | **1.00** |
| leakage audit | 10/10 | **10/10** |

Prompt alignment fixed the empty-report / no-ANSWER process failure mode on this
seed, but EM remains 0 — retrieval/answer span quality is still the bottleneck,
not schema compliance alone.

### Retrieval / multi-hop fix (v3)

`PROMPT_SCHEMA_VERSION=native_ma.prompt.v3` + runner fixes after pilot_v3 autopsy:

- **Bug**: with `max_main_rounds=2`, last-round SPAWN was converted to ANSWER
  *before* the Sub ran → second hop never executed (seen as unused second subgoals).
  Now last-round SPAWN still runs; force ANSWER only after that report.
- Strip unclosed MiniMax `<think>` from Main/Sub JSON; reject think-leak subgoals/answers.
- Soft `enforce_query_policy` + SearchState hypotheses across Sub hops.
- Defaults: `--max-main-rounds 3 --sub-max-searches 5`.
- Force ≥1 SEARCH before REPORT when budget remains.

```bash
python scripts/native_ma/run_pilot.py --n 10 --seed 123 \
  --out trajectories/native_ma/pilot_v4 --no-harness
```

### Stage C′′′ (n=10, seed=123, prompt v3 + hop fix) vs pilot_v3

| Metric | pilot_v3 | **pilot_v4** |
|--------|----------|--------------|
| final_em | 0.00 | **0.20** |
| answer_visible@512 | 0.00 | **0.20** |
| evidence_doc_hit@k | 0.50 | **0.60** |
| gold_doc_hit@k | 0.10 | **0.40** |
| avg_n_search | ~2.4 | **7.2** |
| avg_sub_sessions | 1.0 | **2.3** |
| report nonempty | 0.60 | **0.83** |
| `<think>`-leak answers | 4/10 | **0/10** |
| leakage audit | 10/10 | **10/10** |

Correct on this seed: `593` (February 9, 2021), `1035` (Mountain View).
Second-hop SPAWN now executes; remaining errors are mostly wrong span /
wrong entity after retrieval, not process collapse.

### Harness path (n=10, seed=123) vs MiniMax-direct pilot_v4

```bash
python scripts/native_ma/run_pilot.py --n 10 --seed 123 \
  --out trajectories/native_ma/pilot_harness_v4
```

| Metric | pilot_v4 (direct) | **pilot_harness_v4** |
|--------|-------------------|----------------------|
| final_em | **0.20** | 0.10 |
| answer_visible@512 | 0.20 | 0.10 |
| evidence_doc_hit@k | 0.60 | 0.50 |
| avg_n_search | 7.2 | 4.4 |
| avg_sub_sessions | 2.3 | 2.1 |
| model turns `harness` / `direct` | 0 / 240 | **150 / 0** |
| leakage audit | 10/10 | **10/10** |

Harness route is live end-to-end (`provider=minimax` via `llm-pi-ai`).
Same seed: only `593` correct under Harness (direct also got `1035`).
Quality gap is retrieval/span, not backend wiring; Harness is the default,
keep `--no-harness` for cheaper ablation.

## Known issues

1. Harness MiniMax route works via `llm-pi-ai` (`smoke_harness_minimax` OK).
   SDK runtime cannot import `@deepseek-ai/dsh-credentials-local`; env
   `MINIMAX_API_KEY` is enough for `apiKeyEnv` resolution.
2. MiniMax returns visible `<think>` reasoning in `content`; stored in raw text;
   parsers strip closed/unclosed think before JSON extract.
3. Tokenizer load for snip512 requires local HF cache / `HF_HUB_OFFLINE=1`.
4. API cost estimate field is reserved (`null`) until pricing is wired.
5. Some episodes still end with weak Main answers; first-turn SPAWN guard +
   final-round hop execution added after early pilots.
6. `sub_evidence_assessment_sft` yield was low on the first pilot; post-tool
   assessment retry now recovers real `result_assessment` fields.

## Full collection recommendation

**Not yet for full train-split collection.** Protocol + leakage isolation look solid
(20/20 audit), but process_clean_rate is only ~30% and corrected EM is 0.30.
Before scaling:

- Re-smoke ≥5 episodes with the new SPAWN guard + assessment prompts,
- Confirm `result_assessment` appears on most post-tool turns,
- Filter `no_search` / empty-answer episodes out of SFT exports,
- Optional: land a working Harness `llm-pi-ai` MiniMax route,

then scale. Do not train large SFT/RL in this phase.

## Future controlled arms (not run here)

| Arm | Data |
|-----|------|
| Old-SFT | Single-agent split demos |
| Native-MA | Native trajectories, behavior outputs only |
| Native-MA-Process | + gap / intent / assessment / stop supervision |

Keep base model, sample size, steps, and eval set matched; SFT first, then GRPO.
