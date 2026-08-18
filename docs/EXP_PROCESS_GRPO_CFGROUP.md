# Experiment: Counterfactual Process-GRPO (Query → Report)

> Branch: `exp/process-grpo-cfgroup`  
> Status: **signal audit first** (no training until group ranking is validated)  
> Scope lock: **no Spawn policy work**; **no Query/Report LoRA split**. Keep `bc_main` + `bc_sub_golddoc`. Sub still owns Query and Report; credit is separated by **span loss masks**.

## 0. Why this is not step-progress GRPO

| | Prior step-progress / gdoc GRPO | This method |
|--|----------------------------------|-------------|
| Group | Same *task*, different full trajectories | Same *search state*, different Queries (counterfactual) |
| Reward | Episode / step `gdoc`/`ans`/`progress` on one path | Δ **answer-visible@512** + **downstream Main value** |
| Credit | Advantage localized onto search spans (often still leaks) | Hard mask: update **only Query tokens** (later: only Report tokens) |
| Failure mode | Proxy ↑, EM flat | Audit must show within-group ranking correlates with Main EM / gold logprob |

**Protocol (always):** BM25 top-5, `snippet_max_tokens=512`, no `get_document`.  
**`gold_doc_hit`:** diagnostic only — **never** the primary reward.

## 1. Algorithm definition (Query stage)

### 1.1 State

Freeze a real Sub decision point \(s = (q_{\text{question}}, g_{\text{goal}}, \text{SearchState}, \mathcal{E}_{\text{prior}})\), where \(\mathcal{E}_{\text{prior}}\) is already-visible retrieval text / docids from earlier tool calls in the episode (may be empty on first search).

### 1.2 Counterfactual group

From Sub policy \(\pi_\theta\) (shared Sub LoRA), sample \(K=4\) first-step search queries:

\[
a_i \sim \pi_\theta(\cdot \mid s), \quad i=1..K
\]

Each \(a_i\) executes BM25 top-5 @ snip512 → snippets \(D_i\).

### 1.3 Process signals (per arm)

- **`answer_visible@512`** \(v_i = \mathbf{1}[\text{gold string in } D_i]\) (reuse `gold_in_retrieval_text`).
- **`new_answer_visible`** \(\Delta v_i = \mathbf{1}[v_i \land \neg v_{\text{prior}}]\).
- **`dup_evidence`** docid Jaccard of \(D_i\) vs \(\mathcal{E}_{\text{prior}}\) and vs other arms in the group (redundancy penalty later).
- **`gdoc`** \(\mathbf{1}[\text{gold docid} \in D_i]\) — **aux only**.

### 1.4 Downstream value (why EM might transfer)

With \(D_i\) fixed, generate one Report \(r_i\) from the same Sub LoRA (no Query update yet), then:

- **`main_gold_logprob`**: teacher-force Main ANSWER with gold span under observation that includes \(r_i\); mean token logprob.
- **`em`**: free Main ANSWER Exact Match.

Query-stage scalar for GRPO (proposed, post-audit):

\[
R_i = \alpha \cdot \Delta v_i + \beta \cdot \widetilde{\ell}_i^{\text{Main}} + \gamma \cdot \text{EM}_i - \lambda_{\text{dup}} \cdot \text{dup}_i
\]

with \(\alpha,\beta,\gamma\) chosen after audit; \(\widetilde{\ell}\) = standardized within-group Main gold logprob. **Do not** put raw `gdoc` in \(R_i\).

### 1.5 GRPO update (Query span only)

Form group advantages \(A_i = (R_i - \bar R)/\sigma_R\) (or leave \(\sigma=1\) if \(\sigma\approx 0\)).  
For each arm, build Sub response containing only the search `<tool_call>` segment; set

\[
\text{response\_mask}_t = 1 \iff t \in \text{query\_span}(a_i)
\]

(report / tool-obs tokens = 0). Run veRL GRPO on Sub adapter with KL to frozen BC Sub. Main LoRA frozen.

### 1.6 Report stage (same Sub LoRA, later)

Freeze snippets \(D^\*\). Sample \(K\) reports; \(R\) from Main gold logprob / EM; mask **report span only**. Same LoRA, different mask.

## 2. Step 1 — Signal audit (this milestone)

**Script:** `scripts/audit_query_cfgroup_signal.py`  
**Config:** `configs/audit_query_cfgroup_signal.yaml`  
**Runner:** `scripts/run_audit_query_cfgroup_signal.sh`

### Protocol

1. Extract **64** real Sub search states from `trajectories/eval_golddoc_full830` (prefer holdout failures; fill from train).
2. Per state, sample **K=4** queries (`sub_temperature≈0.8`), BM25 top-5 snip512.
3. Log per arm: query text, `answer_visible@512`, `new_answer_visible`, `gdoc` (aux), docids, within-group dup Jaccard, optional report + Main gold logprob + EM.
4. Summarize: within-group variance of \(v\), frac groups with \(\ge 1\) visible, Spearman/Pearson of \(\Delta v\) / Main logprob vs EM, mean pairwise query uniqueness.

### Go / no-go for one Process-GRPO update

| Gate | Pass if |
|------|---------|
| Diversity | ≥30% groups have ≥2 distinct queries; mean pairwise query Jaccard < 0.85 |
| Ranking | ≥15% groups have within-group variance of `answer_visible@512` > 0 |
| Downstream | Within groups that vary on visibility, Main gold logprob or EM tends higher on visible arms (sign check / Spearman > 0) |
| Else | Redesign state filter / temperature / reward — **do not** train |

## 3. Step 2 — One query-span Process-GRPO update (after pass)

Smoke: small batch of audited groups → attach `old_logprobs` → GRPO with query-only mask → check `|A|>0`, `kl_post>0`, `frac_old≈1`, nonzero Sub LoRA Δ, report tokens not updated (mask audit).

## 4. Non-goals (explicit)

- Spawn-DPO / Spawn scheduling RL  
- Separate Query LoRA vs Report LoRA  
- Raising `snippet_max_tokens` as the main lever (snip512 stays)  
- Primary reward = `gold_doc_hit`

## 5. Log

| Date | Item | Result |
|------|------|--------|
| 2026-08-18 | Branch `exp/process-grpo-cfgroup` + design + audit script | done |
| 2026-08-18 | Smoke audit (2 states × K=6, downstream) | diversity OK; **0% answer_visible** on tiny sample → `AUDIT_NO_GO` (sample too small) |
| | Signal audit 64×4 + downstream | **running** |
| | First query-span GRPO update | blocked on audit |
