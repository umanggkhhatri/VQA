# Real-Model Walkthrough Audit & Plan Compliance Report

**Date:** 2026-12-03  
**Context:** First end-to-end execution of real frozen backbones (`Salesforce/blip2-flan-t5-xl`, `Qwen/Qwen2.5-3B-Instruct`, `all-MiniLM-L6-v2`) on PARAM-Rudra (`ragpu005`, `cuda:0`) after removing all silent mock/synthetic/heuristic fallbacks, inspected via [`scripts/inspect_pipeline_sample.py`](../scripts/inspect_pipeline_sample.py) across `okvqa` (`idx=0`), `scienceqa` (`idx=0`), and `math` (`idx=0`).

---

## 1. Observed Issues in Real-Model Walkthrough Runs

### Issue 1 — `f_issue` Repeats Identical Sub-Issues Across Rounds (`D = 1.0000`, `chi = 0`)
- **Symptom (all 3 datasets):**
  - **OK-VQA:** Rounds 1, 2, and 3 all emitted `"Which of these sports specifically requires the most specialized equipment?"`.
  - **ScienceQA:** Rounds 1, 2, and 3 all emitted `"Which phrase, \"O goddess\" or \"that brought countless ills,\" better indicates apostrophe or chiasmus in this text?"`.
  - **MATH:** Rounds 1, 2, and 3 all emitted `"How many distinct values of x make the denominator zero in the equation \\(y=\\frac{2}{x^2+x-6}\\)?"`.
- **Consequence:** After Round 1, `NoveltyGate.evaluate()` computes `D = 1.0000` (`chi = 0`), rejecting every subsequent reasoning step (`Invoke(Sem)`, `Expand(node_0)`) from entering the GoT. As a result:
  - **0 GoT edges** are ever formed across all 3 runs (`edges=0`).
  - Every step after Round 1 incurs the `-0.2000` redundancy penalty and is appended to `FailureMemory`.
- **Root Cause:**
  - `f_issue()` in [`src/amgot_vqa/pipeline/grounding.py`](../src/amgot_vqa/pipeline/grounding.py) only builds its LLM prompt from `(question, candidates)` and ignores `issue_history`, `evidence`, and the selected action/agent.
  - `AMGoTEnv.step()` in [`src/amgot_vqa/env/amgot_env.py`](../src/amgot_vqa/env/amgot_env.py) calls `f_issue(self.current_sample.question, self.cand_texts, llm_client=self.llm)` without passing `state` / `self.issue_history` / `evidence`, so deterministic `temperature=0.0` decoding generates the exact same sentence every round.

---

### Issue 2 — JSON Parsing Fails on LaTeX Backslashes (`Claim: {`) on MATH
- **Symptom (`math` Rounds 1 & 2):**
  - Qwen2.5-3B solved the algebra problem accurately (`"The denominator \( x^2 + x - 6 \) factors into \( (x + 3)(x - 2) \)"`), outputting structured JSON.
  - However, `Evidence.claim` and `inferred_commonsense_facts` were parsed as literally `"{"`.
- **Root Cause:**
  - In [`src/amgot_vqa/agents/prompts.py`](../src/amgot_vqa/agents/prompts.py), `extract_json_or_fallback()` uses `json.loads(...)`. When Qwen2.5 outputs raw LaTeX inside JSON strings (`\(`, `\)`, `\frac`), `json.loads()` raises `JSONDecodeError` (invalid escape sequence `\(`).
  - The parser then falls back to line 1 of the raw string (`clean_text.split("\n")[0].strip()`), which on pretty-printed JSON is `"{"`.
  - Downstream `f_sup()` and `ReasoningStepDispatcher._execute_expand()` then receive `claim="{"` as the Round 1 evidence.

---

### Issue 3 — Stage A Uses BLIP-2 on Text-Only MATH (`image=None`)
- **Symptom (`math` Stage A & Stage M):**
  - Sample `math_test_0` has `Image: None (text-only sample)` and ground truth `\boxed{2}`.
  - Stage A generated candidates:
    - `c0: one vertical asymptotic asymptotic asymptotic asymp`
    - `c1: two vertical asymptotes`
    - `c2: one vertical asymptotic asymptotic asymptote`
    - `c3: no vertical asymptotes`
    - `c4: one vertical asymptotic asymptotic asymptotic`
  - Final prediction was `'two vertical asymptotes'` (normalized `'2 vertical asymptotes'`), which scored `Official Task Score: 0.0000` against `\boxed{2}` even though Qwen2.5 solved the problem in Rounds 1–3.
- **Root Cause:**
  - `initialize_deliberation()` in [`src/amgot_vqa/pipeline/initialize.py`](../src/amgot_vqa/pipeline/initialize.py) unconditionally routes open-ended samples to `vlm_client.generate(...)`, even when `sample.image is None`.
  - `VLMClient.generate()` in [`src/amgot_vqa/backbones/vlm.py`](../src/amgot_vqa/backbones/vlm.py) replaces `image=None` with a blank gray `224x224` image and feeds it to `Salesforce/blip2-flan-t5-xl`, producing degenerate/verbose T5 beams instead of compact mathematical answer hypotheses from the LLM.

---

### Issue 4 — Prompt/Scoring Mismatches in `f_sup`, `CrossModalVisualJudge`, `f_ground`, and `Sem` Agent
1. **`f_sup` scores matching evidence as `phi = 0.0000` on OK-VQA:**
   - In `okvqa` Round 1, `Invoke(Vis)` produced `claim='motorcycling'`, and `f_sup()` scored `candidate='motorcycling'` as `phi = 0.0000`.
   - Because [`src/amgot_vqa/got/propagation.py`](../src/amgot_vqa/got/propagation.py) centers evidence via `g_u = 2 * phi_tilde - 1`, `phi = 0.0000` produced `g_u = -0.9998`, actively suppressing `'motorcycling'` from `p=0.2151` down to `0.0130 -> 0.0000`.
   - Meanwhile, `f_select()` only selected `['motorcycling']` in Round 1 and dropped the other 4 candidates (`it can be used for racing`, `it can be used for motocross`, etc.), so the unchosen candidates floated upward in softmax without any nodes.
2. **`CrossModalVisualJudge._vlm_judge` returns flat `V_u=0.5000, C_u=0.0000` on OK-VQA:**
   - `_vlm_judge()` in [`src/amgot_vqa/verifier/cross_modal.py`](../src/amgot_vqa/verifier/cross_modal.py) constructs a 2-line prompt:
     `"Question: Does the image show or confirm that {claim}?\nAnswer directly with 'yes' or 'no':"`
   - `VLMClient.generate()` for `model_family == "blip2"` ([`src/amgot_vqa/backbones/vlm.py`](../src/amgot_vqa/backbones/vlm.py)) truncates multi-line prompts to `clean_prompt.split("\n")[0]`, stripping the `'yes'/'no'` instruction. If BLIP-2 does not emit `'yes'` or `'no'`, `_vlm_judge()` retains its initial defaults `v_u = 0.5, c_u = 0.0`.
3. **Empty `{}` output on ScienceQA `Invoke(Sem)` & wrong `fact_type` on text-only samples:**
   - In ScienceQA Round 2, `Qwen2.5-3B` returned literal `{}` for `Sem`, which `extract_json_or_fallback()` turned into `claim='Extracted agent clue.'` and `confidence=0.8000`.
   - In both ScienceQA (`image=None`) and MATH (`image=None`), `Vis`/`Sem` agents unconditionally force `fact_type = "observed_visual"` in [`src/amgot_vqa/agents/specialized.py`](../src/amgot_vqa/agents/specialized.py) even when no image exists.
4. **BLIP-2 prompt truncation on `Expand` / `Compare` / `Verify`:**
   - `ReasoningStepDispatcher._execute_expand()` sends a 4-line prompt to `vlm_client.generate()`, and `VLMClient.generate()` strips everything after line 1 (`Question: ... Answer:`), so `Expand` re-runs the exact same base question rather than refining `target_node` (producing `claim='motorcycling'` again in OK-VQA Round 3).

---

## 2. Implementation Compliance Audit Against `README.md` and `docs/`

### What Matches the Plan (`README.md` & `docs/`)
| Area | Spec Reference | Status in Code |
|---|---|---|
| Core 10 Dataclasses & Strict YAML Config | `README.md` §5, §10; `phase_1_foundation.md` | ✅ `src/amgot_vqa/core/types.py`, `config.py` |
| Dataset Independence & Multiple-Choice Preservation | `README.md` §6 Stage A, §11 Rule 10 & 12 | ✅ `initialize.py` preserves `choices` strictly without regeneration |
| Frozen Backbones (BLIP-2, Qwen2.5, MiniLM) | `README.md` §10, §11 Rule 6; `phase_2_backbones.md` | ✅ `requires_grad_(False)` + `.eval()` in `vlm.py`, `llm.py` |
| 6 Role-Conditioned Agents over Shared Backbones | `README.md` §6 Stage C; `phase_3_agents_mvkb.md` | ✅ Single `VLMClient` / `LLMClient` shared across 6 roles |
| MVKB Retains All Evidence (`chi=0` kept in MVKB) | `README.md` §6 Stage E & F | ✅ `amgot_env.py` appends `KnowledgeTuple` to `self.mvkb` before `chi == 1` GoT check |
| Novelty Gate Compares Against Issue History `R_t` Only | `README.md` §6 Stage F (`D = max cos`, `chi = I(D < tau_d and rel >= tau_r)`) | ✅ Implemented in `memory/novelty.py` *(note: `phase_4_got_propagation.md` §2.1 writes `1 - max cos`, whereas `README.md` §6 and `novelty.py` both use `max cos`)* |
| Typed Relations (`SUP/CON/REF/IND`) & Logit Propagation | `README.md` §6 Stage G & H; `phase_4_got_propagation.md` | ✅ `got/relation_estimator.py`, `got/propagation.py` (`g_u = 2*phi_tilde - 1`) |
| Stage J Cross-Modal Verifier & Selective `FailureMemory` | `README.md` §6 Stage J & K; `phase_5_verifier_failure_memory.md` | ✅ `verifier/cross_modal.py`, `faithfulness.py`, `memory/failure_memory.py` |
| Action Space (47 actions), `t=0` Masking, Terminal Log Fusion | `README.md` §6 Stage B & M; `phase_6_rl_env.md` | ✅ `controller/action_space.py`, `pipeline/terminal.py` |
| 483-D State Encoder, Hierarchical Policy, Stage O `RewardEngine`, PPO+GAE | `phase_7_ppo_controller.md` | ✅ Implemented in `state_encoder.py`, `policy.py`, `reward.py`, `train_controller.py` |

### Gaps / Divergences Between Plan (`.md`) and Current Code
| # | Spec in `README.md` / `docs/` | Actual Current Implementation | Status (`bugs-fixing`) | File |
|---|---|---|---|---|
| **G1** | **MATH text-only branch & no visual fabrication** (`README.md` §11 Rule 11, §13; `phase_2_backbones.md` §2.4; `phase_7_ppo_controller.md` §4 Invariant 4) | `initialize_deliberation()` now routes text-only open-ended samples (`image=None`, `llm_client` present) to LLM candidate generation; `ReasoningStepDispatcher` passes `context={"is_text_only": True}` so agents emit `inferred_commonsense` with `observed_visual_facts=[]`; `AMGoTEnv` uses `RewardEngine` (`m=0` masking). | ✅ Fixed | [`initialize.py`](../src/amgot_vqa/pipeline/initialize.py), [`amgot_env.py`](../src/amgot_vqa/env/amgot_env.py), [`specialized.py`](../src/amgot_vqa/agents/specialized.py), [`reasoning_step.py`](../src/amgot_vqa/pipeline/reasoning_step.py) |
| **G2** | **Stage E Grounding (`f_ground`, `f_issue`, `f_sup`)** (`README.md` §6 Stage E, §10 "Question-conditioned detector/grounding model") | `f_ground()` queries real `vlm_client` for spatial grounding; `f_issue()` conditions on `issue_history`, `action`, and `evidence` to avoid repeating sub-issues (`D=1.0`); `f_sup()` prompt and last-float regex parser fixed. | ✅ Fixed | [`grounding.py`](../src/amgot_vqa/pipeline/grounding.py), [`amgot_env.py`](../src/amgot_vqa/env/amgot_env.py) |
| **G3** | **Stage G Pair Comparison Cap** (`README.md` §6 Stage G "Limit pair comparisons", `phase_4_got_propagation.md` §2.2) | `AMGoTEnv.step()` now calls `self.estimator.select_comparison_pairs(node_a, existing_nodes)` instead of iterating all pairs. | ✅ Fixed | [`amgot_env.py`](../src/amgot_vqa/env/amgot_env.py) |
| **G4** | **Phase 7 `AMGoTEnv` ↔ `RewardEngine` & 483-D State Integration** (`phase_7_ppo_controller.md` §1–4) | `AMGoTEnv` now accepts `state_dim` (`128` default / `483` configurable), wires `RewardEngine` for dense & terminal PBRS/masked rewards, and `train_controller.py` passes `state_dim=args.state_dim` to `AMGoTEnv`. | ✅ Fixed | [`amgot_env.py`](../src/amgot_vqa/env/amgot_env.py), [`train_controller.py`](../src/amgot_vqa/controller/train_controller.py) |
| **G5** | **BLIP-2 Multi-Line Instruction Compatibility & LaTeX JSON Parser** (`phase_2_backbones.md` §2) | `VLMClient.generate()` for `blip2` collapses concise multi-line instructions instead of truncating lines 2..N; `CrossModalVisualJudge._vlm_judge` and `ReasoningStepDispatcher` use concise single-line VQA prompts; `extract_json_or_fallback()` sanitizes unescaped LaTeX backslashes and includes `"claim"` regex recovery. | ✅ Fixed | [`vlm.py`](../src/amgot_vqa/backbones/vlm.py), [`cross_modal.py`](../src/amgot_vqa/verifier/cross_modal.py), [`reasoning_step.py`](../src/amgot_vqa/pipeline/reasoning_step.py), [`prompts.py`](../src/amgot_vqa/agents/prompts.py) |
| **G6** | **Phase 8 Evaluation & Ablation Scripts** (`README.md` §12 Phase 8, §14, §18) | `scripts/run_eval.py`, `scripts/run_ablations.py`, and `scripts/generate_tables.py` are not yet implemented (Phase 8 is marked `⏳ Pending` in `docs/README.md`). | ⏳ Pending | [`docs/README.md`](README.md) |
