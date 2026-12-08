# AMGoT-VQA

**RL-Guided Adaptive Multi-Agent Graph-of-Thought Reasoning for Faithful Visual Question Answering**

> BTech Project — Enhancing [SIRI: Toward Top-Down Reasoning (IEEE TMM 2026)](https://doi.org/10.1109/TMM.2026) with adaptive orchestration, structured graph reasoning, and cross-modal faithfulness verification.
> 
> 📚 **Technical Documentation**: Detailed specifications, design decisions, and architectural rules are maintained in [`docs/`](docs/README.md).
> - **[Phase 1: Foundation Technical Specification & Architecture Manual](docs/phase_1_foundation.md)**

---

## Table of Contents

- [Phase 1 Documentation (`docs/`)](docs/phase_1_foundation.md)


- [1. Problem Statement](#1-problem-statement)
- [2. Contributions](#2-contributions)
- [3. Base Paper & Legacy Codebase](#3-base-paper--legacy-codebase)
- [4. System Architecture](#4-system-architecture)
  - [4.1 RL Meta-Controller MDP Decision Loop](#41-rl-meta-controller-mdp-decision-loop)
  - [4.2 Graph-of-Thought (GoT) Structure & Propagation Graph](#42-graph-of-thought-got-structure--propagation-graph)
- [5. Core Runtime Objects](#5-core-runtime-objects)
- [6. Stage-by-Stage Design Specification](#6-stage-by-stage-design-specification)
- [7. Project Structure](#7-project-structure)
- [8. Methodology-to-Code Mapping](#8-methodology-to-code-mapping)
- [9. Equation-to-Implementation Checklist](#9-equation-to-implementation-checklist)
- [10. Implementation Decisions & Configuration](#10-implementation-decisions--configuration)
- [11. Execution Rules](#11-execution-rules)
- [12. Phased Implementation Plan](#12-phased-implementation-plan)
- [13. Dataset & Evaluation Interface](#13-dataset--evaluation-interface)
- [14. Required Ablations](#14-required-ablations)
- [15. Unit Tests Before Experiments](#15-unit-tests-before-experiments)
- [16. Metrics to Log](#16-metrics-to-log)
- [17. Per-Sample Trace Schema](#17-per-sample-trace-schema)
- [18. Final Deliverables](#18-final-deliverables)
- [19. Completion Criterion](#19-completion-criterion)
- [20. Setup & Usage](#20-setup--usage)

---

## 1. Problem Statement

Despite recent advances in Vision-Language Models (VLMs) and multi-agent Visual Question Answering (VQA), reliable reasoning over complex visual questions remains limited by three fundamental challenges:

1. **Static Orchestration** — Existing multi-agent approaches rely on fixed agent roles and predefined interaction sequences. Different image–question pairs require different reasoning capabilities and computational effort. Static orchestration invokes unnecessary agents, introduces redundant evidence, and propagates errors through inappropriate reasoning sequences.

2. **Shallow Linear Reasoning** — Conventional linear or shallow reasoning provides limited support for maintaining competing hypotheses, explicitly modeling their supportive or contradictory relationships, and progressively refining candidate beliefs through multi-round evidence accumulation.

3. **Lack of Visual Faithfulness** — Linguistically coherent reasoning does not guarantee visual faithfulness. Multiple reasoning agents may reinforce hypotheses that remain weakly supported or directly contradicted by the image.

**AMGoT-VQA** formulates multi-agent visual reasoning as a **sequential decision-making process** and integrates:
- RL-guided adaptive agent orchestration
- Dynamic multi-round Graph-of-Thought reasoning
- Cross-modal faithfulness verification

within a unified closed-loop reasoning framework.

---

## 2. Contributions

| # | Contribution | What It Solves |
|---|---|---|
| **C1** | **RL-Guided Adaptive Multi-Agent Orchestration** — A hierarchical RL meta-controller dynamically selects both the reasoning operation and its target according to the evolving multimodal state. A reliability-aware learning objective rewards informative and faithful reasoning while penalizing redundant exploration, verification failures, and unnecessary computational cost. | Static orchestration (Challenge 1) |
| **C2** | **Multi-Round Graph-of-Thought Visual Deliberation** — Organizes candidate-specific hypotheses and grounded visual evidence within a dynamic reasoning graph. Typed support, contradiction, and refinement relations enable relational evidence propagation across reasoning rounds. The evolving graph state is returned to the RL controller, establishing closed-loop interaction. | Shallow reasoning (Challenge 2) |
| **C3** | **Cross-Modal Faithfulness Verification & Explainable Decision** — Evaluates both answer-level visual consistency and the faithfulness of intermediate reasoning structures. Unsupported or contradictory reasoning is represented as structured failure feedback and incorporated into subsequent controller states, enabling verification-driven self-correction. | Visual faithfulness (Challenge 3) |

---

## 3. Base Paper & Legacy Codebase

### Base Paper
**"Toward Top-Down Reasoning: An Explainable Multi-Agent Approach for Visual Question Answering"** (Wang et al., IEEE TMM 2026) — introduces the SIRI framework with three fixed agents:
- **Responder** (VLM) — generates answer candidates and responds to sub-questions
- **Seeker** (LLM) — identifies relevant issues and builds a Multi-View Knowledge Base (MVKB)
- **Integrator** — combines knowledge to produce the final answer

### Legacy Notebook (`personal/AMGoT-VQA.ipynb`)

The existing notebook implements an extended version of the SIRI pipeline. **What is reusable:**

| Component | Notebook Location | Status |
|---|---|---|
| Environment setup & package installation | Cell 0 (CELL 1) | ✅ Reuse as-is |
| Imports, logger, device, globals, seed | Cell 1 (CELL 2) | ✅ Reuse, refactor into `core/` |
| API keys (Kaggle Secrets / OpenAI) | Cell 2 (CELL 3) | ✅ Reuse, move to config |
| Configuration dictionary (`CFG`) | Cell 3 (CELL 4) | ✅ Migrate to YAML config |
| VLM loader (BLIP-2 / LLaVA, 8-bit quant) | Cell 8 (CELL 5) | ✅ Refactor into `backbones/vlm.py` |
| VLM inference (`vlm_generate`, `responder_verify`) | Cell 9 (CELL 6) | ✅ Refactor into `backbones/vlm.py` |
| Local LLM (Phi-3 / Qwen2.5, `llm_complete`) | Cell 13 (CELL 7) | ✅ Refactor into `backbones/llm.py` |
| Sentence embeddings (`embed`, `cos`) | Cell 14 (CELL 8) | ✅ Refactor into `backbones/embedder.py` |
| Utility functions (confidence mapping, Bayesian update, MMR, memory bank) | Cell 15 (CELL 9) | ✅ Refactor into `utils/` and `memory/` |
| Prompt templates | Cell 16 (CELL 10) | ✅ Refactor into `agents/prompts.py` |
| Experiment manager | Cell 17 (CELL 19) | ✅ Refactor into `utils/experiment.py` |
| Runtime profiler (`@profile_runtime`) | Cell 18 (CELL 20) | ✅ Reuse |
| Architecture metrics (`arch_record`, `arch_counter`) | Cell 19 (CELL 21) | ✅ Reuse |
| Three agents (Responder, Seeker, Integrator) | Cell 20 (CELL 11) | ⚠️ Refactor heavily; agents become specialized capabilities |
| Pipeline (`run_pipeline`) | Cell 22 (CELL 12) | ⚠️ Replace with RL-driven loop |
| Dataset loaders (VQA-RAD, ScienceQA, A-OKVQA, Winoground) | Cell 23 (CELL 13) | ✅ Extend with OK-VQA, VQA-Introspect, MATH |
| Evaluation with checkpoint/resume | Cell 25 (CELL 14) | ✅ Refactor |
| Results summary | Cell 26 (CELL 15) | ✅ Refactor |
| Ablation study framework | Cell 27 (CELL 16) | ⚠️ Replace with required ablation set |

### Gaps Between Notebook and AMGoT-VQA Specification

| Gap | Description |
|---|---|
| **No RL meta-controller** | Notebook uses a fixed 3-stage pipeline (Responder → Seeker → Integrator). No action space, no policy network, no MDP formulation. |
| **No Graph-of-Thought** | No graph data structure, no typed relations (SUP/CON/REF), no signed edge weights, no relational belief propagation. |
| **No Novelty Admission Gate** | No comparison of issue embeddings against prior issue history (D, χ). MMR provides some diversity but is not the same mechanism. |
| **No Cross-Modal Faithfulness Verifier** | No visual support V_u, visual contradiction C_u, or node faithfulness F_u tracking. Existing verifier only checks responder agreement. |
| **No Persistent Failure Memory** | Memory bank exists but stores failed questions, not structured failure descriptors of undesirable reasoning. |
| **No Specialized Agent Capabilities** | No A_vis, A_spa, A_cnt, A_sem, A_com, A_log. Only generic Responder/Seeker/Integrator roles. |
| **No Fixed-Dim State Encoder** | No neural state representation for RL. Python dicts/lists passed around directly. |
| **No Dense Reward Function** | No reward decomposition, no IG/faithfulness/redundancy components. |

---

## 4. System Architecture

```
INPUT (Image I, Question Q)
  │
  ▼
┌─────────────────────────────────────────────────────────────────┐
│  STAGE A: Multimodal Initialization                             │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌────────────────┐  │
│  │ f_v(I)   │→ │ f_VL     │→ │ f_cand   │→ │ p0 = Softmax   │  │
│  │ f_q(Q)   │  │ (v0,q0)  │  │ Y, score │  │ (s/τ)          │  │
│  └──────────┘  └──────────┘  └──────────┘  └────────────────┘  │
│  Output: x0, C0, Y, p0, M0, G0=(∅,∅), Fmem=∅, s0             │
└──────────────────────────────────────────────────────┬──────────┘
                                                       │
                                                       ▼
         ┌──────────────────────────────────────────────────┐
         │            SEQUENTIAL REASONING LOOP              │
         │              t = 0, 1, ..., T_max                 │
         │                                                    │
         │  ┌──────────────────────────────────────────┐     │
         │  │ STAGE B: RL Controller π(o_t, z_t | s_t) │     │
         │  │ Operations: Invoke│Expand│Compare│       │     │
         │  │             Revise│Verify│Stop            │     │
         │  │ + Operation-conditioned target masking     │     │
         │  └──────────────────┬───────────────────────┘     │
         │                     │ a_t = (o_t, z_t)            │
         │                     ▼                              │
         │  ┌──────────────────────────────────────────┐     │
         │  │ STAGE C/D: Evidence Acquisition           │     │
         │  │ 6 Specialized Agents (vis,spa,cnt,        │     │
         │  │ sem,com,log) + Graph Operators             │     │
         │  └──────────────────┬───────────────────────┘     │
         │                     │ E_{t+1}                      │
         │                     ▼                              │
         │  ┌──────────────────────────────────────────┐     │
         │  │ STAGE E: Evidence Grounding & MVKB        │     │
         │  │ r_{t+1}, e_{t+1}, K_{t+1}, M^-_{t+1}     │     │
         │  └──────────────────┬───────────────────────┘     │
         │                     ▼                              │
         │  ┌──────────────────────────────────────────┐     │
         │  │ STAGE F: Novelty Gate (D, χ)              │     │
         │  │ χ=1 → GoT growth │ χ=0 → keep in MVKB    │     │
         │  └──────────────────┬───────────────────────┘     │
         │                     ▼                              │
         │  ┌──────────────────────────────────────────┐     │
         │  │ STAGE G: GoT Node + Relation Estimator    │     │
         │  │ SUP(+1) │ CON(-1) │ REF(+λ_r) │ IND(0)   │     │
         │  └──────────────────┬───────────────────────┘     │
         │                     ▼                              │
         │  ┌──────────────────────────────────────────┐     │
         │  │ STAGE H: Relational Propagation           │     │
         │  │ φ̃_u = logit(φ_u) + Σ w_vu · m_v          │     │
         │  │ p_{t+1} = Softmax(updated logits)         │     │
         │  └──────────────────┬───────────────────────┘     │
         │                     ▼                              │
         │  ┌──────────────────────────────────────────┐     │
         │  │ STAGE I: Progress & Uncertainty            │     │
         │  │ U, Δ, Γ, IG = U_t - U_{t+1}               │     │
         │  └──────────────────┬───────────────────────┘     │
         │                     ▼                              │
         │  ┌──────────────────────────────────────────┐     │
         │  │ STAGE J: Cross-Modal Verification          │     │
         │  │ c_i, V_u, C_u, F_u, F_i                   │     │
         │  └──────────────────┬───────────────────────┘     │
         │                     ▼                              │
         │  ┌──────────────────────────────────────────┐     │
         │  │ STAGE K: Failure Memory (Fmem_{t+1})       │     │
         │  │ Store only on χ=0 or non-empty failures    │     │
         │  └──────────────────┬───────────────────────┘     │
         │                     ▼                              │
         │  ┌──────────────────────────────────────────┐     │
         │  │ STAGE L: State Encoder → s_{t+1}           │     │
         │  │ Fixed-dim vector ∈ ℝ^d                     │     │
         │  └──────────────────┬───────────────────────┘     │
         │                     ▼                              │
         │  ┌──────────────────────────────────────────┐     │
         │  │ STAGE O: Dense Reward r_t                  │     │
         │  │ λ_ig·IG + λ_f·ΔF + λ_r·Δφ̃ - c(a_t) - pen │     │
         │  └──────────────────┬───────────────────────┘     │
         │                     │                              │
         │            Done? (Stop / Budget / T_max)          │
         │               │ No → loop to Stage B              │
         └───────────────┼────────────────────────────────────┘
                         │ Yes
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│  STAGE M: Terminal Decision                                     │
│  y* = argmax_i [ log p_{T,i} + η · log F_i ]                   │
│                                                                 │
│  STAGE N: Provenance Explanation (JSON Trace)                   │
│  Actions → Issues → Evidence → GoT Path → Faithfulness          │
└─────────────────────────────────────────────────────────────────┘
```

### 4.1 RL Meta-Controller MDP Decision Loop

The diagram below details the closed-loop Markov Decision Process (MDP) wherein the hierarchical RL Meta-Controller ($\pi_\theta$) observes the multi-modal reasoning state $s_t$, selects factorized actions with valid-target masking, drives evidence acquisition, updates the Graph-of-Thought, and receives dense reliability rewards:

```mermaid
flowchart TD
    subgraph Agent ["RL Meta-Controller Policy π_θ(o_t, z_t | s_t)"]
        StateIn["State Vector s_t in ℝ^d"] --> PolicyNet["Hierarchical Actor-Critic Policy Network"]
        PolicyNet --> OpHead["Operation Head P(o_t | s_t)<br/>Operations: Invoke, Expand, Compare, Revise, Verify, Stop"]
        PolicyNet --> TargetHead["Target Head P(z_t | s_t, o_t)<br/>Targets: Agents, Nodes, Candidate Pairs, Null"]
        Mask["Action Mask M_t(s_t)<br/>Filters invalid targets per operation"] -.-> TargetHead
        OpHead --> Action["Hierarchical Action a_t = (o_t, z_t)"]
        TargetHead --> Action
    end

    subgraph Environment ["AMGoT-VQA Sequential Reasoning Environment (AMGoTEnv)"]
        Action --> Dispatcher["Stage D: Action Dispatcher"]
        
        Dispatcher -->|"o_t = Invoke"| Specialists["Stage C: 6 Specialized Agents<br/>A_vis, A_spa, A_cnt, A_sem, A_com, A_log"]
        Dispatcher -->|"o_t in {Expand, Compare, Revise}"| GraphOps["Graph Operators<br/>f_expand, f_compare, f_revise"]
        Dispatcher -->|"o_t = Verify"| TargetVer["Targeted Node Verifier<br/>f_actver(z_t)"]
        Dispatcher -->|"o_t = Stop"| Term["Stage M: Terminal Decision<br/>y* = argmax [log p + η log F]"]
        
        Specialists --> Evidence["Raw Evidence E_{t+1}"]
        GraphOps --> Evidence
        TargetVer --> Evidence
        
        Evidence --> Grounding["Stage E: Evidence Grounding & MVKB<br/>Construct KnowledgeTuple K_{t+1}"]
        Grounding --> NoveltyGate["Stage F: Novelty Gate (D, χ)<br/>D = max cos(e_issue, e_r), χ in {0, 1}"]
        
        NoveltyGate -->|"χ = 1 (Admit to Graph)"| GoT["Stage G: Graph-of-Thought (G_{t+1})<br/>Create GoTNode & GoTEdge with signed weights"]
        NoveltyGate -->|"χ = 0 (Reject Redundancy)"| FailMem["Stage K: Failure Memory (Fmem)<br/>Record Redundant Step"]
        
        GoT --> Propagation["Stage H: Relational Belief Propagation<br/>φ̃_u = logit(φ_u) + Σ w_vu · m_v<br/>Updated beliefs p_{t+1} = Softmax(logits)"]
        
        Propagation --> Progress["Stage I: Progress & Uncertainty<br/>Entropy U, Top-2 Margin Δ, Shift Γ, IG = U_t - U_{t+1}"]
        Propagation --> Verifier["Stage J: Cross-Modal Faithfulness Verifier<br/>Visual Support V_u, Contradiction C_u<br/>Node Faithfulness F_u = clip(V_u - λ_c·C_u, 0, 1)"]
        
        Verifier -->|"F_u < τ_f (Hallucination Detected)"| FailMem
        
        Progress --> StateEnc["Stage L: State Encoder<br/>Assemble next observation s_{t+1} in ℝ^d"]
        Verifier --> StateEnc
        GoT --> StateEnc
        FailMem --> StateEnc
        
        Progress --> RewardEngine["Stage O: Dense Reward Engine<br/>r_t = λ_ig·IG + λ_f·ΔF + λ_r·Δφ̃ - c(a_t) - penalties"]
        Verifier --> RewardEngine
    end

    StateEnc -->|"Next State s_{t+1}"| StateIn
    RewardEngine -->|"Dense Reward r_t"| PolicyNet
```

### 4.2 Graph-of-Thought (GoT) Structure & Propagation Graph

The diagram below illustrates the dynamic reasoning graph ($G_t = (\mathcal{V}_t, \mathcal{E}_t)$) upon which the RL controller acts. Nodes represent candidate hypotheses and grounded visual/semantic claims; edges represent typed, signed relationships (`SUP`, `CON`, `REF`) that drive candidate belief refinement:

```mermaid
flowchart TD
    subgraph Candidates ["Candidate Answer Hypotheses (Y, p_t)"]
        Cand1["Candidate y_1: Red-tailed Hawk<br/>Belief p_t(y_1) = 0.72 | Faithfulness F_1 = 0.88"]
        Cand2["Candidate y_2: Barn Owl<br/>Belief p_t(y_2) = 0.28 | Faithfulness F_2 = 0.15"]
    end

    subgraph GoT ["Dynamic Reasoning Graph G_t = (V_t, E_t)"]
        Node1["Node u_1 (A_vis): Curved sharp raptor beak<br/>Local Support φ_1 = 0.90 | Propagated Reliability φ̃_1 = 0.88"]
        Node2["Node u_2 (A_spa): Perched in bright daylight on high open branch<br/>Local Support φ_2 = 0.85 | Propagated Reliability φ̃_2 = 0.82"]
        Node3["Node u_3 (A_vis): Barred wing feathers with reddish-brown tail<br/>Local Support φ_3 = 0.80 | Propagated Reliability φ̃_3 = 0.79"]
        Node4["Node u_4 (A_com): Nocturnal hunting behavior<br/>Local Support φ_4 = 0.20 | Propagated Reliability φ̃_4 = 0.12"]
        
        Node3 -->|"REF (+λ_r = +0.5): Refines beak/species plumage"| Node1
        Node1 -->|"SUP (+1.0): Strong morphological support"| Cand1
        Node2 -->|"SUP (+1.0): Daytime perch supports diurnal raptor"| Cand1
        Node2 -->|"CON (-1.0): Daytime perch contradicts nocturnal owl"| Cand2
        Node4 -->|"SUP (+1.0): Trait aligns with owl hypothesis"| Cand2
    end

    subgraph VerifierEngine ["Cross-Modal Verifier (Stage J) Feedback"]
        V_score["Visual Support V_u: Evaluated against image pixels"]
        C_score["Visual Contradiction C_u: Inconsistency with image pixels"]
        F_score["Faithfulness: F_u = clip(V_u - λ_c · C_u, 0, 1)"]
        
        V_score --> F_score
        C_score --> F_score
    end

    Node1 -.->|"Verified Grounding (V_1 = 0.92, C_1 = 0.04)"| V_score
    Node4 -.->|"Contradiction Detected: Daylight contradicts nocturnal trait"| C_score
    F_score -.->|"Provides Candidate Faithfulness F_i"| Candidates
```

---

## 5. Core Runtime Objects

| Object | Minimum Fields | Purpose |
|---|---|---|
| `Sample` | id, dataset, image/null, question, choices/null, answers, metadata | Dataset-independent input |
| `Candidate` | candidate_id, text, current_belief | Competing answer hypothesis |
| `Evidence` | round, action, agent/operator, claim, regions, confidence, raw_output | New information from an action |
| `KnowledgeTuple` | round, action, issue, grounded_evidence, candidate, hypothesis, local_support | Provenance-aware MVKB unit |
| `GoTNode` | node_id, candidate, hypothesis, evidence, action, issue, local_support, embedding, round | Reasoning hypothesis node |
| `GoTEdge` | src, dst, relation, confidence, signed_weight | SUP/CON/REF relation |
| `Verification` | answer_consistency, node_visual_support, contradiction, faithfulness, failures | Faithfulness feedback |
| `FailureRecord` | action, issue, novelty, admission, descriptors | Persistent undesirable-reasoning memory |
| `ControllerState` | multimodal_summary, beliefs, progress, graph_summary, faithfulness, failures, budget | Fixed-dimensional RL observation |
| `Trace` | all states/actions/rewards/graphs/prediction/cost | Reproducibility and analysis |

---

## 6. Stage-by-Stage Design Specification

### Stage A — Multimodal Initialization & Candidate Belief Formation
**Module:** `pipeline/initialize.py`
**Output:** `x0, C0, Y, p0, M0, G0, F0, U0, Δ0, s0`

**Rules:**
- For multiple-choice inputs, use provided choices as Y; **never regenerate choices**
- For open-ended VQA, generate a compact candidate list without access to ground-truth, normalize/deduplicate, then score
- Store `I, Q, x0, C0, Y, p0` in `M0`; initialize `G0 = (∅, ∅)` and `Fmem = ∅`
- Compute normalized entropy `U0` and top-2 margin `Δ0`
- Build a **fixed-dimensional** `s0` — do not pass Python graph/dictionary objects directly into the neural policy
- `p0 = Softmax(s(y_i | I, Q) / τ)` and verify `Σ p0 = 1.0`, no NaN

### Stage B — Hierarchical RL-Guided Reasoning Control
**Module:** `controller/policy.py`, `controller/action_space.py`
**Output:** `a_t = (o_t, z_t)`, action mask

**Rules:**
- Operation set: **{Invoke, Expand, Compare, Revise, Verify, Stop}**
- Operation and target selection are **factorized** — implement operation-conditioned target masking before sampling
- Invoke target → one of the 6 specialized agents
- Expand/Revise/Verify target → one existing GoT node
- Compare target → a valid competing hypothesis/candidate pair
- Stop target → null
- **At t=0, GoT is empty** → node-based actions and Compare **must be masked**
- Training: sample valid actions from the policy; Inference: greedy argmax

### Stage C — Specialized Reasoning Agents
**Module:** `agents/specialized.py`
**Output:** Structured `Evidence` per agent

**Rules:**
- Six logical capabilities: `A_vis` (visual), `A_spa` (spatial), `A_cnt` (counting), `A_sem` (semantic), `A_com` (commonsense), `A_log` (logical/compositional)
- Implemented as **role-conditioned prompts over shared frozen backbone** (not 6 separate models)
- Every agent receives the same structured reasoning context plus its task-specific instruction
- Every agent must return structured evidence: `{claim, provenance, confidence, visual_entities}`
- Keep observed visual facts **separate** from inferred commonsense facts
- Log model ID, prompt version, temperature, token budget, and raw response

### Stage D — Action-Conditioned Evidence Acquisition
**Module:** `pipeline/reasoning_step.py`
**Output:** `E_{t+1}`

**Rules:**
- Build context `C_t = (I, Q, Y, p_t, M_t, G_t, Fmem_t)`
- Invoke executes `A_{z_t}(C_t)`; Expand/Compare/Revise execute graph reasoning `f_{o_t}(z_t, C_t)`
- **Targeted Verify is an RL action** — it must not be confused with the systematic verifier (Stage J) that runs after every reasoning update
- All non-terminal actions return `E_{t+1}`
- Use a **common Evidence schema** so downstream modules are agent-independent

### Stage E — Evidence Grounding & MVKB Construction
**Module:** `memory/mvkb.py`, `pipeline/grounding.py`
**Output:** `r_{t+1}, e_{t+1}, K_{t+1}, M⁻_{t+1}`

**Rules:**
- `f_issue` identifies what is being investigated, not the final answer
- `f_ground` returns regions/objects/attributes as explicit visual evidence
- `f_select` chooses active candidates `Y⁺_{t+1}`; make the rule configurable and logged
- `f_hyp` constructs `h_{i,t+1}` for each active candidate
- `f_sup` returns local visual-semantic support `φ ∈ [0, 1]`
- **Append E and K to M⁻ even if the later novelty gate rejects graph admission**

### Stage F — Novelty-Aware Knowledge Admission
**Module:** `memory/novelty.py`
**Output:** `D_{t+1}, χ_{t+1}`

**Rules:**
- Compare new issue embedding against **issue history R_t only** — not against heterogeneous MVKB objects
- If no previous issues, set redundancy contribution to 0
- `D = max_{r ∈ R_t} cos(e_issue, e_r)`, `χ = 𝟙(D < τ_d ∧ relevance > τ_r)`
- **χ=0 means "do not grow the GoT"** — it does not delete the evidence from MVKB
- Store D and χ (they contribute to progress and redundancy reward)

### Stage G — Dynamic Evidence-Aware Graph-of-Thought
**Module:** `got/graph.py`, `got/relation_estimator.py`
**Output:** `G_{t+1}`

**Rules:**
- For each admitted tuple, create GoT node with: hypothesis, grounded evidence, candidate, action, issue, local support, round provenance
- Map nodes to a common embedding; estimate semantic relations with a **frozen relation estimator**
- **Relation classes:** SUP, CON, REF, IND
- **Signed weights:** SUP → +1, CON → −1, REF → +λ_r, IND → 0
- Store relation type **as well as** signed weight — do not collapse semantics into a scalar only
- Only retain sufficiently confident non-independent relations
- **Limit pair comparisons** using candidate relevance/recency/top-k retrieval to avoid quadratic explosion

### Stage H — Relational Propagation & Candidate Belief Refinement
**Module:** `got/propagation.py`
**Output:** Node reliability `φ̃`, updated `p_{t+1}`

**Rules:**
- `φ̃_u = logit(φ_u) + Σ_v w_vu · m_v` — propagation in logit space
- **Clip local support before logit** to avoid infinities
- Normalize incoming signed messages by sum of absolute edge weights
- Nodes with no incoming neighbors → message = 0
- Compute question relevance `ω_u` for node aggregation
- **Center candidate graph evidence to [−1, 1]** so graph evidence can strengthen or weaken
- If a candidate has no graph nodes → graph contribution = 0
- Normalize updated candidate logits with softmax → `p_{t+1}`; verify `Σ p_{t+1} = 1.0`

### Stage I — Reasoning Progress & Uncertainty
**Module:** `controller/progress.py`
**Output:** `U, Δ, Γ, IG, D, χ`

**Rules:**
- `U = −Σ p_i log p_i / log K` (normalized entropy)
- `Δ = p_{(1)} − p_{(2)}` (top-2 margin, in [0, 1])
- `Γ` = inter-round belief shift
- `IG = U_t − U_{t+1}` (positive means uncertainty reduced; computed **after** belief update)
- Progress indicators feed the next state and reward; **they should not independently force stopping**

### Stage J — Cross-Modal Faithfulness Verification
**Module:** `verifier/cross_modal.py`, `verifier/faithfulness.py`, `got/path_selector.py`
**Output:** `F_{t+1}, ξ_{t+1}`

**Rules:**
- Compute answer-level consistency `c_i`
- Extract the **dominant supporting subgraph/path** `P_i` from the current GoT
- For each verified node: `V_u` (visual support), `C_u` (visual contradiction)
- `F_u = clip(V_u − λ_c · C_u, 0, 1)` — node faithfulness, bounded [0, 1]
- Aggregate path grounding using question relevance weights
- Fuse answer consistency + grounding + relational reliability → candidate faithfulness `F_i`
- If node falls below `τ_f` → create **structured failure descriptor** (node/provenance/failure_type/evidence)
- If candidate has no supporting path → use answer-level fallback (do not divide by zero)

### Stage K — Failure Memory & Persistent Memory Update
**Module:** `memory/failure_memory.py`
**Output:** `Fmem_{t+1}`

**Rules:**
- Failure memory stores **only undesirable reasoning** — distinct from MVKB which stores complete history
- Create `ζ = (action, issue, D, χ, current_failures)`
- **Update failure memory only if** `χ = 0` or failures are non-empty
- Complete `M_{t+1}` with updated graph, beliefs, progress, faithfulness, failures, and failure memory
- **Do not put every successful action into failure memory**

### Stage L — State Transition & Multi-Round Deliberation
**Module:** `controller/state_encoder.py`
**Output:** `s_{t+1} ∈ ℝ^d`

**Rules:**
- `s_t = [v_multimodal, p_t, progress_t, g_got, f_faith, f_fail, B_t/B_0]`
- Graph readout must include node representations **and** typed edge information
- Failure encoders must handle empty sets
- Budget update uses action cost `c(a_t)`
- **Termination:** learned Stop OR exhausted budget OR T_max
- Record the **exact termination reason** for every sample

### Stage M — Faithfulness-Aware Terminal Decision
**Module:** `pipeline/terminal.py`
**Output:** `y*`

**Rules:**
- `y* = argmax_i [ log p_{T,i} + η · log F_i ]` — **log-space fusion**, not argmax belief alone
- Use the final systematic faithfulness score already computed; do not introduce a redundant terminal verifier
- `η` controls belief-faithfulness trade-off; **must be tuned on validation data**
- Return selected candidate text after **deterministic answer normalization**

### Stage N — Provenance-Grounded Explanation
**Module:** `pipeline/provenance.py`
**Output:** Structured JSON explanation

**Rules:**
- Extract the final candidate's supporting GoT path
- Return: executed actions, investigated issues, grounded visual evidence, supporting nodes/edges, node faithfulness/failures, final belief, final faithfulness
- Temporal order recovered from node round/action provenance
- **Keep raw structured JSON** even if a human-readable rendering is later generated

### Stage O — Reliability-Aware RL Optimization
**Module:** `controller/reward.py`, `controller/train_controller.py`
**Output:** `r_t`, `R_term`, trained policy

**Rules:**
- Dense reward: `r_t = λ_ig · IG + λ_f · ΔF + λ_r · Δφ̃ − c(a_t) − penalties`
- Terminal reward: task correctness + final faithfulness + trajectory-length penalty
- **Log each reward component separately** — otherwise policy collapse cannot be diagnosed
- Normalize reward scales before tuning weights
- Use validation episodes to tune reward weights and thresholds
- **Freeze reasoning backbones first** — train only the controller so improvements are attributed to orchestration

---

## 7. Project Structure

```
BTP2/
├── README.md                           # Comprehensive AMGoT-VQA architecture & execution plan
├── pyproject.toml                      # Package build configuration & metadata
├── requirements.txt                    # Project dependencies (pinned & conflict-free)
├── .gitignore                          # Ignores personal/, .venv/, caches, outputs/
├── configs/
│   ├── default.yaml                    # Master default hyperparameters (schema validated)
│   ├── ppo.yaml                        # PPO RL controller training configuration
│   └── benchmarks/                     # Benchmark-specific override configurations
│       ├── scienceqa.yaml              # ScienceQA evaluation config
│       ├── okvqa.yaml                  # OK-VQA evaluation config
│       ├── vqa_introspect.yaml         # VQA-Introspect evaluation config
│       └── math.yaml                   # MATH benchmark evaluation config
├── docs/                               # Phase specifications & architectural manuals
│   ├── README.md                       # Documentation index & navigation portal
│   ├── phase_1_foundation.md           # Full Phase 1 technical specification & API manual
│   ├── phase_2_backbones.md            # Full Phase 2 technical specification & API manual
│   ├── phase_3_agents_mvkb.md          # Full Phase 3 technical specification & API manual
│   ├── phase_4_got_propagation.md      # Full Phase 4 technical specification & API manual
│   └── phase_5_verifier_failure_memory.md # Full Phase 5 technical specification & API manual
├── src/amgot_vqa/                      # Primary package source directory
│   ├── __init__.py                     # Package entry point
│   ├── core/                           # Foundation runtime primitives & configuration
│   │   ├── __init__.py                 # Exports all core dataclasses and config loaders
│   │   ├── types.py                    # 10 core runtime dataclasses (§5)
│   │   └── config.py                   # YAML loader, schema validator, and _base_ resolver
│   ├── datasets/                       # Benchmark data ingestion & scoring
│   │   ├── __init__.py                 # Exports loaders and scorers
│   │   ├── loaders.py                  # Loaders for ScienceQA, OK-VQA, VQA-Introspect, MATH
│   │   └── scorers.py                  # Official evaluation functions (VQA soft score, exact match, choice, symbolic)
│   ├── utils/                          # Cross-cutting utility modules
│   │   ├── __init__.py                 # Exports normalization and trace logging
│   │   ├── text_norm.py                # Text/VQA/LaTeX normalization & soft matching
│   │   ├── trace_logger.py             # Per-sample atomic JSONL tracer adhering to §17
│   │   └── experiment.py               # Experiment manager [Phase 2]
│   ├── backbones/                      # Frozen vision & language models [Phase 2]
│   │   ├── __init__.py                 # Exports VLMClient, LLMClient, SentenceEmbedder
│   │   ├── vlm.py                      # Unified VLM wrapper (BLIP-2/LLaVA/Qwen2-VL)
│   │   ├── llm.py                      # LLM wrapper (Phi-3/Qwen2.5/OpenAI)
│   │   └── embedder.py                 # Dense SentenceTransformer embedder ((N, 384), cos())
│   ├── agents/                         # Capability-specialized reasoning agents [Phase 3]
│   │   ├── base.py                     # BaseAgent interface + Evidence schema
│   │   ├── specialized.py              # 6 role-conditioned agents (vis, spa, cnt, sem, com, log)
│   │   └── prompts.py                  # Structured agent & operator prompt templates
│   ├── memory/                         # Evidence storage & novelty admission [Phase 3-5]
│   │   ├── mvkb.py                     # Multi-View Knowledge Base (MVKB)
│   │   ├── novelty.py                  # Novelty admission gate (D, χ)
│   │   └── failure_memory.py           # Persistent failure memory (Fmem)
│   ├── got/                            # Graph-of-Thought deliberation [Phase 4]
│   │   ├── graph.py                    # NetworkX-backed GoT data structure
│   │   ├── relation_estimator.py       # Semantic relation classifier (SUP/CON/REF/IND)
│   │   ├── propagation.py              # Signed relational belief propagation
│   │   └── path_selector.py            # Dominant supporting subgraph extraction
│   ├── verifier/                       # Cross-modal verification [Phase 5]
│   │   ├── cross_modal.py              # Cross-modal visual grounding judge
│   │   └── faithfulness.py             # Node & candidate faithfulness (V_u, C_u, F_i)
│   ├── controller/                     # RL meta-controller [Phase 6-7]
│   │   ├── action_space.py             # Hierarchical action definitions & valid masks
│   │   ├── state_encoder.py            # Fixed-dim state vector builder (s_t ∈ ℝ^d)
│   │   ├── policy.py                   # Hierarchical Actor-Critic policy network
│   │   ├── progress.py                 # U, Δ, Γ, IG progress indicator computation
│   │   ├── reward.py                   # Dense & terminal reward engine
│   │   └── train_controller.py         # PPO controller training loop
│   ├── env/                            # Reinforcement learning environment [Phase 6]
│   │   └── amgot_env.py                # Gymnasium-compatible AMGoTEnv
│   └── pipeline/                       # End-to-end execution pipeline [Phase 6]
│       ├── initialize.py               # Stage A multimodal initialization
│       ├── grounding.py                # Stage E evidence grounding
│       ├── reasoning_step.py           # Stage D action dispatcher
│       ├── terminal.py                 # Stage M log-space belief-faithfulness decision
│       └── provenance.py               # Stage N provenance explanation generator
├── core/                               # Root convenience forwarding wrapper for amgot_vqa.core
│   ├── __init__.py
│   ├── types.py
│   └── config.py
├── datasets/                           # Root convenience forwarding wrapper for amgot_vqa.datasets
│   ├── __init__.py
│   ├── loaders.py
│   └── scorers.py
├── backbones/                          # Root convenience forwarding wrapper for amgot_vqa.backbones
│   ├── __init__.py
│   ├── vlm.py
│   ├── llm.py
│   └── embedder.py
├── utils/                              # Root convenience forwarding wrapper for amgot_vqa.utils
│   ├── __init__.py
│   ├── text_norm.py
│   └── trace_logger.py
├── scripts/                            # Experiment and evaluation scripts [Phases 2 & 8]
│   ├── run_baseline.py                 # Frozen-backbone direct-answering baseline runner
│   ├── run_eval.py                     # Full pipeline evaluation across all benchmarks [Phase 8]
│   ├── run_ablations.py                # Automated 10-ablation runner [Phase 8]
│   ├── generate_tables.py              # Auto-generate paper tables & figures from traces [Phase 8]
│   ├── visualize_self_correction.py    # Self-correction success/failure case visualizer [Phase 8]
│   ├── evaluate_baseline_subset.py     # 20% random subset baseline evaluation
│   ├── inspect_pipeline_sample.py      # Single-sample step-by-step pipeline inspector
│   ├── batch_walkthrough.py            # Batch walkthrough (7 samples x 4 datasets)
│   ├── test_real_models.py             # Real backbone smoke tests
│   └── download_models.py              # Model/dataset download scripts
├── results/                            # Baseline and evaluation output artifacts
│   └── baseline/                       # Frozen baseline evaluation results, tables & traces
│       ├── baseline_results.json
│       ├── baseline_summary.md
│       └── traces/                     # Per-dataset §17 JSONL trace logs
├── tests/                              # Unit & integration test suites
│   ├── test_phase1.py                  # Phase 1 Foundation test suite (31 unit tests)
│   ├── test_phase2.py                  # Phase 2 Backbones & Baseline test suite (15 unit tests)
│   ├── test_integration_phase1_phase2.py # Cross-phase end-to-end integration test suite (15 tests)
│   ├── test_got.py                     # GoT propagation unit tests [Phase 4]
│   ├── test_novelty.py                 # Novelty gate tests [Phase 4]
│   ├── test_verifier.py                # Verifier & failure memory tests [Phase 5]
│   ├── test_action_mask.py             # Action masking at t=0 [Phase 6]
│   ├── test_state_encoder.py           # Fixed-dim output verification [Phase 6]
│   ├── test_env_smoke.py               # Random-valid policy smoke test [Phase 6]
│   └── test_real_gpu_integration.py    # Full real GPU integration test (no mocks) [Phase 8]
└── personal/                           # [gitignored] Reference papers, notes & legacy notebook
```

---

## 8. Methodology-to-Code Mapping

| Paper Subsection | Implementation Module | Required Output |
|---|---|---|
| Initialization | `pipeline/initialize.py` | x0, C0, Y, p0, M0, G0, F0, U0, Δ0, s0 |
| RL Control | `controller/policy.py` + `action_space.py` | a_t=(o_t,z_t), action mask |
| Evidence Acquisition | `pipeline/reasoning_step.py` + `agents/` | E_{t+1} |
| Grounding/MVKB | `pipeline/grounding.py` + `memory/mvkb.py` | r_{t+1}, e_{t+1}, K_{t+1}, M⁻_{t+1} |
| Novelty Admission | `memory/novelty.py` | D_{t+1}, χ_{t+1} |
| GoT Construction | `got/graph.py` + `got/relation_estimator.py` | G_{t+1} |
| Propagation | `got/propagation.py` | node reliability, p_{t+1} |
| Progress | `controller/progress.py` | u_{t+1} |
| Verification | `verifier/` + `got/path_selector.py` | F_{t+1}, ξ_{t+1} |
| Failure Memory | `memory/failure_memory.py` | Fmem_{t+1} |
| State Transition | `controller/state_encoder.py` | s_{t+1} |
| Terminal Decision | `pipeline/terminal.py` | y*, explanation |
| RL Optimization | `controller/reward.py` + `train_controller.py` | r_t, R_term, trained policy |

---

## 9. Equation-to-Implementation Checklist

| Quantity | Code Requirement | Sanity Check |
|---|---|---|
| p0 / p_{t+1} | Softmax-normalized candidate belief | Σ ≈ 1; no NaN |
| U | Normalized entropy | Low for peaked belief |
| Δ | top1 − top2 margin | In [0, 1] |
| D, χ | Novelty/relevance gate | Rejected evidence stays in MVKB |
| ρ, w | Typed relation + signed weight | CON negative; IND absent from propagation |
| φ̃ | Propagated node reliability | Finite and bounded |
| IG | U_t − U_{t+1} | Computed after belief update |
| F_u / F_i | Node/candidate faithfulness | Bounded [0, 1] |
| B | Remaining budget | Never negative |
| r_t | Dense RL reward | All components logged |
| R_term | Terminal reward | Computed once at episode end |

---

## 10. Implementation Decisions & Configuration

The methodology specifies mathematical roles but does not uniquely specify concrete backbones, prompts, RL optimizer, graph readout, thresholds, or reward weights. **These must be selected explicitly, documented, and version-controlled in config files.**

| Decision | Recommended First Implementation | Must Be Ablated? |
|---|---|---|
| Reasoning agents | Role-conditioned prompts over one frozen strong VLM/LLM | Yes |
| Relation estimator | Frozen LLM/VLM structured classifier prompt | Yes / audit relation accuracy |
| Graph readout | Simple pooled node + relation statistics initially | Yes if replaced by learned GNN |
| RL optimizer | PPO | Yes; document |
| Candidate K | 5 for open-ended VQA | Yes |
| T_max | 5 initially | Yes |
| Grounding | Question-conditioned detector/grounding model | Audit qualitative grounding |
| Verifier | Frozen cross-modal judge with structured output | Audit against manually checked subset |
| VLM backbone | BLIP-2 3B (8-bit) → upgrade to Qwen2-VL if VRAM allows | Document |
| LLM backbone | Qwen2.5-3B-Instruct (local) | Document |
| Embedding model | all-MiniLM-L6-v2 (384-dim) | Fixed |

---

## 11. Execution Rules

These rules are **non-negotiable** and must be followed throughout the entire implementation:

### Architecture Invariants
1. **The GoT must actively feed into subsequent controller states and candidate belief updates.** A graph that only visualizes or is used post-hoc fails the specification.
2. **The verifier must affect later controller decisions through the state.** A verifier applied only after prediction does not implement the proposed method.
3. **Learned stopping must be measurable against fixed-round reasoning.**

### Coding Rules
4. **Never silently invent implementation choices** — select them in config files and document them.
5. **Do not begin RL training before the deterministic environment passes all unit tests** (§15). Otherwise controller learning will hide implementation bugs.
6. **Freeze reasoning backbones** during controller training. Improvements must be attributable to orchestration, not hidden backbone fine-tuning.
7. **All reward components must be logged individually.** Never log only the total.
8. **Every equation in the paper must have a corresponding tested code path.**

### Data Rules
9. **Do not hard-code dataset counts from secondary descriptions** — verify exact split files/counts from official dataset releases.
10. **Use the same dataset-independent pipeline for every benchmark.**
11. **MATH is text-only** — it cannot support claims about visual grounding. Keep text-only results separate from visual-faithfulness claims.
12. **For multiple-choice datasets, use provided choices as Y** — never regenerate choices.

### Reproducibility Rules
13. **Every experiment must save**: random seed, model revision, prompt version, configuration hash.
14. **Per-sample JSONL traces** must be saved for every evaluated split.
15. **All paper tables and figures must be regenerable from saved traces** via automated scripts.

### Testing Rules
16. **Test with random-valid policy and heuristic policy** before starting RL training.
17. **Same seed + same checkpoint = deterministic greedy inference.**

---

## 12. Phased Implementation Plan

### Phase 1: Foundation (Dataset + Types + Config) — ✅ Completed
**Deliverable:** Loadable datasets, all runtime dataclasses, YAML config, trace logger, and 31/31 unit tests passing.  
> 📖 Detailed Technical Specification: [`docs/phase_1_foundation.md`](docs/phase_1_foundation.md)


| Task | Module | Acceptance Criteria | Status |
|---|---|---|:---:|
| Define all 10 runtime dataclasses | `core/types.py` (`src/amgot_vqa/core/types.py`) | Each class instantiable with default/test values | ✅ Complete |
| YAML config loader with schema validation | `core/config.py` (`src/amgot_vqa/core/config.py`) | Loads `configs/default.yaml`, rejects invalid keys | ✅ Complete |
| Dataset loaders for ScienceQA, OK-VQA, VQA-Introspect, MATH | `datasets/loaders.py` (`src/amgot_vqa/datasets/loaders.py`) | Each returns `List[Sample]`; 100+ samples loadable | ✅ Complete |
| Official scoring functions | `datasets/scorers.py` (`src/amgot_vqa/datasets/scorers.py`) | VQA soft score, exact match, choice accuracy, symbolic equiv. | ✅ Complete |
| Per-sample JSONL trace logger | `utils/trace_logger.py` (`src/amgot_vqa/utils/trace_logger.py`) | Writes valid JSONL; schema matches §17 | ✅ Complete |
| Answer normalization | `utils/text_norm.py` (`src/amgot_vqa/utils/text_norm.py`) | Ported from notebook `normalize_answer` + extended | ✅ Complete |
| `requirements.txt` | root | `pip install -r requirements.txt` succeeds | ✅ Complete |


### Phase 2: Backbone Wrappers + Frozen Baseline — ✅ Completed
**Deliverable:** Working VLM/LLM/embedder, frozen-backbone baseline accuracy on all datasets, 15 unit/smoke tests, and Markdown summary table.  
> 📖 Detailed Technical Specification: [`docs/phase_2_backbones.md`](docs/phase_2_backbones.md)

| Task | Module | Acceptance Criteria | Status |
|---|---|---|:---:|
| Unified VLM wrapper | `backbones/vlm.py` (`src/amgot_vqa/backbones/vlm.py`) | Supports BLIP-2, LLaVA, Qwen2-VL; `vlm_generate()` smoke test | ✅ Complete |
| LLM wrapper | `backbones/llm.py` (`src/amgot_vqa/backbones/llm.py`) | Supports Phi-3, Qwen2.5, OpenAI; `llm_complete()` smoke test | ✅ Complete |
| Embedder wrapper | `backbones/embedder.py` (`src/amgot_vqa/backbones/embedder.py`) | `embed()` returns (N, 384) normalized; `cos()` correct | ✅ Complete |
| Frozen-backbone baseline script | `scripts/run_baseline.py` | VLM direct answer → per-dataset accuracy table saved | ✅ Complete |

### Phase 3: Agents + MVKB + Grounding — ✅ Completed
**Deliverable:** 6 specialized agents, evidence grounding, MVKB construction, and 21 unit/integration tests passing.  
> 📖 Detailed Technical Specification: [`docs/phase_3_agents_mvkb.md`](docs/phase_3_agents_mvkb.md)

| Task | Module | Acceptance Criteria | Status |
|---|---|---|:---:|
| Base agent interface + Evidence schema | `agents/base.py` (`src/amgot_vqa/agents/base.py`) | Evidence dataclass validates all fields | ✅ Complete |
| 6 specialized agent prompts | `agents/specialized.py`, `agents/prompts.py` | Each returns valid Evidence; visual facts separated from commonsense | ✅ Complete |
| MVKB storage | `memory/mvkb.py` (`src/amgot_vqa/memory/mvkb.py`) | Append, query by candidate, deduplicate, serialize | ✅ Complete |
| Evidence grounding pipeline | `pipeline/grounding.py` (`src/amgot_vqa/pipeline/grounding.py`) | `f_issue`, `f_ground`, `f_select`, `f_sup` all callable | ✅ Complete |
| Stage A initialization | `pipeline/initialize.py` (`src/amgot_vqa/pipeline/initialize.py`) | Returns strongly-typed `InitialState` with stable p0, U0, Δ0 | ✅ Complete |

### Phase 4: Graph-of-Thought + Novelty Gate + Propagation — ✅ Completed
**Deliverable:** Working GoT with relational propagation and belief update, and 19 unit/integration tests passing.  
> 📖 Detailed Technical Specification: [`docs/phase_4_got_propagation.md`](docs/phase_4_got_propagation.md)

| Task | Module | Acceptance Criteria | Status |
|---|---|---|:---:|
| Novelty admission gate | `memory/novelty.py` (`src/amgot_vqa/memory/novelty.py`) | `D, χ` computed; rejected items in MVKB but not GoT | ✅ Complete |
| GoT graph data structure | `got/graph.py` (`src/amgot_vqa/got/graph.py`) | Add/remove nodes/edges; query by candidate; serializable | ✅ Complete |
| Relation estimator (SUP/CON/REF/IND) | `got/relation_estimator.py` (`src/amgot_vqa/got/relation_estimator.py`) | Returns distribution + confidence; IND → no edge | ✅ Complete |
| Signed relational propagation | `got/propagation.py` (`src/amgot_vqa/got/propagation.py`) | Logit-space update; `Σ p_{t+1} = 1.0`; no NaN/Inf | ✅ Complete |
| Path selector | `got/path_selector.py` (`src/amgot_vqa/got/path_selector.py`) | Extracts dominant supporting subgraph per candidate | ✅ Complete |
| **Unit tests: `test_got.py`, `test_novelty.py`, `test_integration_phase4.py`** | `tests/` | All 12 cases from §15 that apply + full integration | ✅ Complete |

### Phase 5: Cross-Modal Verifier + Failure Memory — ✅ Completed
**Deliverable:** Systematic verification that feeds back into state, and 17 unit/integration tests passing.  
> 📖 Detailed Technical Specification: [`docs/phase_5_verifier_failure_memory.md`](docs/phase_5_verifier_failure_memory.md)

| Task | Module | Acceptance Criteria | Status |
|---|---|---|:---:|
| Cross-modal visual judge | `verifier/cross_modal.py` (`src/amgot_vqa/verifier/cross_modal.py`) | `V_u, C_u` computed per node; text-only protection | ✅ Complete |
| Node + candidate faithfulness | `verifier/faithfulness.py` (`src/amgot_vqa/verifier/faithfulness.py`) | `F_u, F_i ∈ [0, 1]`; failure descriptors emitted | ✅ Complete |
| Persistent failure memory | `memory/failure_memory.py` (`src/amgot_vqa/memory/failure_memory.py`) | Records only on χ=0 or non-empty failures | ✅ Complete |
| **Unit & Integration tests: `test_verifier.py`, `test_integration_phase5.py`** | `tests/` | Empty path → fallback; successful action → no failure record | ✅ Complete |

### Phase 6: RL Environment + State Encoder + Action Space — ✅ Completed
**Deliverable:** Complete `AMGoTEnv` passable with random-valid and heuristic policies, fixed 128-D state encoder, dynamic action masking, log-space terminal fusion, provenance generator, and 25 unit/integration tests passing (143/143 total).  
> 📖 Detailed Technical Specification: [`docs/phase_6_rl_env.md`](docs/phase_6_rl_env.md)

| Task | Module | Acceptance Criteria |
|---|---|---|
| Action space + masking | `controller/action_space.py` | t=0 masks node actions; valid mask always non-empty |
| Fixed-dim state encoder | `controller/state_encoder.py` | Output is `ℝ^128` vector; handles empty GoT/failures without NaNs |
| Progress computation | `controller/progress.py` | `U, Δ, Γ, IG` correct; IG computed after update |
| AMGoTEnv | `env/amgot_env.py` | `reset()` → state + mask; `step()` → state, reward, done, info |
| Reasoning step dispatcher | `pipeline/reasoning_step.py` | Dispatches all 6 operation types correctly |
| Terminal decision (log-space fusion) | `pipeline/terminal.py` | `y* = argmax[log p + η log F]` |
| Provenance generator | `pipeline/provenance.py` | Returns valid JSON matching §17 schema |
| **Smoke test: random-valid policy** | `tests/test_env_smoke.py` | 10 episodes complete without crash; budget never negative |
| **Smoke test: heuristic policy** | `tests/test_env_smoke.py` | Fixed invoke→expand→verify→stop sequence runs |
| **Cross-phase integration test** | `tests/test_integration_phase6.py` | End-to-end multi-round run with §17 schema validation |

### Phase 7: Reward Function + PPO Training — ✅ Completed
**Deliverable:** Complete mathematical RL training framework adhering to `personal/RL_T.pdf` (Eq. 2–48, Table 1–4, Algorithm 1), including 483-D state representation, Hierarchical Actor-Critic policy, Stage O mathematical reward engine with potential-based shaping, PPO trainer with GAE, checkpoint persistence, and 28 unit/integration tests passing (171/171 total).  
> 📖 Detailed Technical Specification: [`docs/phase_7_ppo_controller.md`](docs/phase_7_ppo_controller.md)

| Task | Module | Acceptance Criteria |
|---|---|---|
| 483-D state representation | `controller/state_encoder.py` | Assembles $[x_0 (256); p_t (8); g_t (128); F_t (8); h_t (64); u_t (10); m_t (9)] \in \mathbb{R}^{483}$ with 128-D backward compatibility |
| Stage O reward engine | `controller/reward.py` | Implements Eq. (21)-(38): potential-based shaping ($r_t^{\text{shape}}$) with $\Phi(S_{\text{term}}) \equiv 0$, visual-masked faithfulness, graph reliability, cost, penalties, terminal reward, and individual breakdown |
| Hierarchical Actor-Critic network | `controller/policy.py` | Implements Eq. (6)-(13): shared 256-D MLP encoder, masked operation head ($l_t^o \in \mathbb{R}^6$), attention target scoring ($u_t(o, z)$), 47-D catalog, and linear critic head |
| PPO training loop + GAE | `controller/train_controller.py` | Algorithm 1: RolloutBuffer, GAE ($\hat{A}_t, \hat{R}_t$), clipped surrogate loss $L_{\text{CLIP}}$, critic MSE loss $L_V$, entropy regularizer $H(\pi_\theta)$, and curves logging |
| Reward scale & hyperparameters | `configs/ppo.yaml` | Aligned with Table 2–3 of `RL_T.pdf`: $\gamma=0.99, \lambda_{\text{gae}}=0.95, \epsilon=0.20, \lambda_s=0.50$ |
| **Unit tests: Stage O Reward** | `tests/test_reward.py` | 11 tests verifying potentials, shaping, visual masks, penalties, terminal bonus, and breakdowns |
| **Unit tests: Hierarchical Policy** | `tests/test_policy.py` | 9 tests verifying 483-D/128-D forward passes, dynamic masking, deterministic sampling, and checkpoint save/load |
| **Unit tests: PPO & Buffer** | `tests/test_ppo_training.py` | 6 tests verifying GAE computation, minibatch generation, rollout collection, gradient updates, and curves logging |
| **Cross-phase integration test** | `tests/test_integration_phase7.py` | 2 tests verifying dual-import identity parity and closed-loop training $\to$ checkpoint $\to$ inference $\to$ §17 schema validation |

### Phase 8: Full Evaluation + Ablations — ✅ Completed
**Deliverable:** Full pipeline evaluation, 10 ablation studies, auto table/figure generation, self-correction visualizations, real GPU integration test (no mocks), RL training with task_score + reward component logging, early stopping, and validation evaluation.

| Task | Module | Acceptance Criteria | Status |
|---|---|---|:---:|
| Full evaluation script | `scripts/run_eval.py` | Runs on all 4 datasets with heuristic/ppo/random policies; saves per-sample JSONL traces | ✅ Complete |
| All 10 ablations (§14) | `scripts/run_ablations.py` | Each ablation produces comparable results with CSV + Markdown tables | ✅ Complete |
| Auto table/figure generation | `scripts/generate_tables.py` | Regenerates main results, efficiency, faithfulness, agent distribution, stopping analysis tables + training curve plots (300 DPI) | ✅ Complete |
| Self-correction visualization | `scripts/visualize_self_correction.py` | Identifies + renders success and failure self-correction cases from traces | ✅ Complete |
| Real GPU integration test | `tests/test_real_gpu_integration.py` | No mocks: 7 samples × 4 datasets + 15-episode PPO training + trained inference, all with real BLIP-2/Qwen2.5-3B/MiniLM | ✅ Complete |
| PPO training bug fixes | `controller/train_controller.py` | Fixed prediction key bug, added task_score logging, reward component decomposition, validation evaluation, early stopping on KL/plateau | ✅ Complete |

---

## 13. Dataset & Evaluation Interface

| Dataset | Mode | Candidate Handling | Grounding / Verification | Scoring |
|---|---|---|---|---|
| **ScienceQA** | Provided choices | Use provided choices as Y | Visual branch when image exists; text-only compatibility when absent | Choice accuracy |
| **OK-VQA** | Generated | Generate compact candidates | Full visual grounding + answer/path faithfulness | Official VQA soft score |
| **VQA-Introspect** | Generated | Generate compact candidates | Full visual grounding; preserve pairing metadata | Official compatible VQA score |
| **MATH** | Solution/final-answer | Solution hypotheses | **No fabricated visual evidence**; text/equation consistency branch | Exact/symbolic equivalence |

> **Important:** MATH is text-only. It can test adaptive structured reasoning, but it **cannot** support claims about visual grounding. Keep text-only consistency results separate from visual-faithfulness claims.

---

## 14. Required Ablations

| # | Ablation | Remove/Replace | Question Answered |
|---|---|---|---|
| 1 | Backbone only | All AMGoT reasoning | How strong is the base model? |
| 2 | Fixed agents | RL routing | Does adaptive orchestration help? |
| 3 | Heuristic routing | Learned policy | Does RL add value beyond rules? |
| 4 | Linear chain | GoT | Does graph deliberation help? |
| 5 | No typed relations | SUP/CON/REF semantics | Are relational types useful? |
| 6 | No novelty gate | D, χ | Does redundancy control help? |
| 7 | No verifier | Systematic faithfulness | Does verification improve reliability? |
| 8 | Verifier no feedback | Remove verifier from next state | Is self-correction useful? |
| 9 | No failure memory | Persistent Fmem | Does history prevent repeated failures? |
| 10 | Fixed rounds | Learned Stop | Does adaptive stopping improve cost/performance? |

---

## 15. Unit Tests Before Experiments

| # | Test Case | Expected Behavior |
|---|---|---|
| 1 | Empty GoT at t=0 | Node-target actions masked |
| 2 | No prior issues | Novelty redundancy term = 0 |
| 3 | Rejected issue (χ=0) | Stored in MVKB, not graph |
| 4 | Independent relation | No propagation edge |
| 5 | Contradiction relation | Negative signed contribution |
| 6 | Node with no neighbors | Reliability = local-support update |
| 7 | Candidate with no nodes | Graph belief contribution = 0 |
| 8 | Empty verification path | Safe answer-level fallback |
| 9 | No failure/redundancy | Failure memory unchanged |
| 10 | Budget reaches zero | Episode terminates; logs budget reason |
| 11 | Text-only sample (MATH) | No visual evidence or visual score fabricated |
| 12 | Same seed + checkpoint | Greedy inference deterministic |

---

## 16. Metrics to Log

- Dataset-standard task score for every sample
- Candidate beliefs before/after every round
- U, Δ, Γ, IG, D, χ
- Candidate and node faithfulness, contradictions, failure descriptors
- Action/target sequence and action probabilities
- GoT node/edge counts and relation distribution
- Agent calls, verifier calls, model forward calls, tokens, wall-clock latency, peak memory
- Budget consumption and termination reason
- Reward components and total return
- Random seed, model revision, prompt version, configuration hash

---

## 17. Per-Sample Trace Schema

```json
{
  "sample_id": "str",
  "dataset": "str",
  "question": "str",
  "prediction": "str",
  "ground_truth": "str",
  "task_score": 0.0,
  "candidates": [
    {"text": "str", "p0": 0.0, "p_final": 0.0, "F_final": 0.0}
  ],
  "rounds": [
    {
      "t": 0,
      "state_summary": {},
      "valid_actions": [],
      "selected_action": "str",
      "target": "str",
      "evidence": {},
      "issue": "str",
      "grounded_evidence": {},
      "novelty": {"D": 0.0, "chi": 0},
      "graph_delta": {"nodes_added": 0, "edges_added": 0},
      "beliefs_before": [],
      "beliefs_after": [],
      "progress": {"U": 0.0, "Delta": 0.0, "Gamma": 0.0, "IG": 0.0},
      "verification": {"candidate_scores": {}, "node_scores": {}, "failures": []},
      "reward_components": {},
      "reward": 0.0,
      "cost": 0.0,
      "remaining_budget": 0.0
    }
  ],
  "termination_reason": "str",
  "final_supporting_subgraph": {},
  "provenance_explanation": {},
  "runtime": 0.0,
  "tokens": 0,
  "model_calls": 0,
  "seed": 42,
  "config_hash": "str"
}
```

---

## 18. Final Deliverables

- [ ] Complete repository with README and environment file
- [ ] Dataset preparation scripts and data-integrity report
- [ ] Frozen-backbone baseline results
- [ ] Full AMGoT-VQA implementation (all stages A through O)
- [ ] Trained RL controller checkpoints and training curves
- [ ] Per-question JSONL traces for every evaluated split
- [ ] Full ablation table (10 ablations) and sensitivity analysis
- [ ] Efficiency **and** faithfulness tables — not accuracy only
- [ ] At least one successful self-correction visualization and one failure case
- [ ] Automatic scripts that regenerate every paper table/figure from saved traces
- [ ] Short implementation report documenting all choices not fixed by the methodology

---

## 19. Completion Criterion

The implementation is ready for article-level experimentation **only when**:

1. Every proposed contribution has a controlled baseline/ablation
2. Every equation has a corresponding tested code path
3. The verifier demonstrably changes subsequent reasoning through the state
4. The GoT demonstrably changes candidate beliefs
5. Learned stopping is measurable against fixed-round reasoning
6. All results are reproducible from saved configurations and traces

---

## 20. Setup & Usage

### Prerequisites
- Python 3.10+
- CUDA-capable GPU (16GB+ VRAM recommended for BLIP-2 8-bit)
- Kaggle environment or local machine with HuggingFace access

### Installation
```bash
git clone https://github.com/umanggkhhatri/VQA.git
cd VQA
pip install -r requirements.txt
```

### Configuration
```bash
# Copy and edit the default config
cp configs/default.yaml configs/my_experiment.yaml
# Edit model paths, API keys, hyperparameters
```

### Running
```bash
# Phase 1: Run Foundation unit tests (31 tests)
pytest tests/test_phase1.py -v

# Phase 2: Frozen baseline
python scripts/run_baseline.py --config configs/default.yaml

# Run complete test suite (171 tests across Phases 1 through 7)
./run_tests.sh all
# or
python scripts/run_all_tests.py

# Run Phase 7 specific tests (28 unit and integration tests)
./run_tests.sh 7

# Phase 7: Train RL controller CLI
python -m amgot_vqa.controller.train_controller --config configs/ppo.yaml --episodes 50 --out-dir results/checkpoints/phase7
# or via root wrapper:
python controller/train_controller.py --episodes 50

# Phase 8: Full evaluation (all 4 datasets, heuristic policy)
python scripts/run_eval.py --device cuda:0 --policy heuristic --max-samples 50

# Phase 8: Full evaluation with trained PPO controller
python scripts/run_eval.py --device cuda:0 --policy ppo --checkpoint results/checkpoints/checkpoint_best.pt

# Phase 8: Ablations (all 10 ablation studies)
python scripts/run_ablations.py --device cuda:0 --max-samples 20

# Phase 8: Generate paper tables and figures from traces
python scripts/generate_tables.py --traces results/eval/traces --training-curves results/checkpoints/training_curves.json

# Phase 8: Self-correction visualization
python scripts/visualize_self_correction.py --traces results/eval/traces

# Phase 8: Real GPU integration test (no mocks, 7 samples x 4 datasets + PPO)
python tests/test_real_gpu_integration.py --device cuda:0

# PARAM-Rudra cluster: submit real GPU test
bash run_on_cluster.sh real_test
```

---

*Source basis: supplied AMGoT-VQA manuscript + SIRI base paper (IEEE TMM 2026). Engineering recommendations are explicitly implementation choices where the manuscript leaves concrete models/hyperparameters unspecified.*
