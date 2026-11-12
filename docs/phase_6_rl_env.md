# Phase 6: RL Environment, State Observation, Action Space, and Terminal Decision

## 1. Overview & Architectural Role

Phase 6 implements the complete visual deliberation environment (**AMGoTEnv**), formalizing multi-agent reasoning as a sequential decision process (MDP) suitable for Reinforcement Learning (PPO) and heuristic controllers.

In **AMGoT-VQA**, deliberation is framed as an active hypothesis refinement game:
1. **Stage B: Factorized Action Space & Dynamic Masking** (`controller/action_space.py`): Hierarchical operations $a_t = (o_t, z_t)$ with dynamic operation-conditioned action masking enforcing budget limits and graph validity invariants ($t=0$ empty graph masking).
2. **Stage D & I: Deliberation Progress Indicators** (`controller/progress.py`): Quantitative tracking of candidate entropy $U_t$, top-2 candidate margin $\Delta_t$, total variation belief shift $\Gamma_t$, information gain $IG_t$, and issue novelty $(D_t, \chi_t)$.
3. **Stage L: Fixed-Dimensional State Observation Encoder** (`controller/state_encoder.py`): Synthesizes multimodal question features, candidate beliefs, progress indicators, graph topology readouts, verification faithfulness, failure memory diagnostics, and remaining budget into a strict $s_t \in \mathbb{R}^{128}$ float vector.
4. **Stage C: Reasoning Step Dispatcher** (`pipeline/reasoning_step.py`): Dispatches controller actions (`Invoke`, `Expand`, `Compare`, `Revise`, `Verify`, `Stop`) to capability-specialized agents or graph operators.
5. **Stage M: Faithfulness-Aware Terminal Decision** (`pipeline/terminal.py`): Fuses accumulated candidate beliefs with cross-modal faithfulness scores in log-space:
   $$y^* = \operatorname{argmax}_{i} \left[ \log(p_{T,i} + \epsilon) + \eta \log(F_i + \epsilon) \right]$$
6. **Stage N: Provenance-Grounded Explanation Generator** (`pipeline/provenance.py`): Extracts dominant supporting subgraphs and synthesizes transparent JSON and natural language explanations satisfying §17 trace specifications.
7. **Gymnasium-Compatible Deliberation Environment** (`env/amgot_env.py`): Manages the full deliberation loop with multi-component dense reward decomposition, budget tracking, and termination detection.

```mermaid
flowchart TD
    subgraph EnvCycle ["AMGoTEnv Deliberation Episode Loop"]
        Reset["env.reset(sample) -> (s_0, info_0)"]
        Mask["Dynamic Action Masking (ActionSpaceManager)"]
        Step["env.step(action_idx)"]
        Dispatch["ReasoningStepDispatcher: Invoke / Expand / Compare / Revise / Verify / Stop"]
        Ground["Grounding & Novelty Gate (f_issue, f_ground, f_select, f_sup, D, chi)"]
        GoTUpdate["GoT Dynamic Graph Update & Edge Wiring"]
        Propagate["Signed Relational Propagation: Refine Beliefs p_{t+1}"]
        Verify["Cross-Modal Verifier: V_u, C_u, F_u, F_i"]
        FailMem["Failure Memory Selective Update (F_mem)"]
        Progress["Compute Progress Indicators: U, Delta, Gamma, IG"]
        Encode["StateEncoder: Assemble Fixed-Dim s_{t+1} in R^128"]
        Reward["Compute Dense Multi-Component Reward r_t"]
        TermCheck{"Budget <= 0 OR t >= T_max OR Stop?"}
    end

    subgraph TerminalStage ["Terminal Artifacts (Stage M & N)"]
        LogFuse["Stage M: Log-Space Belief-Faithfulness Fusion y*"]
        ProvGen["Stage N: Dominant Supporting Path Extraction & Provenance"]
    end

    Reset --> Mask
    Mask --> Step
    Step --> Dispatch
    Dispatch --> Ground
    Ground --> GoTUpdate
    GoTUpdate --> Propagate
    Propagate --> Verify
    Verify --> FailMem
    FailMem --> Progress
    Progress --> Encode
    Encode --> Reward
    Reward --> TermCheck
    TermCheck -->|Continue| Mask
    TermCheck -->|Terminate| LogFuse
    LogFuse --> ProvGen
```

---

## 2. Mathematical Formulations

### 2.1 Deliberation Progress Indicators (Stage D & I)

Given candidate beliefs $p_t = [p_{t,1}, \dots, p_{t,K}]$ over $K$ candidate answers at round $t$:

1. **Normalized Candidate Entropy $U_t \in [0.0, 1.0]$:**
   $$U_t = \frac{-\sum_{i=1}^K p_{t,i} \log(p_{t,i} + \epsilon)}{\log(K)}$$
   $U_t = 1.0$ indicates maximal uncertainty (uniform belief); $U_t = 0.0$ indicates absolute certainty.

2. **Top-2 Candidate Margin $\Delta_t \in [0.0, 1.0]$:**
   $$\Delta_t = p_{t,(1)} - p_{t,(2)}$$
   where $p_{t,(1)}$ and $p_{t,(2)}$ are the highest and second-highest candidate probabilities.

3. **Belief Shift / Total Variation Distance $\Gamma_t \in [0.0, 1.0]$:**
   $$\Gamma_t = \frac{1}{2} \| p_t - p_{t-1} \|_1 = \frac{1}{2} \sum_{i=1}^K |p_{t,i} - p_{t-1,i}|$$

4. **Information Gain $IG_t \in [-1.0, 1.0]$:**
   $$IG_t = U_{t-1} - U_t$$
   Positive $IG_t$ signifies reduced ambiguity about the correct hypothesis.

---

### 2.2 Fixed-Dimensional State Observation Vector $s_t \in \mathbb{R}^{128}$ (Stage L)

To support fixed-size input RL policy networks (e.g., PPO Actor-Critic) over variable-sized multimodal graphs and memory structures, `StateEncoder` concatenates 7 normalized subvectors into a strict 128-dimensional float32 vector:

$$s_t = \left[ v_{\text{multi}}, \; p_t, \; \text{progress}_t, \; g_{\text{got}}, \; f_{\text{faith}}, \; f_{\text{fail}}, \; \frac{B_t}{B_0} \right] \in \mathbb{R}^{128}$$

| Slice | Dimension | Subvector | Description |
|---|:---:|---|---|
| `[0:64]` | 64 | $v_{\text{multi}}$ | Dense text embedding of question and context (MiniLM projection) |
| `[64:69]` | 5 | $p_t$ | Top candidate probability beliefs (zero-padded up to fixed $K=5$) |
| `[69:75]` | 6 | $\text{progress}_t$ | Progress vector: $[U_t, \Delta_t, \Gamma_t, IG_t, D_t, \chi_t]$ |
| `[75:91]` | 16 | $g_{\text{got}}$ | Graph topology summary: node count fraction, edge count fraction, mean/min/max reliability, relation fractions (`SUP`, `CON`, `REF`), average node degree |
| `[91:99]` | 8 | $f_{\text{faith}}$ | Answer consistency, top candidate faithfulness scores, mean faithfulness, min faithfulness |
| `[99:107]` | 8 | $f_{\text{fail}}$ | Failure memory diagnostics: record count, redundancy count, verifier failure count, descriptor count, active failure flag, contradiction indicator |
| `[107]` | 1 | $B_t / B_0$ | Normalized remaining compute budget fraction in $[0.0, 1.0]$ |
| `[108:128]` | 20 | $\mathbf{0}$ | Zero padding to guarantee fixed 128-dimensional output |

**Invariants Enforced:**
- Empty GoT (round $t=0$) safely encodes with clean zeros (no division-by-zero).
- Empty failure memory safely encodes with clean zeros.
- Text-only samples (e.g., MATH benchmark) encode without fabricating visual scores.
- Output array is sanitized via `np.nan_to_num` ensuring strictly finite values in $[-1.0, 1.0]$.

---

### 2.3 Factorized Action Space & Dynamic Masking (Stage B)

The reasoning action space is factorized as $a_t = (o_t, z_t)$:
- $o_t \in \{\text{Invoke}, \text{Expand}, \text{Compare}, \text{Revise}, \text{Verify}, \text{Stop}\}$
- $z_t$ is the operation-conditioned target.

Standard discrete index mapping ($N=10$ nodes, $M=10$ candidate pairs):
- `[0:6]`: `Invoke(A_agent)` for $A \in \{A_{\text{vis}}, A_{\text{spa}}, A_{\text{cnt}}, A_{\text{sem}}, A_{\text{com}}, A_{\text{log}}\}$ (Cost: $0.10$)
- `[6:16]`: `Expand(u_i)` for existing nodes $u_i \in \mathcal{V}_t$ (Cost: $0.05$)
- `[16:26]`: `Compare(c_i, c_j)` for candidate hypothesis pairs (Cost: $0.05$)
- `[26:36]`: `Revise(u_i)` for existing nodes $u_i \in \mathcal{V}_t$ (Cost: $0.05$)
- `[36:46]`: `Verify(u_i)` for existing nodes $u_i \in \mathcal{V}_t$ (Cost: $0.05$)
- `[46]`: `Stop()` terminal action (Cost: $0.00$)
- **Total Discrete Actions:** 47

#### Action Masking Invariants (§15 / Stage B Rules):
1. **$t=0$ Invariant (Empty Graph):** At round $t=0$, `Expand`, `Compare`, `Revise`, and `Verify` are strictly masked to $0$. Only `Invoke` (6 agents) and `Stop` are active.
2. **Active Node Invariant:** Target node actions ($u_i$) are only valid if $i < |\mathcal{V}_t|$.
3. **Affordability Invariant:** Any action with $\text{cost}(a) > B_t$ is masked out.
4. **Budget Exhaustion Invariant:** If $B_t \le 0$ or $t \ge T_{\max}$, all reasoning actions are masked out and **only `Stop` is valid**.
5. **Non-Empty Mask Invariant:** The valid action mask is mathematically guaranteed to never be all zeros under any condition.

---

### 2.4 Dense Multi-Component Reward Engine

To train an RL controller that balances accuracy, efficiency, and visual faithfulness, the reward $r_t$ decomposes into explicit, logged components:

$$r_t = \lambda_{\text{ig}} \cdot \text{clip}(IG_t, -1, 1) + \lambda_f \cdot \bar{F}_t - \text{cost}(a_t) - \rho_{\text{red}} \cdot \mathbb{I}(\chi_t = 0) - \rho_{\text{fail}} \cdot \mathbb{I}(|\mathcal{F}_t| > 0) + r_{\text{terminal}}$$

| Component | Weight | Mathematical Role |
|---|:---:|---|
| Information Gain | $\lambda_{\text{ig}} = 1.0$ | Rewards actions that reduce candidate entropy and clarify beliefs |
| Mean Faithfulness | $\lambda_f = 1.0$ | Rewards actions that enhance visual grounding and evidence faithfulness |
| Action Cost Penalty | $-1.0 \times \text{cost}$ | Penalizes compute expenditure ($0.10$ for Invoke, $0.05$ for graph operations) |
| Redundancy Penalty | $\rho_{\text{red}} = 0.20$ | Penalizes admitted issues rejected by Novelty Admission Gate ($\chi = 0$) |
| Verifier Failure Penalty | $\rho_{\text{fail}} = 0.30$ | Penalizes hallucinated or contradicted claims detected by Verifier |
| Terminal Task Score | $1.0$ (at termination) | Official benchmark accuracy score ($1.0$ exact match, or soft VQA score) |

Every component is individually logged in `info["reward_components"]` on every step.

---

### 2.5 Stage M: Log-Space Belief-Faithfulness Fusion

At episode termination (explicit `Stop`, budget exhaustion, or max rounds), the final prediction $y^*$ is determined by log-space fusion:

$$y^* = \operatorname{argmax}_{i} \left[ \log(p_{T,i} + \epsilon) + \eta \log(F_i + \epsilon) \right]$$

- $p_{T,i}$: Final relational propagation belief for candidate $i$.
- $F_i$: Systematic cross-modal candidate faithfulness from Stage J.
- $\eta \in [0.0, 1.0]$: Faithfulness fusion trade-off parameter (default $\eta = 0.5$).
- $\epsilon = 10^{-8}$: Numerical stability constant preventing underflow.
- Output text is deterministically normalized using `normalize_answer(y*)`.

---

### 2.6 Stage N: Provenance-Grounded Explanation

Generates a structured `ProvenanceExplanation` containing:
1. **Dominant Supporting Path Subgraph:** Supporting nodes and signed relational edges connecting evidence to $y^*$.
2. **Action and Issue Trajectory:** History of dispatched operations and formulated questions.
3. **Cross-Modal Faithfulness Scores:** $F_u$ and $F_i$ for all involved nodes.
4. **Encountered Failures:** Filtered records from persistent failure memory.
5. **Human-Readable Explanation:** Natural language synthesis detailing the supporting visual observations and consensus confidence.
6. Full validation against **§17 JSONL Trace Schema** via `validate_trace_dict`.

---

## 3. Module Reference

| Module | Location | Purpose |
|---|---|---|
| `action_space.py` | `controller/` & `src/amgot_vqa/controller/` | Action space discrete catalog, cost table, and dynamic action masking. |
| `progress.py` | `controller/` & `src/amgot_vqa/controller/` | Progress state dataclass, candidate entropy, margin, belief shift, and IG. |
| `state_encoder.py` | `controller/` & `src/amgot_vqa/controller/` | 128-D fixed observation vector assembler and typed `ControllerState`. |
| `reasoning_step.py` | `pipeline/` & `src/amgot_vqa/pipeline/` | Reasoning operation dispatcher (Invoke, Expand, Compare, Revise, Verify, Stop). |
| `terminal.py` | `pipeline/` & `src/amgot_vqa/pipeline/` | Stage M log-space belief-faithfulness fusion and answer normalization. |
| `provenance.py` | `pipeline/` & `src/amgot_vqa/pipeline/` | Stage N provenance subgraph extraction and §17 explanation generator. |
| `amgot_env.py` | `env/` & `src/amgot_vqa/env/` | Gymnasium deliberation environment (`reset`, `step`, dense reward engine). |

---

## 4. Verification & Unit Testing

The Phase 6 test suite adds 25 new tests, expanding the project test suite from 118 to 143 tests with 100% pass rate:

1. **`tests/test_action_mask.py` (10 unit tests):**
   - Operation types and cost table bounds.
   - Discrete catalog indexing and round-trip retrieval.
   - Strict $t=0$ masking invariant (only Invoke and Stop active).
   - Dynamic unmasking of node actions as GoT graph expands.
   - Budget-dependent masking and budget exhaustion handling.
   - Non-empty mask guarantee under all boundary conditions.

2. **`tests/test_state_encoder.py` (7 unit tests):**
   - Normalized entropy $U$, margin $\Delta$, and belief shift $\Gamma$.
   - Fixed observation dimensionality ($128$-D float32).
   - Zero-padded initial state safety (no NaNs, no Infs).
   - Populated graph, relations, and failure memory encoding.

3. **`tests/test_env_smoke.py` (6 unit tests):**
   - `AMGoTEnv.reset()` and initial observation/mask verification.
   - Random-valid policy execution over 10 independent episodes.
   - Monotonic non-negative budget tracking and valid termination reasons.
   - Heuristic sequential deliberation policy (`Invoke` $\to$ `Expand` $\to$ `Verify` $\to$ `Stop`).
   - Text-only sample processing without visual fabrication errors.

4. **`tests/test_integration_phase6.py` (2 integration tests):**
   - Dual-import parity between `amgot_vqa.*` and root convenience modules.
   - Complete multi-round closed-loop deliberation (Phase 1 through Phase 6) with §17 schema validation via `validate_trace_dict`.

