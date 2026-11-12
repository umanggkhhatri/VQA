# Phase 5: Cross-Modal Faithfulness Verifier & Persistent Failure Memory

## 1. Overview & Architectural Role

Phase 5 implements the closed-loop visual faithfulness verification and self-correction engine of **AMGoT-VQA**. In visual question answering, multi-agent reasoning often suffers from visual hallucination—generating linguistically convincing arguments that are unsupported or contradicted by the image.

Phase 5 solves this through two coordinated mechanisms:
1. **Stage J: Cross-Modal Faithfulness Verification** (`verifier/cross_modal.py` and `verifier/faithfulness.py`): Systematically evaluates visual support $V_u$, visual contradiction $C_u$, and node faithfulness $F_u$ across reasoning structures, fusing path grounding and relational reliability into candidate faithfulness $F_i$.
2. **Stage K: Persistent Failure Memory ($F_{\text{mem}}$)** (`memory/failure_memory.py`): Stores only undesirable reasoning (redundant issues $\chi = 0$ or verifier-detected failures $F_u < \tau_f$) to guide controller state representation and prevent repetitive reasoning mistakes.

```mermaid
flowchart TD
    subgraph Inputs ["Input Deliberation State"]
        Image["Multimodal Image I (or None for text-only)"]
        Candidates["Candidate Hypotheses Y"]
        GoT["Graph-of-Thought G_t (Nodes u, Edges e, Reliabilities phi_tilde)"]
    end

    subgraph StageJ ["Stage J: Cross-Modal Verification (verifier/)"]
        V_judge["CrossModalVisualJudge: Compute Visual Support V_u & Contradiction C_u"]
        F_node["Compute Node Faithfulness: F_u = clip(V_u - lambda_c * C_u, 0, 1)"]
        Fail_Detect{"F_u < tau_f?"}
        Fail_Desc["Emit Structured Failure Descriptor: {node_id, candidate, failure_type, V_u, C_u, F_u}"]
        Path_Extract["Extract Dominant Supporting Path P_i from G_t"]
        Fuse_Faith["Fuse Candidate Faithfulness F_i (Answer Cons. + Path Grounding + Relational Rel.)"]
        Safe_Fallback["Empty Path Fallback: F_i = c_i (No div-by-zero)"]
    end

    subgraph StageK ["Stage K: Failure Memory (memory/failure_memory.py)"]
        Gate_Check{"chi == 0 OR len(failures) > 0?"}
        Record_Fail["Append FailureRecord(action, issue, D, chi, descriptors)"]
        No_Record["Action Faithful & Novel: Failure Memory Unchanged"]
    end

    GoT --> V_judge
    Image --> V_judge
    V_judge --> F_node
    F_node --> Fail_Detect
    Fail_Detect -->|Yes (Hallucination)| Fail_Desc
    Fail_Detect -->|No| Fuse_Faith
    GoT --> Path_Extract
    Path_Extract -->|Path Exists| Fuse_Faith
    Path_Extract -->|No Path| Safe_Fallback
    Fail_Desc --> Gate_Check
    Gate_Check -->|True| Record_Fail
    Gate_Check -->|False (chi=1, no failures)| No_Record
```

---

## 2. Mathematical Formulations

### 2.1 Visual Support $V_u$ and Visual Contradiction $C_u$
For each reasoning node $u \in \mathcal{V}_t$ with evidence claim $e_u$:
- **Visual Support $V_u \in [0.0, 1.0]$:** Measures the degree to which image pixels confirm the visual claim:
  $$V_u = P(\text{image confirms } e_u \mid I)$$
- **Visual Contradiction $C_u \in [0.0, 1.0]$:** Measures the degree to which image pixels actively refute or contradict the claim:
  $$C_u = P(\text{image refutes } e_u \mid I)$$
- **Text-Only Invariant (Rule 11 / §15 Case 11):** For text-only samples (e.g. MATH benchmark where $I = \text{None}$), visual verification sets `is_visual = False`, $V_u = 0.5, C_u = 0.0$, guaranteeing **no visual pixels or hallucinations are fabricated**.

---

### 2.2 Node Faithfulness $F_u$ and Failure Detection
Node faithfulness penalizes visual contradiction using contradiction penalty weight $\lambda_c$ (default $1.0$):
$$F_u = \text{clip}(V_u - \lambda_c \cdot C_u, 0.0, 1.0)$$
- **Failure Condition:** If $F_u < \tau_f$ (default $\tau_f = 0.5$), the node is flagged as unfaithful reasoning.
- **Failure Classification:**
  $$\text{failure\_type} = \begin{cases} \text{"visual\_contradiction"} & \text{if } C_u \ge 0.5 \\ \text{"unsupported\_visual"} & \text{if } C_u < 0.5 \end{cases}$$
- Emits structured descriptor:
  $$\xi_u = \{\text{node\_id}: u, \text{candidate}: c_i, \text{failure\_type}, V_u, C_u, F_u, \text{claim}, \text{action}, \text{round}\}$$

---

### 2.3 Candidate Faithfulness Fusion $F_i$
For each candidate $c_i \in Y$, dominant supporting path $P_i$ is extracted from $G_t$:
- **Safe Answer-Level Fallback (§15 Case 8):** If candidate $c_i$ has no supporting path in $G_t$ ($|P_i| = 0$):
  $$F_i = c_i$$
  where $c_i \in [0, 1]$ is direct answer-level consistency with question and context. Avoids division-by-zero.
- **Path-Grounded Fusion:** If supporting path $P_i$ exists:
  $$\bar{F}_{P_i} = \frac{1}{|P_i|} \sum_{u \in P_i} F_u \quad (\text{Path Grounding})$$
  $$\bar{\tilde{\phi}}_{P_i} = \frac{1}{|P_i|} \sum_{u \in P_i} \tilde{\phi}_u \quad (\text{Relational Reliability})$$
  $$F_i = \text{clip}\left(\alpha_{\text{ans}} c_i + \alpha_{\text{ground}} \bar{F}_{P_i} + \alpha_{\text{rel}} \bar{\tilde{\phi}}_{P_i}, 0.0, 1.0\right)$$
  Normalized weights: $\alpha_{\text{ans}} + \alpha_{\text{ground}} + \alpha_{\text{rel}} = 1.0$.

---

### 2.4 Persistent Failure Memory Selective Update Invariant (§15 Case 9)
Failure memory $F_{\text{mem}}$ stores **only undesirable reasoning**, distinct from MVKB which stores complete history:
$$\zeta = (\text{action}, \text{issue}, D, \chi, \text{current\_failures})$$
$$\text{Update Invariant: } F_{\text{mem}} \leftarrow F_{\text{mem}} \cup \{\zeta\} \iff (\chi = 0 \;\lor\; |\text{current\_failures}| > 0)$$
- If an action is novel ($\chi = 1$) and verified without failure ($|\text{current\_failures}| = 0$), $F_{\text{mem}}$ is **unchanged**.

---

## 3. Module Reference

### 3.1 `verifier/cross_modal.py` (`src/amgot_vqa/verifier/cross_modal.py`)
- **Class:** `CrossModalVisualJudge(vlm_client=None, llm_client=None)`
- **Dataclass:** `VisualJudgement(node_id, claim, visual_support, visual_contradiction, is_visual, reasoning)`
- **Key Methods:**
  - `judge_node(node, image, question) -> VisualJudgement`: Evaluates $V_u, C_u$ with strict text-only protection.
  - `judge_nodes(nodes, image, question) -> Dict[str, VisualJudgement]`: Batch node evaluation.
  - `compute_answer_consistency(candidate, question, image, choices) -> float`: Evaluates candidate answer consistency $c_i \in [0, 1]$.

### 3.2 `verifier/faithfulness.py` (`src/amgot_vqa/verifier/faithfulness.py`)
- **Class:** `FaithfulnessEvaluator(tau_f=0.5, lambda_c=1.0, alpha_ground=0.5, alpha_rel=0.3, alpha_ans=0.2, visual_judge=None)`
- **Dataclass:** `FaithfulnessResult(verification, node_faithfulness, candidate_faithfulness, supporting_paths, failures)`
- **Key Methods:**
  - `compute_node_faithfulness(V_u, C_u, lambda_c=1.0) -> float`: Evaluates $F_u = \text{clip}(V_u - \lambda_c \cdot C_u, 0, 1)$.
  - `verify_round(graph, candidates, image, question, choices) -> FaithfulnessResult`: Full Stage J verification returning structured `Verification` dataclass.

### 3.3 `memory/failure_memory.py` (`src/amgot_vqa/memory/failure_memory.py`)
- **Class:** `FailureMemory()`
- **Key Methods:**
  - `maybe_record(action, issue, novelty_distance, chi, failures) -> Optional[FailureRecord]`: Enforces selective update invariant.
  - `add_record(record) -> bool`: Direct admission check.
  - `get_records() / get_recent_failures(k) -> List[FailureRecord]`
  - `summary() -> Dict[str, Any]`: Diagnostic failure metrics (redundancy count, verifier failure count).
  - `to_dict() / from_dict(data) -> FailureMemory`: Serialization round-trip.

---

## 4. Test Suite Reference

Phase 5 introduces 17 automated tests verifying module correctness and cross-phase dataflow:

| Test File | Description | Test Count |
|---|---|:---:|
| [`tests/test_verifier.py`](file:///Users/shivangkarthikey/Desktop/Projects/BTP2/tests/test_verifier.py) | Unit tests: $V_u, C_u$ bounds, text-only safety (MATH), contradiction detection, $F_u$ clipping, failure descriptors, empty-path fallback, selective memory update | **15 tests** |
| [`tests/test_integration_phase5.py`](file:///Users/shivangkarthikey/Desktop/Projects/BTP2/tests/test_integration_phase5.py) | Full cross-phase integration: Sample $\to$ Stage A $\to$ Agents $\to$ Grounding $\to$ Gate $\to$ GoT $\to$ Propagation $\to$ Verifier $\to$ Failure Memory | **2 tests** |

### Test Execution Commands
```bash
# Run Phase 5 Unit Tests (15 tests)
PYTHONPATH=.:src pytest tests/test_verifier.py -v

# Run Phase 5 Integration Tests (2 tests)
PYTHONPATH=.:src pytest tests/test_integration_phase5.py -v

# Run Complete Repository Test Suite (118 tests)
./run_tests.sh all
```
**Total Repository Status:** 118 passed in ~1.3s with zero regressions.

