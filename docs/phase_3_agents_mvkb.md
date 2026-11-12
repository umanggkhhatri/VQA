# Phase 3: Specialist Agent Team, Evidence Grounding & Multi-View Knowledge Base

## 1. Overview & Architectural Role

Phase 3 implements the active perception and evidence acquisition layer of **AMGoT-VQA**, bridging frozen model backbones (Phase 2) and the Graph-of-Thought deliberation structure (Phase 4).

```mermaid
flowchart TD
    subgraph StageA ["Stage A: Multimodal Initialization (pipeline/initialize.py)"]
        Input["Sample (Image I, Question Q, Choices Y)"] --> CandGen["Candidate Belief Formation (p0 = Softmax(s/τ))"]
        CandGen --> InitState["InitialState (Y, p0, U0, Δ0, G0)"]
    end

    subgraph Agents ["Stage C: 6 Specialized Agents (agents/specialized.py)"]
        A_vis["A_vis: Visual Perception (Colors, Shapes, Textures)"]
        A_spa["A_spa: Spatial Relationships (Layout, Directions)"]
        A_cnt["A_cnt: Counting & Enumeration"]
        A_sem["A_sem: Semantics & Affordances"]
        A_com["A_com: Commonsense & World Knowledge"]
        A_log["A_log: Logical Composition & Elimination"]
    end

    subgraph Grounding ["Stage E: Evidence Grounding Pipeline (pipeline/grounding.py)"]
        F_issue["f_issue: Formulate Target Sub-Issue"]
        F_ground["f_ground: Ground Region in Image (GroundedRegion)"]
        F_select["f_select: Filter Impacted Candidates (Y_affected)"]
        F_sup["f_sup: Score Local Support (φ ∈ [0, 1])"]
    end

    subgraph Memory ["Stage E: Multi-View Knowledge Base (memory/mvkb.py)"]
        MVKB["MVKB (Persistent Storage)"]
        KT["KnowledgeTuple Records (Round, Issue, Agent, Evidence, Candidate, Support)"]
    end

    InitState --> F_issue
    F_issue --> Agents
    Agents -->|Structured Evidence| F_ground
    F_ground --> F_select
    F_select --> F_sup
    F_sup --> KT
    KT --> MVKB
```

---

## 2. Module Specifications

### 2.1 Stage A Initialization (`pipeline/initialize.py`)
- **Multiple-Choice Mode**: Preserves input choices strictly as $Y = [c_1, \dots, c_m]$; queries VLM for choice scores; never regenerates choices.
- **Open-Ended Mode**: Queries VLM beam search to generate top-$K$ candidates ($K=5$ default); normalizes strings with `normalize_answer`; deduplicates while merging confidence.
- **Stable Probability & Uncertainty**:
  - $p_0 = \text{Softmax}(s / \tau)$ with temperature clipping ($\tau \ge 1e-4$) and max-logit subtraction.
  - Normalized Shannon entropy: $U_0 = -\sum \frac{p_0 \log(p_0 + \epsilon)}{\log(\max(K, 2))} \in [0, 1]$.
  - Top-2 Margin: $\Delta_0 = p_0(c_{(1)}) - p_0(c_{(2)}) \in [0, 1]$.
  - Returns `InitialState(candidates, p0, U0, Delta0, G0)`.

### 2.2 The 6 Specialized Reasoning Agents (`agents/specialized.py` & `agents/prompts.py`)
- **Role-Conditioned Execution**: Role prompts over shared frozen backbones (`VLMClient` and `LLMClient`).
- **Strict Fact Separation**:
  - Visual capabilities ($A_{vis}, A_{spa}, A_{cnt}, A_{sem}$): `fact_type = "observed_visual"`, populating `observed_visual_facts`.
  - Inferential capabilities ($A_{com}, A_{log}$): `fact_type = "inferred_commonsense"`, populating `inferred_commonsense_facts`.
- **Fault-Tolerant Parsing**: `extract_json_or_fallback` parses markdown blocks (````json ... ````), raw JSON, or unstructured text with regex fallbacks; never throws parsing exceptions.

### 2.3 Evidence Grounding Pipeline (`pipeline/grounding.py`)
- `f_issue`: Formulates the precise investigation sub-issue distinguishing candidate hypotheses.
- `f_ground`: Pinpoints coordinates/descriptions in image into `GroundedRegion`, safely handling text-only cases.
- `f_select`: Determines the affected candidate subset $Y_{affected} \subseteq Y$.
- `f_sup`: Evaluates local support score $\phi \in [0.0, 1.0]$ ($\phi > 0.5$ support, $\phi = 0.5$ neutral, $\phi < 0.5$ contradiction), clamped and guaranteed non-NaN.

### 2.4 Multi-View Knowledge Base (`memory/mvkb.py`)
- Persistent repository storing all `KnowledgeTuple` units across rounds.
- Query interfaces: `query_by_candidate`, `query_by_round`, `query_by_agent`, `get_all`.
- Candidate summary: Aggregates mean/min/max $\phi$, supporting claims, and contradicting claims.
- Full serialization via `to_dict()` and `from_dict()`.

---

## 3. Test Suite Reference

All Phase 3 modules are verified through 21 automated tests:
```bash
# Run Phase 3 Unit Tests (18 tests)
pytest tests/test_phase3_unit.py -v

# Run Phase 3 End-to-End Integration Tests (3 tests)
pytest tests/test_phase3_integration.py -v -s
```
Total project test suite: **82 passed** across Phase 1, Phase 2, and Phase 3.

