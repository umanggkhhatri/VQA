# Phase 4: Graph-of-Thought, Novelty Gate & Relational Propagation

## 1. Overview & Architectural Role

Phase 4 implements the structured relational deliberation engine of **AMGoT-VQA**. It ingests grounded evidence from Phase 3, filters redundant or off-topic reasoning via the **Novelty Admission Gate**, organizes validated evidence into a dynamic **Graph-of-Thought** ($G_t = (\mathcal{V}_t, \mathcal{E}_t)$), classifies relational dependencies between reasoning steps, and executes **Logit-Space Signed Relational Propagation** to refine candidate beliefs and extract dominant supporting subgraphs.

```mermaid
flowchart TD
    subgraph EvidenceIn ["Phase 3: Grounded Evidence"]
        KT["KnowledgeTuple (Round t, Issue R_new, Agent A, Claim, Support φ)"]
    end

    subgraph Gate ["Stage F: Novelty Admission Gate (memory/novelty.py)"]
        D_calc["Compute Distance: D = 1 - max_r cos(e(r), e(R_new))"]
        Rel_calc["Compute Relevance: cos(e(q), e(R_new))"]
        Decision{"D >= τ_novel & Rel >= τ_rel"}
        MVKB_Store["Always Store in MVKB"]
        Drop["Reject from GoT (χ = 0)"]
    end

    subgraph GoT ["Stage D: Graph-of-Thought (got/graph.py)"]
        AddNode["Admit GoTNode (u, Candidate, Issue, Agent, Evidence, φ_0)"]
        RelEst["Relation Estimator: Predict SUP, CON, REF, IND"]
        AddEdge["Add Typed GoTEdge (u -> v, type, signed weight w_uv)"]
    end

    subgraph Propagation ["Belief Refinement (got/propagation.py)"]
        LogitProp["Message Passing: M_u = Σ w_vu logit(φ_v) / Σ |w_vu|"]
        RelUpdated["Updated Reliabilities: φ_tilde_u = σ(logit(φ_u) + M_u)"]
        BeliefUpdate["Logit Refinement: z_{t+1} = z_t + Δz, p_{t+1} = Softmax(z_{t+1}/τ)"]
    end

    subgraph Extraction ["Provenance Subgraph (got/path_selector.py)"]
        Subgraphs["Candidate Subgraphs G_i"]
        DominantPath["Extract Dominant Supporting Path P_i"]
    end

    KT --> D_calc
    D_calc --> Rel_calc
    Rel_calc --> Decision
    Decision -->|Rejected| Drop
    Decision -->|Admitted (χ = 1)| AddNode
    Decision --> MVKB_Store
    AddNode --> RelEst
    RelEst --> AddEdge
    AddEdge --> LogitProp
    LogitProp --> RelUpdated
    RelUpdated --> BeliefUpdate
    BeliefUpdate --> Subgraphs
    Subgraphs --> DominantPath
```

---

## 2. Mathematical Formulations

### 2.1 Stage F: Novelty Admission Gate
To prevent duplicate reasoning cycles and drifting off-topic, an incoming issue $R_{\text{new}}$ is evaluated against historical issue memory $R_t = [r_1, \dots, r_t]$ and the sample question $q$:
- **Novelty Distance:**
  $$D(R_t, R_{\text{new}}) = 1 - \max_{r \in R_t} \cos(e(r), e(R_{\text{new}})) \in [0, 2]$$
  *(At $t=0$ where $R_0 = \emptyset$, $D = 1.0$ by definition).*
- **Semantic Relevance:**
  $$\text{Relevance} = \cos(e(q), e(R_{\text{new}})) \in [-1, 1]$$
- **Admission Decision:**
  $$\chi = \mathbb{I}[D(R_t, R_{\text{new}}) \ge \tau_{\text{novel}} \;\land\; \cos(e(q), e(R_{\text{new}})) \ge \tau_{\text{rel}}]$$
  Default thresholds: $\tau_{\text{novel}} = 0.15$, $\tau_{\text{rel}} = 0.30$.
- **Memory Invariant:** All extracted clues are persisted to `MVKB`, but only admitted clues ($\chi = 1$) enter the Graph-of-Thought $G_t$. Admitted issues are appended to $R_{t+1}$.

---

### 2.2 Relational Dependency Estimation
For every newly admitted node $u \in \mathcal{V}_t$ linked to candidate $c_i$, existing nodes $v \in \mathcal{V}_t$ for the same candidate (and optionally related cross-candidate nodes up to `max_comparisons = 5`) are evaluated by `RelationEstimator`:
- **Relation Classes:**
  $$\mathcal{R} = \{\text{SUP} \text{ (Support)}, \text{CON} \text{ (Contradiction)}, \text{REF} \text{ (Refinement)}, \text{IND} \text{ (Independent)}\}$$
- **Signed Weights:**
  $$w(e) = \begin{cases} +1.0 & \text{if } e.\text{relation} = \text{SUP} \\ -1.0 & \text{if } e.\text{relation} = \text{CON} \\ +\lambda_r & \text{if } e.\text{relation} = \text{REF} \quad (\text{default } \lambda_r = 0.5) \\ 0.0 & \text{if } e.\text{relation} = \text{IND} \quad (\text{no edge created}) \end{cases}$$

---

### 2.3 Logit-Space Signed Relational Propagation
Evidence reliabilities are mapped into logit space to ensure unconstrained, symmetric, and numerically stable additive message passing:
1. **Local Support Transformation:**
   $$\text{logit}(\phi) = \ln\left(\frac{\phi}{1 - \phi}\right), \quad \text{clamped to } [10^{-4}, 1 - 10^{-4}]$$
2. **Normalized Signed Message Passing:**
   $$M_u = \frac{\sum_{v \in \mathcal{N}(u)} w_{vu} \cdot \text{logit}(\phi_v)}{\sum_{v \in \mathcal{N}(u)} |w_{vu}| + \epsilon}$$
   where $\mathcal{N}(u)$ is the set of neighboring nodes adjacent to $u$. If $\mathcal{N}(u) = \emptyset$, $M_u = 0.0$.
3. **Updated Node Reliability:**
   $$\tilde{\phi}_u = \sigma(\text{logit}(\phi_u) + M_u) = \frac{1}{1 + e^{-(\text{logit}(\phi_u) + M_u)}} \in (0, 1)$$
   - Neighboring supporting evidence ($w_{vu} > 0$) strictly increases $\tilde{\phi}_u > \phi_u$.
   - Neighboring contradicting evidence ($w_{vu} < 0$) strictly decreases $\tilde{\phi}_u < \phi_u$.
4. **Candidate Belief Logit Update:**
   For each candidate $c_i \in Y$, the graph evidence shift $\Delta z_i$ is computed over its associated nodes $\mathcal{V}_i \subseteq \mathcal{V}$:
   $$\Delta z_i = \begin{cases} \frac{1}{|\mathcal{V}_i|} \sum_{u \in \mathcal{V}_i} \text{logit}(\tilde{\phi}_u) & \text{if } |\mathcal{V}_i| > 0 \\ 0.0 & \text{if } |\mathcal{V}_i| = 0 \end{cases}$$
5. **Belief Distribution Refinement:**
   $$z_{t+1, i} = z_{t, i} + \Delta z_i$$
   $$p_{t+1} = \text{Softmax}\left(\frac{z_{t+1}}{\tau}\right)$$
   Guaranteed to satisfy $\sum_{i} p_{t+1}(c_i) = 1.0$ without overflow or NaNs.

---

### 2.4 Dominant Supporting Path Extraction
For each candidate $c_i$, `extract_supporting_path()` isolates the dominant subgraph $\mathcal{G}_i = (\mathcal{V}_i, \mathcal{E}_i^+)$ where $\mathcal{E}_i^+ = \{e \in \mathcal{E}_i \mid w(e) > 0\}$:
- Computes weakly connected components or topological chains.
- Scores paths using composite reliability and positive relational support:
  $$S(P) = \sum_{u \in P} \tilde{\phi}_u + \sum_{(v, u) \in P} w_{vu}$$
- If $|\mathcal{V}_i| = 0$, falls back safely to `SupportingPath(nodes=[], score=0.0)` with no division-by-zero errors.

---

## 3. Module Reference

### 3.1 `memory/novelty.py` (`src/amgot_vqa/memory/novelty.py`)
- **Class:** `NoveltyGate(embedder=None, tau_novel=0.15, tau_rel=0.30)`
- **Dataclass:** `NoveltyResult(admitted: bool, novelty_distance: float, relevance: float, reason: str)`
- **Key Methods:**
  - `evaluate(issue: str, question: str) -> NoveltyResult`: Evaluates distance and relevance.
  - `admit(issue: str) -> None`: Appends issue to active history $R_t$.
  - `reset() -> None`: Clears history $R_t$.
  - `to_dict() / from_dict()`: Serialization helpers.

### 3.2 `got/graph.py` (`src/amgot_vqa/got/graph.py`)
- **Class:** `ReasoningGraph` (alias `GoTGraph`) backed by `networkx.DiGraph`.
- **Key Methods:**
  - `add_node(node: GoTNode) -> None`: Adds node, maintains candidate indexing.
  - `add_edge(edge: GoTEdge) -> None`: Adds directed typed edge.
  - `get_nodes_by_candidate(candidate: str) -> List[GoTNode]`: Queries nodes associated with candidate.
  - `get_neighbors(node_id: str) -> List[str]`: Retrieves adjacent node IDs.
  - `get_edges() -> List[GoTEdge]`: Retrieves all active edges.
  - `to_dict() / from_dict()`: Full round-trip serialization.

### 3.3 `got/relation_estimator.py` (`src/amgot_vqa/got/relation_estimator.py`)
- **Class:** `RelationEstimator(llm_client=None, lambda_r=0.5, max_comparisons=5)`
- **Dataclass:** `RelationResult(relation: str, confidence: float, weight: float, reasoning: str)`
- **Key Methods:**
  - `estimate(node_a: GoTNode, node_b: GoTNode) -> RelationResult`: Predicts relational dependency between two reasoning steps.
  - `estimate_batch(...) -> List[RelationResult]`: Bounded comparison against existing graph nodes.

### 3.4 `got/propagation.py` (`src/amgot_vqa/got/propagation.py`)
- **Functions:**
  - `propagate_node_reliabilities(graph: ReasoningGraph, dampening: float = 1.0) -> PropagationResult`: Computes logit-space message passing across all connected nodes.
  - `refine_candidate_beliefs(candidates: List[str], prior_probs: List[float], graph: ReasoningGraph, updated_reliabilities: Dict[str, float], temperature: float = 1.0) -> BeliefUpdateResult`: Updates candidate logits and softmax probabilities.
  - `logit(p: float, eps: float = 1e-4) -> float` & `sigmoid(z: float) -> float`: Numerically stable inverse logit and logistic functions.

### 3.5 `got/path_selector.py` (`src/amgot_vqa/got/path_selector.py`)
- **Class / Dataclass:** `SupportingPath(candidate: str, node_ids: List[str], nodes: List[GoTNode], edges: List[GoTEdge], score: float, mean_reliability: float)`
- **Functions:**
  - `extract_supporting_path(graph: ReasoningGraph, candidate: str, updated_reliabilities: Optional[Dict[str, float]]) -> SupportingPath`
  - `extract_all_supporting_paths(graph: ReasoningGraph, candidates: List[str], ...) -> Dict[str, SupportingPath]`

---

## 4. Test Suite Reference

Phase 4 introduces 19 comprehensive tests across unit and cross-phase integration:

| Test File | Description | Test Count |
|---|---|:---:|
| `tests/test_novelty.py` | Unit tests for Novelty Admission Gate ($t=0$, duplicates, novel issues, irrelevant issues, MVKB retention, serialization) | 6 tests |
| `tests/test_got.py` | Unit tests for Graph-of-Thought, relation estimator, logit propagation, candidate belief updates, and path selector | 12 tests |
| `tests/test_integration_phase4.py` | Multi-step end-to-end integration: Sample $\to$ Stage A $\to$ 6 Agents $\to$ Grounding $\to$ Novelty Gate $\to$ GoT $\to$ Propagation $\to$ Path Selector $\to$ MVKB | 1 test |

### Running Phase 4 Tests
```bash
# Run Phase 4 Unit & Integration Tests (19 tests)
PYTHONPATH=.:src pytest tests/test_novelty.py tests/test_got.py tests/test_integration_phase4.py -v

# Run Complete Repository Test Suite (101 tests)
PYTHONPATH=.:src pytest tests/ -v
```
**Total Repository Status:** 101 passed in ~1.0s with zero regressions.

