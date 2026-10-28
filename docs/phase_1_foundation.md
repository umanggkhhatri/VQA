# Phase 1: Foundation — Technical Specification & Architecture Manual

> **AMGoT-VQA**: RL-Guided Adaptive Multi-Agent Graph-of-Thought Reasoning for Faithful Visual Question Answering  
> **Phase Status**: ✅ Complete (31/31 Unit Tests Passing)  
> **Source Base**: `BTP2/src/amgot_vqa/` and root convenience modules

---

## Table of Contents

1. [Executive Summary & Phase 1 Scope](#1-executive-summary--phase-1-scope)
2. [Module 1: `core/types.py` (Runtime Dataclasses)](#2-module-1-coretypespy-runtime-dataclasses)
3. [Module 2: `core/config.py` (YAML Config Loader & Schema Validation)](#3-module-2-coreconfigpy-yaml-config-loader--schema-validation)
4. [Module 3: `datasets/loaders.py` (Dataset Ingestion & Benchmarks)](#4-module-3-datasetsloaderspy-dataset-ingestion--benchmarks)
5. [Module 4: `datasets/scorers.py` (Official Scoring Functions)](#5-module-4-datasetsscorerspy-official-scoring-functions)
6. [Module 5: `utils/trace_logger.py` (Trace Logger & §17 Schema)](#6-module-5-utilstrace_loggerpy-trace-logger--17-schema)
7. [Module 6: `utils/text_norm.py` (Answer Normalization & Math Parsing)](#7-module-6-utilstext_normpy-answer-normalization--math-parsing)
8. [Module 7: `requirements.txt` & Packaging Architecture](#8-module-7-requirementstxt--packaging-architecture)
9. [Architectural Invariants & Cross-Phase Rules](#9-architectural-invariants--cross-phase-rules)
10. [Verification & Test Suite Reference](#10-verification--test-suite-reference)

---

## 1. Executive Summary & Phase 1 Scope

Phase 1 establishes the deterministic foundation of the **AMGoT-VQA** framework. The goal of this phase is to eliminate architectural ambiguities, standardize intermediate data exchange across the 15 system stages (Stages A through O), enforce strict configuration validation, and provide unified dataset loaders, official scoring functions, and atomic per-sample JSONL trace logging before building deep neural backbones, RL controllers, and Graph-of-Thought (GoT) modules.

### Architectural Layout

```
BTP2/
├── pyproject.toml              # Modern package build configuration
├── requirements.txt            # Locked, conflict-free dependency list
├── configs/
│   ├── default.yaml            # Master hyperparameters (schema-validated)
│   ├── ppo.yaml                # PPO RL controller training settings
│   └── benchmarks/             # Benchmark-specific override configs
│       ├── scienceqa.yaml
│       ├── okvqa.yaml
│       ├── vqa_introspect.yaml
│       └── math.yaml
├── src/amgot_vqa/              # Canonical package implementation
│   ├── core/
│   │   ├── types.py            # 10 runtime dataclasses (§5)
│   │   └── config.py           # Strict YAML config loader & bounds validator
│   ├── datasets/
│   │   ├── loaders.py          # ScienceQA, OK-VQA, VQA-Introspect, MATH loaders
│   │   └── scorers.py          # Official scoring metrics (VQA soft score, exact, choice, symbolic)
│   └── utils/
│       ├── text_norm.py        # Answer normalization & LaTeX cleanup
│       └── trace_logger.py     # Atomic per-sample JSONL tracer adhering to §17
├── core/, datasets/, utils/    # Root forwarding modules for dual-import support
└── tests/
    └── test_phase1.py          # 31 unit tests covering all Phase 1 deliverables
```

---

## 2. Module 1: `core/types.py` (Runtime Dataclasses)

### Purpose & System Role
`core/types.py` implements the **10 core runtime data structures** specified in §5 of the system architecture. These objects serve as the universal data exchange protocol connecting all 15 stages of the reasoning lifecycle—from Stage A multimodal initialization to Stage M terminal decision and Stage N provenance explanation.

### Working & API Specification

| Class / Enum | Description | Key Fields & Types | Default Values |
|---|---|---|---|
| `RelationType(str, Enum)` | Typed relation categories for GoT edges | `SUP = "SUP"`, `CON = "CON"`, `REF = "REF"`, `IND = "IND"` | N/A |
| `Sample` | Dataset-independent input sample | `id: str`<br>`dataset: str`<br>`image: Optional[Any]`<br>`question: str`<br>`choices: Optional[List[str]]`<br>`answers: List[str]`<br>`metadata: Dict[str, Any]` | `id="sample_0"`<br>`dataset="default"`<br>`image=None`<br>`choices=None`<br>`answers=[]`<br>`metadata={}` |
| `Candidate` | Competing answer hypothesis | `candidate_id: str`<br>`text: str`<br>`current_belief: float` | `candidate_id="c0"`<br>`text=""`<br>`current_belief=0.0` |
| `Evidence` | Information acquired from an action | `round: int`<br>`action: str`<br>`agent: str`<br>`claim: str`<br>`regions: List[Any]`<br>`confidence: float`<br>`raw_output: str` | `round=0`<br>`action="Invoke"`<br>`agent="A_vis"`<br>`claim=""`<br>`regions=[]`<br>`confidence=1.0`<br>`raw_output=""` |
| `KnowledgeTuple` | Provenance-aware MVKB unit | `round: int`<br>`action: str`<br>`issue: str`<br>`grounded_evidence: Dict[str, Any]`<br>`candidate: str`<br>`hypothesis: str`<br>`local_support: float` | `round=0`<br>`action="Invoke"`<br>`issue=""`<br>`grounded_evidence={}`<br>`candidate=""`<br>`hypothesis=""`<br>`local_support=0.0` |
| `GoTNode` | Reasoning hypothesis node in GoT | `node_id: str`<br>`candidate: str`<br>`hypothesis: str`<br>`evidence: str`<br>`action: str`<br>`issue: str`<br>`local_support: float`<br>`embedding: Optional[List[float]]`<br>`round: int`<br>`reliability: float` | `node_id="n0"`<br>`local_support=0.5`<br>`embedding=None`<br>`round=0`<br>`reliability=0.5` |
| `GoTEdge` | Signed typed relation between nodes | `src: str`<br>`dst: str`<br>`relation: str`<br>`confidence: float`<br>`signed_weight: float` | `src="n0"`<br>`dst="n1"`<br>`relation="SUP"`<br>`confidence=1.0`<br>`signed_weight=1.0` |
| `Verification` | Cross-modal verification feedback | `answer_consistency: float`<br>`node_visual_support: Dict[str, float]`<br>`contradiction: Dict[str, float]`<br>`faithfulness: Dict[str, float]`<br>`failures: List[Dict[str, Any]]` | `answer_consistency=0.0`<br>`node_visual_support={}`<br>`contradiction={}`<br>`faithfulness={}`<br>`failures=[]` |
| `FailureRecord` | Persistent failure memory (Fmem) unit | `action: str`<br>`issue: str`<br>`novelty: float`<br>`admission: int`<br>`descriptors: List[Dict[str, Any]]` | `action=""`<br>`issue=""`<br>`novelty=0.0`<br>`admission=0`<br>`descriptors=[]` |
| `ControllerState` | Fixed-dim RL observation input | `multimodal_summary: List[float]`<br>`beliefs: List[float]`<br>`progress: Dict[str, float]`<br>`graph_summary: List[float]`<br>`faithfulness: List[float]`<br>`failures: List[float]`<br>`budget: float` | `multimodal_summary=[]`<br>`beliefs=[]`<br>`progress={}`<br>`graph_summary=[]`<br>`faithfulness=[]`<br>`failures=[]`<br>`budget=1.0` |
| `Trace` | Complete execution trace (§17) | `sample_id: str`<br>`dataset: str`<br>`question: str`<br>`prediction: str`<br>`ground_truth: str`<br>`task_score: float`<br>`candidates: List[Dict[str, Any]]`<br>`rounds: List[Dict[str, Any]]`<br>`termination_reason: str`<br>`final_supporting_subgraph: Dict[str, Any]`<br>`provenance_explanation: Dict[str, Any]`<br>`runtime: float`<br>`tokens: int`<br>`model_calls: int`<br>`seed: int`<br>`config_hash: str` | Matches all §17 fields |

### Design Decisions & Trade-offs
1. **Python standard `dataclasses` vs. Pydantic for Runtime Objects:**
   * *Decision:* Standard `dataclasses` were chosen over Pydantic models for hot runtime objects (`Candidate`, `GoTNode`, `GoTEdge`, `ControllerState`).
   * *Rationale:* The sequential reasoning loop executes tight deliberation cycles per question. Standard dataclasses provide zero-overhead attribute access and instantiation, eliminating validation latency during tens of thousands of PPO rollouts. Strict validation is instead enforced at external boundaries (config loading and trace output).
2. **Safe Image Representation in `Sample.to_dict()`:**
   * *Decision:* `Sample.to_dict()` safely stringifies PIL Image or numpy array handles (e.g., `<Image: JpegImageFile>`) rather than attempting raw pixel serialization, preventing memory bloat and serialization crashes.
3. **Explicit Relation Type + Signed Weight Duality:**
   * *Decision:* `GoTEdge` stores both the semantic string `relation` (`"SUP"`, `"CON"`, `"REF"`, `"IND"`) and the numerical `signed_weight` ($+1.0, -1.0, +\lambda_r, 0.0$).
   * *Rationale:* As required by Architecture Rule §6 (Stage G), collapsing typed relations purely into scalars destroys categorical semantics required by the cross-modal verifier and explanation generators.

### Rules & Invariants for Future Phases
* Every class must remain instantiable without mandatory arguments (sensible defaults provided).
* `GoTEdge.signed_weight` must be consistent with `GoTEdge.relation`:
  $$\text{SUP} \to +1.0, \quad \text{CON} \to -1.0, \quad \text{REF} \to +\lambda_r, \quad \text{IND} \to 0.0$$
* `Sample.image` must be strictly `None` for text-only datasets (e.g., MATH). Never synthesize dummy images for non-visual tasks.

---

## 3. Module 2: `core/config.py` (YAML Config Loader & Schema Validation)

### Purpose & System Role
`core/config.py` is the central configuration engine. It guarantees experiment reproducibility by strictly validating configuration files against an explicit schema, resolving hierarchical inheritance via `_base_`, and computing deterministic SHA-256 configuration hashes for provenance tracking.

### Working & API Specification

```python
def load_config(path_or_dict: Union[str, Path, Dict[str, Any]]) -> AppConfig
def load_raw_yaml(path: Union[str, Path]) -> Dict[str, Any]
def validate_config_dict(raw: Dict[str, Any]) -> AppConfig
```

#### Hierarchy of Configuration Dataclasses:
* `AppConfig`: Master configuration container.
  * `general: GeneralConfig` (`seed=42`, `config_version="1.0.0"`)
  * `models: ModelsConfig` (`vlm_choice="blip2_3b"`, `llm_model="Qwen/Qwen2.5-3B-Instruct"`, `embed_model="all-MiniLM-L6-v2"`, `load_in_8bit=True`, `device="auto"`)
  * `reasoning: ReasoningConfig` (`K=5`, `T_max=5`, `tau=0.3`, `epsilon=0.3`, `eta=0.85`, `num_issues=1`, `initial_budget=10.0`)
  * `novelty: NoveltyConfig` (`tau_d=0.75`, `tau_r=0.3`)
  * `got: GoTConfig` (`lambda_r=0.5`, `min_relation_conf=0.5`, `max_comparison_pairs=10`)
  * `verifier: VerifierConfig` (`alpha=0.6`, `delta=0.15`, `tau_f=0.5`, `lambda_c=1.0`)
  * `reward: RewardConfig` (`lambda_ig=1.0`, `lambda_f=1.0`, `lambda_r=0.5`, action costs, penalties)
  * `terminal: TerminalConfig` (`eta_belief_faith=0.5`)
  * `dataset: DatasetConfig` (`name="scienceqa"`, `split="test"`, `max_samples=50`, `data_dir="data"`)
  * `paths: PathsConfig` (`out_dir="results"`, `checkpoint_dir="results/checkpoints"`, `trace_dir="outputs/traces"`)
  * `ppo: Optional[PPOConfig]` (`lr_actor=0.0003`, `lr_critic=0.001`, `gamma=0.99`, `clip_eps=0.2`, etc.)

### Design Decisions & Trade-offs
1. **Strict Key Rejection (Fail-Fast):**
   * *Decision:* Unrecognized top-level or section-level keys immediately raise `ValueError`.
   * *Rationale:* In RL and multi-agent systems, typos in configuration keys (e.g., `tau_d` spelled as `taud` or `learning_rate` instead of `lr_actor`) often silently fall back to default values, corrupting research ablation experiments. Strict rejection prevents silent failures.
2. **Recursive `_base_` Inheritance:**
   * *Decision:* Benchmark configurations in `configs/benchmarks/*.yaml` declare `_base_: "../default.yaml"`. `load_raw_yaml` resolves relative paths, loads the parent config, and performs a deep recursive dictionary update before schema validation.
3. **Deterministic Config Hashing (`compute_hash`):**
   * *Decision:* Serializes the validated config to canonical sorted JSON and produces a 16-character SHA-256 digest embedded in every sample trace for complete reproducibility.

### Rules & Invariants for Future Phases
* Never add unvalidated ad-hoc keys to YAML configs. If an ablation requires a new hyperparameter, add it to the corresponding dataclass in `core/config.py` with explicit typing.
* The following bounds are strictly enforced by `_validate_bounds()`:
  $$K > 0, \quad T_{max} > 0, \quad \tau_d \in [0, 1], \quad \tau_r \in [0, 1], \quad \alpha \in [0, 1], \quad \tau_f \in [0, 1]$$

---

## 4. Module 3: `datasets/loaders.py` (Dataset Ingestion & Benchmarks)

### Purpose & System Role
Provides unified dataset ingestion across the four required benchmarks: **ScienceQA**, **OK-VQA**, **VQA-Introspect**, and **MATH**. It abstracts away raw benchmark formatting differences and emits uniform `List[Sample]` objects.

### Working & API Specification

```python
def load_scienceqa(split="test", max_samples=None, data_dir=None) -> List[Sample]
def load_okvqa(split="val", max_samples=None, data_dir=None) -> List[Sample]
def load_vqa_introspect(split="val", max_samples=None, data_dir=None) -> List[Sample]
def load_math(split="test", max_samples=None, data_dir=None) -> List[Sample]
def load_benchmark(name: str, split="test", max_samples=None, data_dir=None) -> List[Sample]
```

#### Benchmark Specification Matrix:

| Benchmark | Input Modality | Candidate Handling ($Y$) | Ground Truth Answers | Benchmark Metadata |
|---|---|---|---|---|
| **ScienceQA** | Multimodal or text-only | Provided choices in prompt ($Y=\text{choices}$) | Exact choice text / index | Subject, topic, grade, hint |
| **OK-VQA** | Multimodal (Image + Text) | Generated by VLM ($K$ candidates) | 10 annotator answers | Question ID, question type |
| **VQA-Introspect**| Multimodal (Image + Subquestion)| Generated by VLM ($K$ candidates) | Annotated sub-answer list | Parent question, pairing ID |
| **MATH** | **Strictly Text-Only** ($I=\text{None}$)| Solution hypotheses | Final mathematical answer | Category, difficulty level |

### Design Decisions & Trade-offs
1. **Three-Tier Fallback Strategy:**
   * *Tier 1:* Local JSON/JSONL pre-downloaded split file in `data_dir`.
   * *Tier 2:* Remote HuggingFace `load_dataset` download.
   * *Tier 3:* Offline deterministic benchmark generator (100+ clean synthetic samples).
   * *Rationale:* Allows CI test suites, air-gapped evaluation sandboxes, and offline developer environments to execute tests deterministically without failing due to network blocks or missing API tokens.
2. **Text-Only Invariant for MATH:**
   * *Decision:* `Sample.image` is strictly `None` and `metadata["is_text_only"] = True`.
   * *Rationale:* Rule §11, Invariant 11 explicitly dictates that MATH cannot support visual grounding claims; no synthetic or placeholder visual features may be created.

---

## 5. Module 4: `datasets/scorers.py` (Official Scoring Functions)

### Purpose & System Role
Implements the exact mathematical evaluation metrics used by official benchmark leaderboards. It provides a dataset-aware evaluation dispatcher `score_prediction`.

### Working & API Specification

```python
def compute_vqa_soft_score(prediction: str, ground_truths: Union[str, List[str]]) -> float
def compute_exact_match(prediction: str, ground_truths: Union[str, List[str]]) -> float
def compute_choice_accuracy(prediction: str, ground_truth: Union[str, int], choices: Optional[List[str]] = None) -> float
def compute_symbolic_equivalence(prediction: str, ground_truth: str) -> float
def score_prediction(prediction: str, sample: Sample, metric: Optional[str] = None) -> float
```

#### Mathematical Formulations:

1. **Official VQA Soft Score (OK-VQA & VQA-Introspect):**
   $$\text{VQA Accuracy}(p, G) = \min\left(1.0, \; \frac{\sum_{g \in G} \mathbb{I}(\text{norm}(p) == \text{norm}(g))}{3}\right)$$
   * $\ge 3$ matching annotators $\implies 1.0$
   * 2 matching annotators $\implies 0.667$
   * 1 matching annotator $\implies 0.333$
   * 0 matching annotators $\implies 0.0$

2. **Choice Accuracy (ScienceQA):**
   Matches prediction to ground truth via:
   * Direct text normalization equality
   * Extracted letter / index resolution (`"A"` $\to$ Choice 0, `"(B)"` $\to$ Choice 1)
   * Soft containment fallback

3. **Symbolic Equivalence (MATH):**
   Evaluates mathematical equality through:
   * Stripping LaTeX formatting markers (`$`, `\boxed{...}`, `\text{...}`)
   * Numerical float & fraction equivalence (e.g., `"1/2"` $==$ `"0.5"`)
   * SymPy algebraic simplification:
     $$\text{diff} = \text{simplify}(\text{expr}_{\text{pred}} - \text{expr}_{\text{gt}}) == 0$$

---

## 6. Module 5: `utils/trace_logger.py` (Trace Logger & §17 Schema)

### Purpose & System Role
Implements the atomic JSONL trace logger. Every reasoning trajectory evaluated across any benchmark split is serialized as a single, self-contained JSON line conforming strictly to the **§17 Per-Sample Trace Schema**.

### Working & API Specification

```python
class TraceLogger:
    def __init__(self, log_path: Union[str, Path])
    def log(self, trace: Union[Trace, Dict[str, Any]]) -> None
    @classmethod
    def read_traces(cls, path: Union[str, Path]) -> List[Dict[str, Any]]

def validate_trace_dict(record: Dict[str, Any]) -> None
def build_blank_round(t: int = 0) -> Dict[str, Any]
class TraceJSONEncoder(json.JSONEncoder)
```

#### §17 Schema Invariant:

Every logged line must contain all required top-level fields:
```json
{
  "sample_id": "str",
  "dataset": "str",
  "question": "str",
  "prediction": "str",
  "ground_truth": "str",
  "task_score": 0.0,
  "candidates": [{"text": "str", "p0": 0.0, "p_final": 0.0, "F_final": 0.0}],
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

### Design Decisions & Trade-offs
1. **Atomic Line-Delimited JSON (JSONL):**
   * *Decision:* JSONL was selected over a single monolithic JSON file or SQLite database.
   * *Rationale:* Allows uninterrupted streaming appends during long-running evaluation splits. If a process terminates midway, previously evaluated samples remain uncorrupted.
2. **Safe Serialization (`TraceJSONEncoder`):**
   * Custom encoder seamlessly serializes NumPy types (`np.float32`, `np.int64`, `np.ndarray`), dataclasses (`asdict`), and custom objects without throwing serialization errors.

---

## 7. Module 6: `utils/text_norm.py` (Answer Normalization & Math Parsing)

### Purpose & System Role
Provides deterministic text normalization routines ported and extended from the legacy notebook, ensuring answer evaluations are independent of superficial variations (capitalization, punctuation, articles, formatting).

### Working & API Specification

```python
def normalize_answer(s: str) -> str
def soft_match(pred: str, gt: str) -> bool
def normalize_choice(pred: str, choices: Optional[List[str]] = None) -> str
def normalize_math(s: str) -> str
```

* `normalize_answer`: Converts to lowercase, strips trailing/leading whitespaces, normalizes punctuation, removes articles (`a`, `an`, `the`), and converts number words (`"three"` $\to$ `"3"`).
* `soft_match`: Evaluates exact match or bidirectional containment after normalization.
* `normalize_choice`: Extracts multiple-choice letters (`"A"`, `"(B)"`, `"Choice C"`) and maps them to the corresponding candidate string.
* `normalize_math`: Strips dollar signs, removes LaTeX equation formatting (`\text{...}`, `\left(`, `\right)`), converts `\frac{a}{b}` to `(a)/(b)`, and recursively extracts content inside `\boxed{...}` with nested brace balance tracking.

---

## 8. Module 7: `requirements.txt` & Packaging Architecture

### Root `requirements.txt`
Dependencies are grouped into logical layers with explicit lower and upper bounds to prevent dependency resolver conflicts:
* **Core & Utilities:** `PyYAML>=6.0.1`, `pydantic>=2.0.0`, `numpy>=1.24.0,<3.0.0`, `scipy>=1.10.0`, `networkx>=3.0`, `Pillow>=9.5.0`, `sympy>=1.12`, `tqdm>=4.65.0`, `rich>=13.0.0`.
* **Testing:** `pytest>=7.0.0`.
* **ML & Deep Learning:** `torch>=2.0.0`, `transformers>=4.40.0`, `datasets>=2.18.0`, `accelerate>=0.28.0`, `sentence-transformers>=2.6.0`, `openai>=1.14.0`.

### Dual-Import Root Architecture
To enable developers to import either from root or from the namespace package without environment configuration:
* `src/amgot_vqa/` contains the canonical implementation.
* Root modules `core/`, `datasets/`, and `utils/` forward symbols directly (`from amgot_vqa.core.types import *`).
* `pyproject.toml` enables editable installation: `pip install -e .`.

---

## 9. Architectural Invariants & Cross-Phase Rules

When developing subsequent phases (Phases 2 through 8), the following rules must be maintained:

1. **Rule of Deterministic Schema Validation:**
   Any new configuration variable must be added to `core/config.py` dataclasses. Never parse ad-hoc parameters directly from raw dictionaries.
2. **Rule of Dataset Independence:**
   Downstream pipeline modules (`pipeline/`, `got/`, `verifier/`) must operate exclusively on `Sample` and `Candidate` objects. They must never contain dataset-specific conditional branches (e.g., `if dataset == "okvqa": ...`).
3. **Rule of Trace Integrity:**
   Every evaluated sample must emit a trace adhering to `validate_trace_dict()`. If a sample fails due to an exception, a valid trace recording `termination_reason="error"` must still be written.
4. **Rule of Logit-Space Beliefs:**
   Belief distributions $p_t$ over candidates must always be valid probabilities ($\sum p_i = 1.0$, $p_i \ge 0$, no `NaN` or `Inf`).

---

## 10. Verification & Test Suite Reference

Phase 1 functionality is continuously verified by [tests/test_phase1.py](file:///Users/shivangkarthikey/Desktop/Projects/BTP2/tests/test_phase1.py).

### Running the Suite:
```bash
pytest tests/test_phase1.py -v
```

### Test Coverage Breakdown (31 Tests):
* **`TestCoreTypes` (10 tests):** Verifies instantiation, default values, and serialization of all 10 dataclasses.
* **`TestCoreConfig` (5 tests):** Verifies default YAML loading, strict rejection of invalid top-level/child keys, parameter bounds checks, and `_base_` inheritance.
* **`TestDatasetLoaders` (5 tests):** Verifies clean loading of 100+ samples from ScienceQA, OK-VQA, VQA-Introspect, MATH, and dispatcher routing.
* **`TestScorers` (5 tests):** Validates VQA soft score ($3 \to 1.0, 2 \to 0.67, 1 \to 0.33, 0 \to 0.0$), exact match, choice accuracy, and SymPy symbolic equivalence.
* **`TestTextNorm` (4 tests):** Validates article/punctuation stripping, soft matching, multiple choice extraction, and nested LaTeX math cleaning.
* **`TestTraceLogger` (2 tests):** Validates atomic JSONL logging, §17 schema validation, and rejection of malformed trace dictionaries.
