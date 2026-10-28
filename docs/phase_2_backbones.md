# Phase 2: Backbone Wrappers & Frozen Baseline

## 1. Overview & Architectural Role

Phase 2 builds the core perception and language reasoning interface of **AMGoT-VQA** upon the foundational data structures and configuration schema established in Phase 1.

The primary objective of Phase 2 is to wrap diverse foundational models (Vision-Language Models, Large Language Models, and Sentence Embedders) into unified, standardized, and strictly typed interfaces, and to provide an end-to-end frozen direct-answering baseline across all four target benchmarks.

```mermaid
flowchart TD
    subgraph Backbone Wrappers
        VLMClient["VLMClient (backbones/vlm.py)<br/>BLIP-2 | LLaVA-1.5 | Qwen2-VL"]
        LLMClient["LLMClient (backbones/llm.py)<br/>Phi-3 | Qwen2.5 | OpenAI"]
        Embedder["SentenceEmbedder (backbones/embedder.py)<br/>all-MiniLM-L6-v2 (N, 384)"]
    end

    subgraph Benchmark Datasets (Phase 1)
        SQA["ScienceQA (Multimodal MC)"]
        OKV["OK-VQA (Open-domain VQA)"]
        VQAI["VQA-Introspect (Subquestion VQA)"]
        MATH["MATH (Text-only Math Competition)"]
    end

    subgraph Frozen Baseline Runner
        Runner["scripts/run_baseline.py"]
    end

    subgraph Outputs & Logging
        Traces["§17 Atomic Traces (traces/*.jsonl)"]
        Results["baseline_results.json"]
        Summary["baseline_summary.md (Accuracy Table)"]
    end

    SQA --> Runner
    OKV --> Runner
    VQAI --> Runner
    MATH --> Runner

    VLMClient --> Runner
    LLMClient --> Runner
    Embedder -.-> Runner

    Runner --> Traces
    Runner --> Results
    Runner --> Summary
```

---

## 2. Module 1: `backbones/vlm.py` (Unified VLM Wrapper)

### 2.1 Purpose & Role
Provides a unified abstraction over state-of-the-art open-source Vision-Language Models (BLIP-2, LLaVA-1.5, and Qwen2-VL). It handles image pre-processing, chat prompt templating, beam search score extraction, logit-space belief normalization, and candidate ranking.

### 2.2 API Specification

```python
class VLMClient:
    def __init__(
        self,
        model_name: str = "Salesforce/blip2-flan-t5-xl",
        device: Optional[str] = None,
        torch_dtype: Optional[torch.dtype] = None,
        load_in_8bit: bool = False,
        use_mock: bool = False,
    ) -> None:
        ...

    def vlm_generate(
        self,
        image: Optional[Union[Image.Image, str, Path]],
        prompt: str,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        num_beams: int = 1,
        return_candidates: bool = False,
    ) -> Union[Tuple[str, float], List[Candidate]]:
        ...

    def responder_verify(
        self,
        image: Optional[Union[Image.Image, str, Path]],
        question: str,
        candidate_text: str,
    ) -> float:
        ...
```

### 2.3 Model Families Supported
1. **BLIP-2 Family** (`Salesforce/blip2-flan-t5-xl`):
   - Processor: `Blip2Processor`
   - Model: `Blip2ForConditionalGeneration`
   - Generation: Sequence beam scores extracted via `compute_transition_beam_scores`.
2. **LLaVA Family** (`llava-hf/llava-1.5-7b-hf`):
   - Processor: `AutoProcessor`
   - Model: `LlavaForConditionalGeneration`
   - Formatting: `<image>\nUSER: {prompt}\nASSISTANT:` conversation template.
3. **Qwen2-VL Family** (`Qwen/Qwen2-VL-7B-Instruct`, `Qwen/Qwen2-VL-2B-Instruct`):
   - Processor: `AutoProcessor`
   - Model: `Qwen2VLForConditionalGeneration`
   - Formatting: Qwen2-VL visual chat conversation messages with bounding box / visual token resolution.

### 2.4 Key Implementation Details & Invariants
- **Belief Calibration & Normalization:** When `return_candidates=True`, beam search produces multiple candidate hypotheses. Transition beam scores are exponentiated and softmax-normalized such that:
  $$\sum_{k=1}^K c_k.\text{confidence} = 1.0$$
  Each candidate holds its unnormalized log-probability in `candidate.belief_score` and normalized probability in `candidate.confidence`.
- **Text-Only Compatibility:** If `image` is `None` (as required for the MATH benchmark), the wrapper bypasses visual feature extraction and operates in language-only generation mode.
- **Offline / Mock Execution:** If model weights are not pre-downloaded or `use_mock=True`, the client falls back to a deterministic heuristic mock engine that parses multiple-choice options or generates plausible domain-specific answers, enabling fast unit testing and sandboxed CI.

---

## 3. Module 2: `backbones/llm.py` (Unified LLM Wrapper)

### 3.1 Purpose & Role
Provides a standardized generation interface for Large Language Models supporting both local open-source transformer models (Phi-3, Qwen2.5) and remote proprietary API models (OpenAI `gpt-4o-mini`, `gpt-3.5-turbo`). It powers reasoning agent generation, hypothesis reflection, and baseline answering on text-only benchmarks like MATH.

### 3.2 API Specification

```python
class LLMClient:
    def __init__(
        self,
        model_name: str = "microsoft/Phi-3-mini-4k-instruct",
        provider: str = "huggingface",  # "huggingface" | "openai"
        device: Optional[str] = None,
        torch_dtype: Optional[torch.dtype] = None,
        api_key: Optional[str] = None,
        use_mock: bool = False,
    ) -> None:
        ...

    def llm_complete(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        system_prompt: Optional[str] = None,
    ) -> str:
        ...
```

### 3.3 Supported Backbones & Providers
1. **HuggingFace Local Models:**
   - `microsoft/Phi-3-mini-4k-instruct`: Tokenizer with `apply_chat_template`, `AutoModelForCausalLM`.
   - `Qwen/Qwen2.5-3B-Instruct` / `Qwen/Qwen2.5-7B-Instruct`: ChatML prompt templating (`<|im_start|>system...`).
2. **OpenAI Remote Models:**
   - `gpt-4o-mini`, `gpt-3.5-turbo`, `gpt-4o`: Handled through official `openai.OpenAI` client with `chat.completions.create`.
   - API key loaded from `OPENAI_API_KEY` environment variable or explicit constructor parameter.

### 3.4 Key Implementation Details
- **Greedy vs Stochastic Decoding:** When `temperature == 0.0`, greedy decoding (`do_sample=False`) is enforced for reproducible, deterministic baseline scores. When `temperature > 0.0`, top-p / temperature sampling is enabled.
- **Instruct Chat Templating:** Automatically handles system and user prompt separation using official tokenizer chat templates.

---

## 4. Module 3: `backbones/embedder.py` (Embedder Wrapper)

### 4.1 Purpose & Role
Wraps dense sentence embedding models (`sentence-transformers/all-MiniLM-L6-v2`) to produce compact 384-dimensional semantic representations. These embeddings are fundamental for:
1. Multi-View Knowledge Base (MVKB, §7) tuple indexing (Visual, Textual, Symbolic).
2. GoT Novelty Admission Gate (§8): determining if a new thought is semantically distinct ($\cos(\mathbf{e}_{\text{new}}, \mathbf{e}_v) < \tau_{\text{novel}}$).
3. Evidence retrieval and cosine similarity computations.

### 4.2 API Specification

```python
class SentenceEmbedder:
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: Optional[str] = None,
        use_mock: bool = False,
    ) -> None:
        ...

    def embed(self, texts: Union[str, List[str]]) -> np.ndarray:
        """Computes L2-normalized embeddings of shape (N, 384)."""
        ...

    @staticmethod
    def cos(a: np.ndarray, b: np.ndarray) -> Union[float, np.ndarray]:
        """Computes mathematically exact cosine similarity."""
        ...

    def embed_multiview(
        self,
        visual_desc: str = "",
        textual_claim: str = "",
        symbolic_rule: str = "",
    ) -> Dict[str, np.ndarray]:
        """Embeds all three views conforming to §7 MVKB specification."""
        ...
```

### 4.3 Mathematical Invariants & Guarantees
1. **Dimension Guarantee:** Output array always has shape `(N, 384)` with `dtype=np.float32`.
2. **Unit Norm Invariant:** Every embedding row $\mathbf{e}_i$ satisfies:
   $$\|\mathbf{e}_i\|_2 = \sqrt{\sum_{j=1}^{384} e_{ij}^2} = 1.0 \pm 10^{-5}$$
3. **Exact Cosine Similarity:**
   $$\cos(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\|_2 \|\mathbf{b}\|_2} = \mathbf{a} \cdot \mathbf{b} \quad (\text{for unit vectors})$$
   Values are numerically clipped to $[-1.0, 1.0]$. Supports both vector-vector pairs `((384,), (384,)) -> float` and matrix-matrix pairs `((N, 384), (M, 384)) -> (N, M)`.

---

## 5. Module 4: `scripts/run_baseline.py` (Frozen Baseline Runner)

### 5.1 Purpose & Role
Executes a zero-shot, direct-answering frozen baseline across all 4 target benchmarks:
- **ScienceQA:** Multimodal multiple-choice visual question answering.
- **OK-VQA:** Open-domain visual question answering requiring external knowledge.
- **VQA-Introspect:** Reasoning consistency and perceptual subquestions.
- **MATH:** Purely textual multi-step competition mathematics ($I=\text{None}$).

### 5.2 Command-Line Interface

```bash
python scripts/run_baseline.py \
    --config configs/default.yaml \
    --datasets scienceqa okvqa vqa_introspect math \
    --max_samples 10 \
    --output_dir results/baseline \
    --mock
```

### 5.3 CLI Arguments
- `--config`: Path to system configuration YAML (default: `configs/default.yaml`).
- `--datasets`: Subset of datasets to evaluate (choices: `scienceqa`, `okvqa`, `vqa_introspect`, `math`).
- `--max_samples`: Limit sample count per dataset for smoke testing / rapid benchmarking.
- `--output_dir`: Target directory for JSON results, Markdown summaries, and §17 JSONL traces.
- `--mock`: Forces high-fidelity mock backbones for fast verification without GPU/network.

### 5.4 Execution Flow & Artifacts
1. **Per-Sample Inference:** The VLM or LLM produces a zero-shot direct answer.
2. **Deterministic Normalization & Official Scoring:**
   - `scienceqa`: `score_choice()` with letter extraction.
   - `okvqa` & `vqa_introspect`: `score_vqa_soft()` against 10 human reference answers.
   - `math`: `score_math_symbolic()` extracting LaTeX `\boxed{}` solutions.
3. **Trace Generation (§17 Schema):** A complete `Trace` object is recorded and atomically saved to `.jsonl` via `TraceLogger`.
4. **Summary Reports:**
   - `results/baseline/baseline_results.json`: Full metrics, sample counts, and per-dataset accuracy.
   - `results/baseline/baseline_summary.md`: Clean Markdown table summarizing performance across benchmarks.

---

## 6. Verification & Test Suite

The Phase 2 deliverables are verified using comprehensive unit and integration tests in `tests/test_phase2.py`:

```bash
pytest tests/test_phase2.py -v
```

### Summary of Phase 2 Tests (15 Tests)

| Test Class | Test Name | Target Functionality |
|---|---|---|
| `TestEmbedder` | `test_embed_single_and_batch_shapes` | Confirms `(1, 384)` and `(3, 384)` float32 shapes. |
| `TestEmbedder` | `test_embed_l2_normalization` | Verifies $\|\mathbf{e}\|_2 = 1.0$ within $10^{-5}$ tolerance. |
| `TestEmbedder` | `test_cos_identical_orthogonal_opposite` | Verifies $\cos(\mathbf{u}, \mathbf{u}) = 1.0$, $\cos(\mathbf{u}, -\mathbf{u}) = -1.0$, $\cos(\mathbf{u}, \mathbf{v}_{\perp}) = 0.0$. |
| `TestEmbedder` | `test_cos_matrix_broadcasting` | Confirms `(2, 384)` against `(3, 384)` outputs `(2, 3)` matrix. |
| `TestEmbedder` | `test_embed_multiview` | Verifies 3-view dictionary format for MVKB. |
| `TestVLMClient` | `test_vlm_generate_text_and_confidence` | Confirms `(text, conf)` return signature and $conf \in [0, 1]$. |
| `TestVLMClient` | `test_vlm_generate_candidates_normalization` | Verifies `Candidate` objects with confidences summing to 1.0. |
| `TestVLMClient` | `test_vlm_generate_text_only_math` | Confirms execution without image ($I=\text{None}$). |
| `TestVLMClient` | `test_responder_verify` | Verifies cross-checking visual confidence score. |
| `TestLLMClient` | `test_llm_complete_hf_mock` | Tests open-source LLM generation with greedy decoding. |
| `TestLLMClient` | `test_llm_complete_openai_mock` | Tests OpenAI provider generation. |
| `TestLLMClient` | `test_llm_complete_with_system_prompt` | Verifies system prompt handling. |
| `TestBaselineRunner` | `test_baseline_pipeline_mock_execution` | Tests end-to-end `run_baseline()` on 4 benchmarks. |
| `TestBaselineRunner` | `test_baseline_summary_table_generation` | Verifies Markdown summary table formatting. |
| `TestBaselineRunner` | `test_trace_logging_integration` | Verifies atomic §17 JSONL trace generation during baseline run. |

### Cross-Phase Integration Test Suite (`tests/test_integration_phase1_phase2.py`)

An exhaustive cross-phase integration suite confirms seamless end-to-end cooperation between Phase 1 and Phase 2:

```bash
pytest tests/test_integration_phase1_phase2.py -v
```

| Integration Test Class | Focus & Functionality |
|---|---|
| `TestConfigToDatasetIntegration` | Tests loading configs with inheritance and ingesting valid `List[Sample]` across all 4 benchmarks. |
| `TestSampleToBackboneInferenceIntegration` | Feeds multimodal and text-only samples through `VLMClient`, `LLMClient`, and `SentenceEmbedder`. |
| `TestInferenceToScorerAndNormalizationIntegration` | Pipes outputs through `normalize_choice`, `normalize_answer`, `normalize_math`, and `score_prediction`. |
| `TestEndToEndTraceLoggingIntegration` | Simulates an end-to-end multi-step cycle, logging atomic §17 traces and reading them back from disk. |
| `TestArchitecturalInvariantsAndEdgeCases` | Verifies frozen backbone parameter invariants, empty/whitespace embedding resilience, and strict config validation. |

---

## 7. Next Steps: Transition to Phase 3

With frozen VLM, LLM, and Embedder backbones in place, the project moves to **Phase 3: Specialized Reasoning Agents & MVKB**:
- Perception Agent with visual grounder and bounding box visualizers.
- Knowledge Agent with Multi-View Knowledge Base indexing (`embed_multiview()`).
- Deduction Agent formulating symbolic derivations.
- Question Decomposition Agent breaking complex VQA queries into atomic sub-questions.
