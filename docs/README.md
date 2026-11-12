# AMGoT-VQA Documentation

Welcome to the technical documentation repository for **AMGoT-VQA** (*RL-Guided Adaptive Multi-Agent Graph-of-Thought Reasoning for Faithful Visual Question Answering*).

---

## Documentation Index

| Document | Phase | Status | Description |
|---|---|:---:|---|
| [Phase 1: Foundation](phase_1_foundation.md) | Phase 1 | ✅ Complete | Full technical specification of runtime dataclasses, configuration schema, dataset loaders, official scorers, trace logging, and answer normalization. |
| [Phase 2: Backbones & Baselines](phase_2_backbones.md) | Phase 2 | ✅ Complete | Unified VLM, LLM, and Embedder model wrappers with frozen direct-answering baseline runner. |
| [Phase 3: Agents & MVKB](phase_3_agents_mvkb.md) | Phase 3 | ✅ Complete | Specialized reasoning capabilities, Multi-View Knowledge Base, and evidence grounding. |
| **Phase 4: Graph-of-Thought** | Phase 4 | ⏳ Pending | Relational GoT graph, novelty admission gate, and signed relational propagation. |
| **Phase 5: Verifier & Failure Memory** | Phase 5 | ⏳ Pending | Cross-modal visual judge, faithfulness feedback, and persistent failure memory. |
| **Phase 6: RL Environment** | Phase 6 | ⏳ Pending | Gymnasium environment `AMGoTEnv`, action spaces, and fixed-dim state encoders. |
| **Phase 7: Policy & PPO Training** | Phase 7 | ⏳ Pending | Dense reward engine, Actor-Critic policy, and PPO training loop. |
| **Phase 8: Evaluation & Ablations** | Phase 8 | ⏳ Pending | Full benchmark evaluations, 10 ablation studies, and paper table generators. |

---

## Quick Navigation

### Phase 1 Deliverables
* **Core Runtime Types (§5):** Detailed API and field reference for all 10 dataclasses (`Sample`, `Candidate`, `Evidence`, `KnowledgeTuple`, `GoTNode`, `GoTEdge`, `Verification`, `FailureRecord`, `ControllerState`, `Trace`) $\to$ [phase_1_foundation.md#2-module-1-coretypespy-runtime-dataclasses](phase_1_foundation.md#2-module-1-coretypespy-runtime-dataclasses).
* **Configuration & Schema Validation:** Loading YAML configs, strict key validation, and bounds checking $\to$ [phase_1_foundation.md#3-module-2-coreconfigpy-yaml-config-loader--schema-validation](phase_1_foundation.md#3-module-2-coreconfigpy-yaml-config-loader--schema-validation).
* **Dataset Loaders:** Interfaces for ScienceQA, OK-VQA, VQA-Introspect, and MATH with offline fallback $\to$ [phase_1_foundation.md#4-module-3-datasetsloaderspy-dataset-ingestion--benchmarks](phase_1_foundation.md#4-module-3-datasetsloaderspy-dataset-ingestion--benchmarks).
* **Official Benchmark Scorers:** Implementation of official VQA soft score, exact match, choice accuracy, and symbolic equivalence $\to$ [phase_1_foundation.md#5-module-4-datasetsscorerspy-official-scoring-functions](phase_1_foundation.md#5-module-4-datasetsscorerspy-official-scoring-functions).
* **Trace Logger (§17 Schema):** Atomic per-sample JSONL tracer and schema specification $\to$ [phase_1_foundation.md#6-module-5-utilstrace_loggerpy-trace-logger--17-schema](phase_1_foundation.md#6-module-5-utilstrace_loggerpy-trace-logger--17-schema).
* **Answer Normalization:** Text cleaning, multiple-choice extraction, and LaTeX math normalization $\to$ [phase_1_foundation.md#7-module-6-utilstext_normpy-answer-normalization--math-parsing](phase_1_foundation.md#7-module-6-utilstext_normpy-answer-normalization--math-parsing).
* **Architectural Invariants & Cross-Phase Rules:** Strict invariants that all future phases must respect $\to$ [phase_1_foundation.md#9-architectural-invariants--cross-phase-rules](phase_1_foundation.md#9-architectural-invariants--cross-phase-rules).

### Phase 2 Deliverables
* **Unified VLM Wrapper:** BLIP-2, LLaVA, and Qwen2-VL support with calibrated beam-search candidate generation $\to$ [phase_2_backbones.md#2-module-1-backbonesvlmp-unified-vlm-wrapper](phase_2_backbones.md#2-module-1-backbonesvlmp-unified-vlm-wrapper).
* **Unified LLM Wrapper:** Phi-3, Qwen2.5, and OpenAI API support with prompt formatting and greedy/sampling decoding $\to$ [phase_2_backbones.md#3-module-2-backbonesllmpy-unified-llm-wrapper](phase_2_backbones.md#3-module-2-backbonesllmpy-unified-llm-wrapper).
* **Dense Embedder:** Sentence-transformers MiniLM wrapper returning normalized $(N, 384)$ embeddings with verified cosine similarity $\to$ [phase_2_backbones.md#4-module-3-backbonesembedderpy-embedder-wrapper](phase_2_backbones.md#4-module-3-backbonesembedderpy-embedder-wrapper).
* **Frozen Baseline Pipeline:** Zero-shot evaluation across ScienceQA, OK-VQA, VQA-Introspect, and MATH $\to$ [phase_2_backbones.md#5-module-4-scriptsrun_baselinepy-frozen-baseline-runner](phase_2_backbones.md#5-module-4-scriptsrun_baselinepy-frozen-baseline-runner).

---

## Verification & Unit Testing

All components are verified via the Phase 1, Phase 2, and Phase 3 test suites:

```bash
# Run full suite (82 tests)
pytest tests/ -v

# Run individual test suites
pytest tests/test_phase1.py -v
pytest tests/test_phase2.py -v
pytest tests/test_integration_phase1_phase2.py -v
pytest tests/test_phase3_unit.py -v
pytest tests/test_phase3_integration.py -v
```

All 82 unit, smoke, and cross-phase integration tests pass with 100% test coverage over deliverables.
