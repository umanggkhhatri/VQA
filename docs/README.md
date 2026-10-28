# AMGoT-VQA Documentation

Welcome to the technical documentation repository for **AMGoT-VQA** (*RL-Guided Adaptive Multi-Agent Graph-of-Thought Reasoning for Faithful Visual Question Answering*).

---

## Documentation Index

| Document | Phase | Status | Description |
|---|---|:---:|---|
| [Phase 1: Foundation](phase_1_foundation.md) | Phase 1 | ✅ Complete | Full technical specification of runtime dataclasses, configuration schema, dataset loaders, official scorers, trace logging, and answer normalization. |
| **Phase 2: Backbones & Baselines** | Phase 2 | ⏳ Pending | VLM, LLM, and Embedder model wrappers with frozen backbone baselines. |
| **Phase 3: Agents & MVKB** | Phase 3 | ⏳ Pending | Specialized reasoning capabilities, Multi-View Knowledge Base, and evidence grounding. |
| **Phase 4: Graph-of-Thought** | Phase 4 | ⏳ Pending | Relational GoT graph, novelty admission gate, and signed relational propagation. |
| **Phase 5: Verifier & Failure Memory** | Phase 5 | ⏳ Pending | Cross-modal visual judge, faithfulness feedback, and persistent failure memory. |
| **Phase 6: RL Environment** | Phase 6 | ⏳ Pending | Gymnasium environment `AMGoTEnv`, action spaces, and fixed-dim state encoders. |
| **Phase 7: Policy & PPO Training** | Phase 7 | ⏳ Pending | Dense reward engine, Actor-Critic policy, and PPO training loop. |
| **Phase 8: Evaluation & Ablations** | Phase 8 | ⏳ Pending | Full benchmark evaluations, 10 ablation studies, and paper table generators. |

---

## Quick Navigation for Phase 1 Deliverables

* **Core Runtime Types (§5):** Detailed API and field reference for all 10 dataclasses (`Sample`, `Candidate`, `Evidence`, `KnowledgeTuple`, `GoTNode`, `GoTEdge`, `Verification`, `FailureRecord`, `ControllerState`, `Trace`) $\to$ [phase_1_foundation.md#2-module-1-coretypespy-runtime-dataclasses](phase_1_foundation.md#2-module-1-coretypespy-runtime-dataclasses).
* **Configuration & Schema Validation:** Loading YAML configs, strict key validation, and bounds checking $\to$ [phase_1_foundation.md#3-module-2-coreconfigpy-yaml-config-loader--schema-validation](phase_1_foundation.md#3-module-2-coreconfigpy-yaml-config-loader--schema-validation).
* **Dataset Loaders:** Interfaces for ScienceQA, OK-VQA, VQA-Introspect, and MATH with offline fallback $\to$ [phase_1_foundation.md#4-module-3-datasetsloaderspy-dataset-ingestion--benchmarks](phase_1_foundation.md#4-module-3-datasetsloaderspy-dataset-ingestion--benchmarks).
* **Official Benchmark Scorers:** Implementation of official VQA soft score, exact match, choice accuracy, and symbolic equivalence $\to$ [phase_1_foundation.md#5-module-4-datasetsscorerspy-official-scoring-functions](phase_1_foundation.md#5-module-4-datasetsscorerspy-official-scoring-functions).
* **Trace Logger (§17 Schema):** Atomic per-sample JSONL tracer and schema specification $\to$ [phase_1_foundation.md#6-module-5-utilstrace_loggerpy-trace-logger--17-schema](phase_1_foundation.md#6-module-5-utilstrace_loggerpy-trace-logger--17-schema).
* **Answer Normalization:** Text cleaning, multiple-choice extraction, and LaTeX math normalization $\to$ [phase_1_foundation.md#7-module-6-utilstext_normpy-answer-normalization--math-parsing](phase_1_foundation.md#7-module-6-utilstext_normpy-answer-normalization--math-parsing).
* **Architectural Invariants & Cross-Phase Rules:** Strict invariants that all future phases must respect $\to$ [phase_1_foundation.md#9-architectural-invariants--cross-phase-rules](phase_1_foundation.md#9-architectural-invariants--cross-phase-rules).

---

## Verification & Unit Testing

All foundation components are verified via the Phase 1 test suite:

```bash
pytest tests/test_phase1.py -v
```

All 31 unit tests pass with 100% test coverage over Phase 1 deliverables.
