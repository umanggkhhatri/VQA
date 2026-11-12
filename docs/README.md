# AMGoT-VQA Documentation

Welcome to the technical documentation repository for **AMGoT-VQA** (*RL-Guided Adaptive Multi-Agent Graph-of-Thought Reasoning for Faithful Visual Question Answering*).

---

## Documentation Index

| Document | Phase | Status | Description |
|---|---|:---:|---|
| [Phase 1: Foundation](phase_1_foundation.md) | Phase 1 | ✅ Complete | Full technical specification of runtime dataclasses, configuration schema, dataset loaders, official scorers, trace logging, and answer normalization. |
| [Phase 2: Backbones & Baselines](phase_2_backbones.md) | Phase 2 | ✅ Complete | Unified VLM, LLM, and Embedder model wrappers with frozen direct-answering baseline runner. |
| [Phase 3: Agents & MVKB](phase_3_agents_mvkb.md) | Phase 3 | ✅ Complete | Specialized reasoning capabilities, Multi-View Knowledge Base, and evidence grounding. |
| [Phase 4: Graph-of-Thought](phase_4_got_propagation.md) | Phase 4 | ✅ Complete | Relational GoT graph, novelty admission gate, logit-space signed relational propagation, and dominant supporting subgraph extraction. |
| [Phase 5: Verifier & Failure Memory](phase_5_verifier_failure_memory.md) | Phase 5 | ✅ Complete | Cross-modal visual judge, faithfulness feedback, candidate faithfulness fusion, and persistent failure memory. |
| [Phase 6: RL Environment](phase_6_rl_env.md) | Phase 6 | ✅ Complete | Gymnasium environment `AMGoTEnv`, factorized action space, dynamic action masking, 128-D state encoder, terminal log-space fusion, and provenance generator. |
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

### Phase 3 Deliverables
* **Stage A Initialization:** Strongly-typed initial deliberation state with stable candidate distribution $p_0$, Shannon entropy $U_0$, and margin $\Delta_0$ $\to$ [phase_3_agents_mvkb.md#21-stage-a-initialization-pipelineinitializepy](phase_3_agents_mvkb.md#21-stage-a-initialization-pipelineinitializepy).
* **6 Specialized Reasoning Agents:** Role-conditioned agent team ($A_{vis}, A_{spa}, A_{cnt}, A_{sem}, A_{com}, A_{log}$) with strict visual vs. commonsense fact separation $\to$ [phase_3_agents_mvkb.md#22-the-6-specialized-reasoning-agents-agentsspecializedpy--agentspromptspy](phase_3_agents_mvkb.md#22-the-6-specialized-reasoning-agents-agentsspecializedpy--agentspromptspy).
* **Evidence Grounding Pipeline:** Four-stage operator chain (`f_issue`, `f_ground`, `f_select`, `f_sup`) producing bounded local support $\phi \in [0, 1]$ $\to$ [phase_3_agents_mvkb.md#23-evidence-grounding-pipeline-pipelinegroundingpy](phase_3_agents_mvkb.md#23-evidence-grounding-pipeline-pipelinegroundingpy).
* **Multi-View Knowledge Base (MVKB):** Persistent structured deliberation notebook storing all evidence tuples across rounds $\to$ [phase_3_agents_mvkb.md#24-multi-view-knowledge-base-memorymvkbpy](phase_3_agents_mvkb.md#24-multi-view-knowledge-base-memorymvkbpy).

### Phase 4 Deliverables
* **Novelty Admission Gate:** Stage F gate tracking historical issue memory $R_t$, filtering duplicate and irrelevant issues, preserving all in MVKB $\to$ [phase_4_got_propagation.md#21-stage-f-novelty-admission-gate](phase_4_got_propagation.md#21-stage-f-novelty-admission-gate).
* **Graph-of-Thought (GoT):** NetworkX-backed reasoning graph $G_t = (\mathcal{V}_t, \mathcal{E}_t)$ with indexed candidate associations and serialization $\to$ [phase_4_got_propagation.md#32-gotgraphpy-srcamgot_vqagotgraphpy](phase_4_got_propagation.md#32-gotgraphpy-srcamgot_vqagotgraphpy).
* **Relation Estimator:** Classifies relational dependencies into `SUP`, `CON`, `REF`, `IND` with signed edge weights ($+1, -1, +\lambda_r, 0$) $\to$ [phase_4_got_propagation.md#22-relational-dependency-estimation](phase_4_got_propagation.md#22-relational-dependency-estimation).
* **Signed Relational Propagation:** Logit-space message passing $\tilde{\phi}_u = \sigma(\text{logit}(\phi_u) + M_u)$ and candidate belief refinement $p_{t+1} = \text{Softmax}(z_{t+1}/\tau)$ $\to$ [phase_4_got_propagation.md#23-logit-space-signed-relational-propagation](phase_4_got_propagation.md#23-logit-space-signed-relational-propagation).
* **Path Selector:** Dominant supporting subgraph extraction per candidate with safe fallback $\to$ [phase_4_got_propagation.md#24-dominant-supporting-path-extraction](phase_4_got_propagation.md#24-dominant-supporting-path-extraction).

### Phase 5 Deliverables
* **Cross-Modal Visual Judge:** Evaluates visual support $V_u$ and visual contradiction $C_u$ against image pixels with text-only safety (MATH) $\to$ [phase_5_verifier_failure_memory.md#21-visual-support-v_u-and-visual-contradiction-c_u](phase_5_verifier_failure_memory.md#21-visual-support-v_u-and-visual-contradiction-c_u).
* **Node & Candidate Faithfulness:** Evaluates $F_u = \text{clip}(V_u - \lambda_c C_u, 0, 1)$, emits failure descriptors below $\tau_f$, and fuses candidate faithfulness $F_i$ with safe empty-path fallback $\to$ [phase_5_verifier_failure_memory.md#22-node-faithfulness-f_u-and-failure-detection](phase_5_verifier_failure_memory.md#22-node-faithfulness-f_u-and-failure-detection).
* **Persistent Failure Memory ($F_{\text{mem}}$):** Enforces selective update invariant ($\chi=0$ or verification failures) to store undesirable reasoning without polluting history $\to$ [phase_5_verifier_failure_memory.md#24-persistent-failure-memory-selective-update-invariant-15-case-9](phase_5_verifier_failure_memory.md#24-persistent-failure-memory-selective-update-invariant-15-case-9).

### Phase 6 Deliverables
* **Factorized Action Space & Dynamic Masking:** 47 discrete actions with strict $t=0$ masking and budget exhaustion handling $\to$ [phase_6_rl_env.md#23-factorized-action-space--dynamic-masking-stage-b](phase_6_rl_env.md#23-factorized-action-space--dynamic-masking-stage-b).
* **Deliberation Progress Indicators:** Normalized entropy $U_t$, margin $\Delta_t$, total variation shift $\Gamma_t$, and information gain $IG_t$ $\to$ [phase_6_rl_env.md#21-deliberation-progress-indicators-stage-d--i](phase_6_rl_env.md#21-deliberation-progress-indicators-stage-d--i).
* **Fixed-Dimensional State Observation ($s_t \in \mathbb{R}^{128}$):** Fixed-dim neural observation vector assembling multimodal features, beliefs, progress, graph summary, faithfulness, and failure memory without NaNs $\to$ [phase_6_rl_env.md#22-fixed-dimensional-state-observation-vector-s_t-in-mathbbr128-stage-l](phase_6_rl_env.md#22-fixed-dimensional-state-observation-vector-s_t-in-mathbbr128-stage-l).
* **Gymnasium-Compatible Deliberation Environment (`AMGoTEnv`):** Closed-loop deliberation MDP with dense multi-component reward decomposition $\to$ [phase_6_rl_env.md#24-dense-multi-component-reward-engine](phase_6_rl_env.md#24-dense-multi-component-reward-engine).
* **Terminal Decision & Provenance Explanation:** Log-space belief-faithfulness fusion ($y^*$) and §17 structured JSON explanation generator $\to$ [phase_6_rl_env.md#25-stage-m-log-space-belief-faithfulness-fusion](phase_6_rl_env.md#25-stage-m-log-space-belief-faithfulness-fusion).

---

## Verification & Unit Testing

All components are verified via the Phase 1 through Phase 6 test suites:

```bash
# Run full suite (143 tests)
./run_tests.sh all
# or
PYTHONPATH=.:src pytest tests/ -v

# Run individual test suites
pytest tests/test_phase1.py -v
pytest tests/test_phase2.py -v
pytest tests/test_phase3_unit.py -v
pytest tests/test_got.py tests/test_novelty.py -v
pytest tests/test_verifier.py -v
pytest tests/test_action_mask.py tests/test_state_encoder.py tests/test_env_smoke.py -v
pytest tests/test_integration_phase6.py -v
```

All 143 unit, smoke, and cross-phase integration tests pass with 100% test coverage over deliverables.
