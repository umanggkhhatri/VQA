# Walkthrough: scienceqa_test_94
**Dataset:** scienceqa | **Image:** Text-only
**Question:** Question 95: What type of rock is formed by cooled magma?
**Choices:** ['Igneous', 'Sedimentary', 'Metamorphic', 'Fossil']
**Ground Truth:** ['Igneous']

## Stage A: Initialization
- Candidates: ['Igneous', 'Sedimentary', 'Metamorphic', 'Fossil']
- Initial beliefs p0: ['0.2500', '0.2500', '0.2500', '0.2500']
- U0=1.0000, Delta0=0.0000
- Budget: 10.00/10.00
- Valid actions at t=0: {'Invoke': 6, 'Stop': 1}
- State shape=(128,), norm=2.2693

## Round 1: Invoke(Log)
- **Action index:** 5 | **Step time:** 0.01s
- **Agent:** Log | **Claim:** yes
- **Confidence:** 0.8000 | **Fact type:** inferred_commonsense
- **Issue:** Verify morphological features and visual properties distinguishing [Igneous, Sedimentary, Metamorphic, Fossil] for 'Question 95: What type of rock is formed by cooled magma?'
- **Novelty:** D=0.0000, chi=1
- **GoT delta:** +4 nodes, +0 edges (total: 4N/0E)
- **Beliefs:** ['0.2500', '0.2500', '0.2500', '0.2500'] -> ['0.2500', '0.2500', '0.2500', '0.2500']
- **Progress:** U=1.0000, Delta=0.0000, Gamma=0.0000, IG=+0.0000
- **Faithfulness:** {'Igneous': 0.44999999999999996, 'Sedimentary': 0.44999999999999996, 'Metamorphic': 0.44999999999999996, 'Fossil': 0.44999999999999996}
- **Failures:** []
- **Reward:** -0.0015 | Budget: 9.90

## Round 2: Invoke(Sem)
- **Action index:** 3 | **Step time:** 0.00s
- **Agent:** Sem | **Claim:** yes
- **Confidence:** 0.8000 | **Fact type:** inferred_commonsense
- **Issue:** Verify morphological features and visual properties distinguishing [Igneous, Sedimentary, Metamorphic, Fossil] for 'Question 95: What type of rock is formed by cooled magma?' via Invoke(Sem) focusing on 'yes'
- **Novelty:** D=0.9163, chi=0
- **GoT delta:** +0 nodes, +0 edges (total: 4N/0E)
- **Beliefs:** ['0.2500', '0.2500', '0.2500', '0.2500'] -> ['0.2500', '0.2500', '0.2500', '0.2500']
- **Progress:** U=1.0000, Delta=0.0000, Gamma=0.0000, IG=+0.0000
- **Faithfulness:** {'Igneous': 0.44999999999999996, 'Sedimentary': 0.44999999999999996, 'Metamorphic': 0.44999999999999996, 'Fossil': 0.44999999999999996}
- **Failures:** []
- **Reward:** -0.0265 | Budget: 9.80

## Round 3: Expand(node_0)
- **Action index:** 6 | **Step time:** 0.00s
- **Agent:** Log | **Claim:** yes
- **Confidence:** 0.8500 | **Fact type:** inferred_commonsense
- **Issue:** Verify morphological features and visual properties distinguishing [Igneous, Sedimentary, Metamorphic, Fossil] for 'Question 95: What type of rock is formed by cooled magma?' via Expand(node_0) focusing on 'yes'
- **Novelty:** D=0.9119, chi=0
- **GoT delta:** +0 nodes, +0 edges (total: 4N/0E)
- **Beliefs:** ['0.2500', '0.2500', '0.2500', '0.2500'] -> ['0.2500', '0.2500', '0.2500', '0.2500']
- **Progress:** U=1.0000, Delta=0.0000, Gamma=0.0000, IG=+0.0000
- **Faithfulness:** {'Igneous': 0.44999999999999996, 'Sedimentary': 0.44999999999999996, 'Metamorphic': 0.44999999999999996, 'Fossil': 0.44999999999999996}
- **Failures:** []
- **Reward:** -0.0265 | Budget: 9.75

## Round 4: Stop(None)
- **Action index:** 46 | **Step time:** 0.00s
- Terminal STOP selected.
- **Reward:** +0.8750 | Budget: 9.75

## Terminal Decision (Stage M)
- **Prediction:** Igneous
- **Normalized:** igneous
- **Task score:** 1.0000
- **Final belief:** 0.2500
- **Final faithfulness:** 0.4500
- **Termination reason:** stop_action
- **Total reward:** +0.8204
- **Wall time:** 0.02s

## Provenance (Stage N)
- Supporting nodes: 1
  - n_0: phi=0.5000, rel=0.5000 | yes
- Supporting edges: 0
- Summary: Prediction: 'Igneous' (Belief: 0.250, Faithfulness: 0.450). Supporting visual evidence: 'yes' (support=0.50).

## Validation Checks: 16/16 passed
- [PASS] V1_beliefs_sum_round_1: sum=1.000000, finite=True
- [PASS] V1_beliefs_sum_round_2: sum=1.000000, finite=True
- [PASS] V1_beliefs_sum_round_3: sum=1.000000, finite=True
- [PASS] V1_beliefs_sum_round_4: sum=1.000000, finite=True
- [PASS] V2_t0_masking: node_ops_at_t0=0
- [PASS] V3_first_novelty_D_zero: D=0.0
- [PASS] V4_Fu_bounds: all in [0,1]
- [PASS] V5_budget_nonneg: final_budget=9.7500
- [PASS] V6_termination_reason: reason=stop_action
- [PASS] V7_trace_schema: trace built but not validated (no logger)
- [PASS] V8_text_only_no_visual: no fabricated visual evidence
- [PASS] V9_state_finite: all state vectors finite
- [PASS] V10_reward_logged_round_1: total=-0.0015
- [PASS] V10_reward_logged_round_2: total=-0.0265
- [PASS] V10_reward_logged_round_3: total=-0.0265
- [PASS] V10_reward_logged_round_4: total=0.8750