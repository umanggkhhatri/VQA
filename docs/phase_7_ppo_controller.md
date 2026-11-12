# Phase 7: Hierarchical PPO Controller, Policy Network, and Stage O Mathematical Reward Engine

## 1. Overview & Architectural Role

Phase 7 implements the complete mathematical Reinforcement Learning (RL) training framework specified in **`personal/RL_T.pdf`** (*AMGoT-VQA: Mathematical RL Training Framework - Hierarchical PPO with Potential-Based Reward Shaping and Faithfulness-Aware Optimization*).

In **AMGoT-VQA**, the foundational models (VLM, LLM, Embedder) and specialized reasoning agents are **frozen**. Adaptive control over deliberation is governed exclusively by a trained **Hierarchical Actor-Critic Meta-Controller** $\pi_\theta(a_t \mid s_t)$ optimized via **Proximal Policy Optimization (PPO)** with **Generalized Advantage Estimation (GAE)** and **Potential-Based Reward Shaping (PBRS)**.

```mermaid
flowchart TD
    subgraph EnvInteraction ["Environment Interaction & Rollout Collection"]
        State["State Observation s_t in R^483 (Eq. 2-3)"]
        Mask["Dynamic Action Mask M_t in {0, 1}^47 (Eq. 14-20)"]
        Policy["Hierarchical Policy pi_theta(a_t | s_t) (Eq. 8-12)"]
        Critic["Critic Baseline V_phi(s_t) in R (Eq. 13)"]
        Action["Deliberation Action a_t = (o_t, z_t)"]
        Env["AMGoTEnv: Grounding, GoT, Verifier, Memory"]
        RewardEng["Stage O Reward Engine: r_t (Eq. 21-38)"]
        Buffer["RolloutBuffer: (s_t, a_t, r_t, V_t, log pi_t, d_t, M_t)"]
    end

    subgraph Optimization ["PPO Optimization Loop (Algorithm 1)"]
        GAE["Compute GAE Advantages A_hat_t & Returns R_hat_t (Eq. 40-42)"]
        MiniBatch["Randomized Minibatch Sampling"]
        Ratio["Probability Ratio r_t(theta) (Eq. 44)"]
        SurrLoss["Clipped Surrogate Loss L_CLIP(theta) (Eq. 45)"]
        ValLoss["Critic MSE Loss L_V(phi) (Eq. 46)"]
        Entropy["Entropy Regularization H(pi_theta) (Eq. 47)"]
        GradStep["Adam Step with Gradient Clipping (max_norm=0.5)"]
        Checkpoint["Save Checkpoint & Training Curves JSON"]
    end

    State --> Policy
    State --> Critic
    Mask --> Policy
    Policy --> Action
    Action --> Env
    Env --> RewardEng
    RewardEng --> Buffer
    Critic --> Buffer
    Policy --> Buffer
    Buffer --> GAE
    GAE --> MiniBatch
    MiniBatch --> Ratio
    Ratio --> SurrLoss
    MiniBatch --> ValLoss
    MiniBatch --> Entropy
    SurrLoss --> GradStep
    ValLoss --> GradStep
    Entropy --> GradStep
    GradStep --> Checkpoint
```

---

## 2. Complete State Vector Representation ($d_s = 483$)

Conforming strictly to §2 (Eq. 2-3) and Table 4 of `RL_T.pdf`, the full controller state vector $s_t$ has dimension $d_s = 483$, assembled by concatenating 7 modular representations:

$$s_t = [x_0 \, (256); \; p_t \, (8); \; g_t \, (128); \; F_t \, (8); \; h_t \, (64); \; u_t \, (10); \; m_t \, (9)] \in \mathbb{R}^{483}$$

| Sub-Vector | Dimension | Mathematical Definition | Source Module |
|---|:---:|---|---|
| $x_0$ | $256$ | Truncated Sentence-BERT embedding of $[Q \mathbin{\Vert} C_1 \mathbin{\Vert} \dots \mathbin{\Vert} C_K]$ | `StateEncoder._encode_question_context` |
| $p_t$ | $8$ | Candidate belief distribution: $p_i^{(t)} = \operatorname{softmax}(z_i^{(t)} / \tau)$, zero-padded to $K_{\max}=8$ | `StateEncoder._encode_beliefs` |
| $g_t$ | $128$ | GoT graph summary: $[\|V_t\|, \|E_t\|, \bar{R}_t, \text{type counts (4)}, \text{top-10 node reliabilities}, e_{\text{graph}} (111)]$ | `StateEncoder._encode_graph` |
| $F_t$ | $8$ | Candidate faithfulness vector: $F_i^{(t)} \in [0, 1]$, zero-padded to $K_{\max}=8$ | `StateEncoder._encode_faithfulness` |
| $h_t$ | $64$ | Failure memory & action history summary: $[n_{\text{fail}}, n_{\text{red}}, n_{\text{vfail}}, \text{recency-weighted op frequencies}, e_{\text{fail}} (54)]$ | `StateEncoder._encode_history` |
| $u_t$ | $10$ | Deliberation progress & uncertainty: $[U_t, \Delta_t, \Gamma_t, IG_t, D_t, \chi_t, t/T_{\max}, B_t/B_0, \Delta B_t, \Delta U_t]$ | `StateEncoder._encode_progress` |
| $m_t$ | $9$ | Observation metadata: $[\mathbb{I}_{\text{visual}}, K/8, |\mathcal{V}_{\text{active}}|/10, \operatorname{Var}(p_t), \operatorname{Var}(F_t), \text{margin}_{1,2}, \text{margin}_{2,3}, \text{budget fraction}, \text{round fraction}]$ | `StateEncoder._encode_metadata` |

> [!NOTE]
> `StateEncoder` maintains full backwards compatibility with Phase 6: passing `fixed_dim=128` encodes the 128-D vector, while `fixed_dim=483` (or calling `encode_483`) encodes the complete 483-D vector. `HierarchicalActorCritic` auto-zero-pads any lower-dimensional input to guarantee seamless interoperability.

---

## 3. Hierarchical Actor-Critic Neural Architecture

Conforming strictly to §3 (Eq. 6-13) of `RL_T.pdf`:

### 3.1 Shared State Encoder MLP
The state vector $s_t \in \mathbb{R}^{483}$ is processed by a shared two-layer MLP with hidden dimension $d_h = 256$:
$$h_t^{(1)} = \operatorname{ReLU}(W_1 s_t + b_1), \quad W_1 \in \mathbb{R}^{256 \times 483}, \; b_1 \in \mathbb{R}^{256}$$
$$h_t = \operatorname{ReLU}(W_2 h_t^{(1)} + b_2), \quad W_2 \in \mathbb{R}^{256 \times 256}, \; b_2 \in \mathbb{R}^{256}$$

### 3.2 Masked Operation Policy Head
The operation policy $\pi_\theta^o(o \mid s_t)$ selects one of 6 high-level operations:
$$l_t^o = W_o h_t + b_o \in \mathbb{R}^6$$
$$\pi_\theta^o(o \mid s_t) = \frac{m_t^o(o) \exp(l_t^o(o))}{\sum_{o'=1}^6 m_t^o(o') \exp(l_t^o(o'))}$$
where $m_t^o(o) \in \{0, 1\}$ is the dynamic operation mask.

### 3.3 Conditional Target Policy Scoring
Given selected operation $o$, target candidates $z \in \mathcal{Z}(o)$ are scored via attention-style projection with learned embeddings $e_o, e_z \in \mathbb{R}^{128}$:
$$u_t(o, z) = v^\top \tanh(W_s h_t + W_z e_z + W_e e_o), \quad v, W_s, W_z, W_e \in \mathbb{R}^{128}$$
$$\pi_\theta^z(z \mid s_t, o) = \frac{\exp(u_t(o, z))}{\sum_{z' \in \mathcal{Z}(o)} \exp(u_t(o, z'))}$$

### 3.4 Joint Hierarchical Probability
The joint log-probability of composite action $a_t = (o_t, z_t)$ factorizes cleanly:
$$\log \pi_\theta(a_t \mid s_t) = \log \pi_\theta^o(o_t \mid s_t) + \log \pi_\theta^z(z_t \mid s_t, o_t)$$

### 3.5 Critic Value Head
The state-value baseline $V_\phi(s_t)$ is parameterized as a linear readout:
$$V_\phi(s_t) = W_v h_t + b_v \in \mathbb{R}$$

---

## 4. Stage O Mathematical Reward Engine

Conforming strictly to §4 (Eq. 21-38) of `RL_T.pdf`:

```mermaid
flowchart LR
    Correctness["Potential-Based Shaping: lambda_s [gamma Phi(S_{t+1}) - Phi(S_t)] (Phi(S_term)=0)"]
    Faithfulness["Belief-Weighted Faithfulness: lambda_f * m * Delta F_bar_t"]
    Reliability["Graph Reliability: lambda_g * Delta R_bar_t"]
    InfoGain["Information Gain: lambda_u * IG_t"]
    ComputeCost["Normalized Cost: -lambda_c * c_t"]
    Redundancy["Redundancy Penalty: -lambda_d * (1 - chi_{t+1})"]
    VerifyPenalty["Verification Failure: -lambda_v * v_t"]
    TerminalBonus["Terminal Accuracy & Faithfulness: R_T = A_T + lambda_TF * m * A_T * F_{y*}"]

    Correctness --> StepReward["r_t: Complete Stage O Reward (Eq. 38)"]
    Faithfulness --> StepReward
    Reliability --> StepReward
    InfoGain --> StepReward
    ComputeCost --> StepReward
    Redundancy --> StepReward
    VerifyPenalty --> StepReward
    TerminalBonus --> StepReward
```

### 4.1 Potential-Based Reward Shaping (PBRS)
To guarantee policy invariance under reward transformation (Ng et al., 1999), correctness shaping uses the expected accuracy potential:
$$\Phi(S_t) = \sum_{i=1}^K p_i^{(t)} q_i, \quad q_i = \operatorname{Score}(C_i, Y)$$
$$r_t^{\text{shape}} = \lambda_s \left[ \gamma \Phi(S_{t+1}) - \Phi(S_t) \right]$$
**Absorbing State Terminal Invariant (Eq. 24):** Upon entering the terminal state $S_{\text{terminal}}$, the absorbing next-state potential is strictly zero:
$$\Phi(S_{\text{terminal}}) \triangleq 0 \implies r_T^{\text{shape}} = -\lambda_s \Phi(S_T)$$

### 4.2 Belief-Weighted Faithfulness Improvement
Tracks progress in grounding candidate hypotheses against image pixels:
$$\bar{F}_t = \sum_{i=1}^K p_i^{(t)} F_i^{(t)}$$
$$\Delta \bar{F}_t = \bar{F}_{t+1} - \bar{F}_t$$
$$r_t^{\text{faith}} = \lambda_f \cdot m \cdot \Delta \bar{F}_t$$
where $m \in \{0, 1\}$ is the visual mask ($m=1$ for multimodal questions; $m=0$ for text-only questions such as MATH).

### 4.3 Graph Reliability Gain
Tracks global quality of admitted GoT hypotheses:
$$\bar{R}_t = \frac{1}{|\mathcal{V}_t|} \sum_{u \in \mathcal{V}_t} R_u^{(t)}$$
$$r_t^{\text{rel}} = \lambda_g \left[ \bar{R}_{t+1} - \bar{R}_t \right]$$

### 4.4 Information Gain
Tracks reduction in candidate belief uncertainty:
$$IG_t = U(p_t) - U(p_{t+1})$$
$$r_t^{\text{info}} = \lambda_u \cdot IG_t$$

### 4.5 Normalized Computational Cost
Penalizes tool execution latency and token consumption:
$$c_t = \frac{1}{2} \min\left(1, \frac{n_{\text{call}}}{3}\right) + \frac{1}{2} \min\left(1, \frac{n_{\text{tok}}}{1500}\right)$$
For `Stop`, $c_t = 0$.

### 4.6 Redundancy and Verification Penalties
$$r_t^{\text{red}} = -\lambda_d (1 - \chi_{t+1})$$
$$v_t = \frac{|\mathcal{V}_{\text{new}} \cap \mathcal{V}_{\text{bad}}|}{\max(1, |\mathcal{V}_{\text{new}}|)}, \quad r_t^{\text{ver}} = -\lambda_v \cdot v_t$$

### 4.7 Terminal Reward
Evaluated upon episode termination:
$$R_T = A_T + \lambda_{TF} \cdot m \cdot A_T \cdot F_{y^*}^{(T)}$$
where $A_T = \operatorname{Score}(y^*, Y) \in [0, 1]$.

### 4.8 Complete Step Reward (Eq. 38)
$$r_t = r_t^{\text{shape}} + \lambda_f m \Delta \bar{F}_t + \lambda_g \Delta \bar{R}_t + \lambda_u IG_t - \lambda_c c_t - \lambda_d (1 - \chi_{t+1}) - \lambda_v v_t + \mathbb{I}(t = T) R_T$$

All components are tracked individually in `RewardBreakdown`.

---

## 5. PPO Optimization Algorithm with GAE

Conforming strictly to §5 and Algorithm 1 of `RL_T.pdf`:

### 5.1 Generalized Advantage Estimation (GAE)
$$\delta_t = r_t + \gamma (1 - d_t) V_\phi(s_{t+1}) - V_\phi(s_t)$$
$$\hat{A}_t = \sum_{l=0}^{T - 1 - t} (\gamma \lambda)^l \delta_{t+l}$$
$$\hat{R}_t = \hat{A}_t + V_\phi(s_t)$$
Advantages are normalized across each batch: $\hat{A}_t \leftarrow \frac{\hat{A}_t - \mu(\hat{A})}{\sigma(\hat{A}) + 10^{-8}}$.

### 5.2 Clipped Surrogate Objective
$$r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)} = \exp(\log \pi_\theta(a_t \mid s_t) - \log \pi_{\theta_{\text{old}}}(a_t \mid s_t))$$
$$L_{\text{CLIP}}(\theta) = -\hat{\mathbb{E}}_t \left[ \min\left( r_t(\theta) \hat{A}_t, \, \operatorname{clip}(r_t(\theta), 1 - \epsilon_p, 1 + \epsilon_p) \hat{A}_t \right) \right]$$

### 5.3 Critic MSE Loss
$$L_V(\phi) = \frac{1}{2} \hat{\mathbb{E}}_t \left[ (V_\phi(s_t) - \hat{R}_t)^2 \right]$$

### 5.4 Entropy Regularization & Total Multi-Task Loss
$$H(\pi_\theta) = \hat{\mathbb{E}}_t \left[ -\sum_{a} \pi_\theta(a \mid s_t) \log \pi_\theta(a \mid s_t) \right]$$
$$L_{\text{total}}(\theta, \phi) = L_{\text{CLIP}}(\theta) + c_v L_V(\phi) - c_H H(\pi_\theta)$$

---

## 6. Recommended Hyperparameters

Conforming to Tables 2 and 3 of `RL_T.pdf`:

| Parameter | Symbol | Value | Description |
|---|:---:|:---:|---|
| Discount factor | $\gamma$ | $0.99$ | RL future reward discounting |
| GAE parameter | $\lambda$ | $0.95$ | Bias-variance trade-off in GAE |
| PPO clip range | $\epsilon_p$ | $0.20$ | Policy ratio clipping threshold |
| Value loss coefficient | $c_v$ | $0.50$ | Weight for critic MSE loss |
| Entropy coefficient | $c_H$ | $0.01$ | Exploration bonus regularizer |
| Gradient clip norm | - | $0.50$ | Maximum gradient $\ell_2$ norm |
| Actor learning rate | $\alpha_\theta$ | $3 \times 10^{-4}$ | Adam learning rate for policy head |
| Critic learning rate | $\alpha_\phi$ | $1 \times 10^{-3}$ | Adam learning rate for critic head |
| PPO epochs | $K_{\text{epochs}}$ | $4$ | Optimization passes per rollout |
| Minibatch size | $M$ | $32$ | PPO minibatch size |
| Shaping coefficient | $\lambda_s$ | $0.50$ | Potential-based shaping scale |
| Faithfulness gain coeff | $\lambda_f$ | $0.05$ | Multi-modal faithfulness improvement weight |
| Graph reliability coeff | $\lambda_g$ | $0.01$ | GoT node reliability weight |
| Information gain coeff | $\lambda_u$ | $0.01$ | Shannon entropy reduction weight |
| Computational cost coeff | $\lambda_c$ | $0.03$ | Token/call resource penalty weight |
| Redundancy penalty coeff | $\lambda_d$ | $0.02$ | Duplicate issue penalty weight |
| Verifier penalty coeff | $\lambda_v$ | $0.05$ | Contradicted evidence penalty weight |
| Terminal faithfulness bonus | $\lambda_{TF}$ | $0.15$ | Correct & faithful final answer reward |

---

## 7. Dual-Import Structure

Phase 7 maintains 100% dual-import parity across the codebase:

```python
# Primary package imports
from amgot_vqa.controller import (
    HierarchicalActorCritic,
    ActorCriticPolicy,
    RewardEngine,
    RewardBreakdown,
    PPOTrainer,
    RolloutBuffer,
    STATE_DIM_483,
)

# Root convenience forwarding wrappers
from controller import (
    HierarchicalActorCritic,
    ActorCriticPolicy,
    RewardEngine,
    RewardBreakdown,
    PPOTrainer,
    RolloutBuffer,
    STATE_DIM_483,
)
```

---

## 8. Verification & Test Suite

Phase 7 includes 28 dedicated unit and cross-phase integration tests, bringing the complete repository suite to **171 tests**:

1. **`tests/test_reward.py` (11 tests):**
   - Correctness potential computation and candidate scoring across benchmarks
   - Non-terminal potential-based reward shaping $r_t^{\text{shape}}$
   - Strict absorbing terminal zero-potential invariant $\Phi(S_{\text{terminal}}) \equiv 0$
   - Multi-modal faithfulness gain and visual mask $m=0$ for text-only questions
   - Normalized computational cost, redundancy penalty, and verification failure penalties
   - Terminal reward bonus and backward-compatible `action_cost` aliases
2. **`tests/test_policy.py` (9 tests):**
   - 483-D state tensor processing and 128-D backward-compatible auto-padding
   - Shared MLP encoder representation ($h_t \in \mathbb{R}^{256}$)
   - Critic baseline estimation $V_\phi(s_t)$
   - Dynamic action masking: masked actions receive 0.0 sampling probability
   - Deterministic vs. stochastic action sampling
   - Hierarchical operation masking and conditional target scoring
   - Action evaluation: values, log-probs, and entropy
   - Checkpoint serialization and deserialization (`save_checkpoint`, `load_checkpoint`)
3. **`tests/test_ppo_training.py` (6 tests):**
   - Rollout buffer storage and transition retrieval
   - GAE calculation ($\delta_t$, $\hat{A}_t$, $\hat{R}_t$) and advantage normalization
   - Minibatch generator tensor shapes and permutations
   - `PPOTrainer.collect_rollout` execution in `AMGoTEnv`
   - `PPOTrainer.train_step` parameter gradient updates and loss logging
   - Full training run saving `checkpoint_best.pt`, `checkpoint_final.pt`, and `training_curves.json`
4. **`tests/test_integration_phase7.py` (2 tests):**
   - Dual-import identity parity test
   - Closed-loop training on multimodal sample $\to$ checkpoint save $\to$ reload into fresh policy $\to$ multi-round inference $\to$ terminal decision $\to$ provenance explanation $\to$ §17 schema validation via `validate_trace_dict`.

---

## 9. Personal Execution Guide

Run tests personally using the test runner script or pytest:

```bash
# 1. Run all Phase 7 tests (26 unit + 2 integration = 28 tests)
./run_tests.sh 7
# or
PYTHONPATH=.:src pytest tests/test_reward.py tests/test_policy.py tests/test_ppo_training.py tests/test_integration_phase7.py -v

# 2. Run all 171 tests across all phases (1 through 7)
./run_tests.sh all
# or
python scripts/run_all_tests.py

# 3. Launch PPO Controller Training CLI
python -m amgot_vqa.controller.train_controller --config configs/ppo.yaml --episodes 10 --out-dir results/checkpoints/phase7
# or via root wrapper:
python controller/train_controller.py --episodes 10
```

