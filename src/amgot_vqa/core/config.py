"""
Configuration loader and strict schema validator for AMGoT-VQA.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from dataclasses import dataclass, field, asdict, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Union

import yaml


@dataclass
class GeneralConfig:
    seed: int = 42
    config_version: str = "1.0.0"


@dataclass
class ModelsConfig:
    vlm_choice: str = "blip2_3b"
    llm_model: str = "Qwen/Qwen2.5-3B-Instruct"
    embed_model: str = "all-MiniLM-L6-v2"
    load_in_8bit: bool = True
    device: str = "auto"


@dataclass
class ReasoningConfig:
    K: int = 5
    T_max: int = 5
    tau: float = 0.3
    epsilon: float = 0.3
    eta: float = 0.85
    num_issues: int = 1
    initial_budget: float = 10.0


@dataclass
class NoveltyConfig:
    tau_d: float = 0.75
    tau_r: float = 0.3


@dataclass
class GoTConfig:
    lambda_r: float = 0.5
    min_relation_conf: float = 0.5
    max_comparison_pairs: int = 10


@dataclass
class VerifierConfig:
    alpha: float = 0.6
    delta: float = 0.15
    tau_f: float = 0.5
    lambda_c: float = 1.0


@dataclass
class RewardConfig:
    # RL_T.pdf Table 2: Reward shaping coefficients
    lambda_s: float = 0.50        # Potential-based shaping
    lambda_f: float = 0.05        # Faithfulness improvement
    lambda_g: float = 0.01        # Graph reliability improvement
    lambda_u: float = 0.01        # Information gain
    lambda_c: float = 0.03        # Computational cost penalty
    lambda_d: float = 0.02        # Redundancy penalty
    lambda_v: float = 0.05        # Verification failure penalty
    lambda_tf: float = 0.15       # Terminal faithfulness bonus
    gamma: float = 0.99           # Discount factor
    # Legacy fields (kept for backward compat)
    lambda_ig: float = 1.0
    lambda_r: float = 0.5
    cost_invoke: float = 0.1
    cost_expand: float = 0.05
    cost_compare: float = 0.05
    cost_revise: float = 0.05
    cost_verify: float = 0.05
    cost_stop: float = 0.0
    penalty_redundancy: float = 0.2
    penalty_verifier_fail: float = 0.3


@dataclass
class TerminalConfig:
    eta_belief_faith: float = 0.5


@dataclass
class DatasetConfig:
    name: str = "scienceqa"
    split: str = "test"
    max_samples: int = 50
    data_dir: str = "data"


@dataclass
class PathsConfig:
    out_dir: str = "results"
    checkpoint_dir: str = "results/checkpoints"
    trace_dir: str = "outputs/traces"


@dataclass
class PPOConfig:
    lr: float = 0.0003                 # Single learning rate per RL_T.pdf Table 3
    lr_actor: float = 0.0003           # Backward compat (aligned to lr)
    lr_critic: float = 0.0003          # Backward compat (aligned to lr)
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    entropy_coeff: float = 0.01
    vf_coeff: float = 0.5
    max_grad_norm: float = 0.5
    rollout_batch_size: int = 256      # RL_T.pdf Table 3: 256 transitions per rollout
    batch_size: int = 64               # RL_T.pdf Table 3: minibatch size = 64
    ppo_epochs: int = 4
    max_episodes: int = 1000


@dataclass
class AppConfig:
    """Master configuration object containing all system hyperparameters."""
    general: GeneralConfig = field(default_factory=GeneralConfig)
    models: ModelsConfig = field(default_factory=ModelsConfig)
    reasoning: ReasoningConfig = field(default_factory=ReasoningConfig)
    novelty: NoveltyConfig = field(default_factory=NoveltyConfig)
    got: GoTConfig = field(default_factory=GoTConfig)
    verifier: VerifierConfig = field(default_factory=VerifierConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    terminal: TerminalConfig = field(default_factory=TerminalConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    ppo: Optional[PPOConfig] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert entire config to a dictionary."""
        d = asdict(self)
        if self.ppo is None:
            d.pop("ppo", None)
        return d

    def compute_hash(self) -> str:
        """Deterministic SHA256 hash for provenance and reproducibility."""
        serialized = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]


_SECTION_CLASSES: Dict[str, Any] = {
    "general": GeneralConfig,
    "models": ModelsConfig,
    "reasoning": ReasoningConfig,
    "novelty": NoveltyConfig,
    "got": GoTConfig,
    "verifier": VerifierConfig,
    "reward": RewardConfig,
    "terminal": TerminalConfig,
    "dataset": DatasetConfig,
    "paths": PathsConfig,
    "ppo": PPOConfig,
}


def _get_valid_fields(cls: Any) -> Set[str]:
    return {f.name for f in fields(cls)}


def _validate_and_build_section(section_name: str, section_dict: Dict[str, Any]) -> Any:
    cls = _SECTION_CLASSES[section_name]
    valid_fields = _get_valid_fields(cls)
    
    for key in section_dict.keys():
        if key not in valid_fields:
            raise ValueError(
                f"Strict schema validation failed: Unknown configuration key '{key}' "
                f"in section '{section_name}'. Allowed keys: {sorted(list(valid_fields))}"
            )
            
    return cls(**section_dict)


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge override into base."""
    merged = copy.deepcopy(base)
    for k, v in override.items():
        if k in merged and isinstance(merged[k], dict) and isinstance(v, dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged


def load_raw_yaml(path: Union[str, Path]) -> Dict[str, Any]:
    """Load YAML file with support for `_base_` inheritance."""
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    if not isinstance(data, dict):
        raise ValueError(f"YAML configuration root must be a mapping, got {type(data).__name__}")

    if "_base_" in data:
        base_rel_path = data.pop("_base_")
        base_path = (path.parent / base_rel_path).resolve()
        base_data = load_raw_yaml(base_path)
        data = _deep_merge(base_data, data)

    return data


def validate_config_dict(raw: Dict[str, Any]) -> AppConfig:
    """Validate dictionary strictly against AppConfig schema and return AppConfig."""
    if not isinstance(raw, dict):
        raise ValueError(f"Configuration must be a dictionary, got {type(raw).__name__}")

    allowed_sections = set(_SECTION_CLASSES.keys()) | {"_base_"}
    
    # Check for invalid top-level keys
    for key in raw.keys():
        if key not in allowed_sections:
            raise ValueError(
                f"Strict schema validation failed: Unknown top-level configuration section '{key}'. "
                f"Allowed sections: {sorted(list(allowed_sections))}"
            )

    kwargs: Dict[str, Any] = {}
    for section_name, section_cls in _SECTION_CLASSES.items():
        if section_name in raw:
            sec_val = raw[section_name]
            if sec_val is None and section_name == "ppo":
                kwargs[section_name] = None
            elif not isinstance(sec_val, dict):
                raise ValueError(
                    f"Configuration section '{section_name}' must be a mapping, got {type(sec_val).__name__}"
                )
            else:
                kwargs[section_name] = _validate_and_build_section(section_name, sec_val)
        else:
            if section_name != "ppo":
                kwargs[section_name] = section_cls()
            else:
                kwargs[section_name] = None

    # Extra numerical bounds validation
    app_cfg = AppConfig(**kwargs)
    _validate_bounds(app_cfg)
    return app_cfg


def _validate_bounds(cfg: AppConfig) -> None:
    """Validate specific semantic range invariants."""
    if cfg.reasoning.K <= 0:
        raise ValueError(f"reasoning.K must be positive, got {cfg.reasoning.K}")
    if cfg.reasoning.T_max <= 0:
        raise ValueError(f"reasoning.T_max must be positive, got {cfg.reasoning.T_max}")
    if not (0.0 <= cfg.novelty.tau_d <= 1.0):
        raise ValueError(f"novelty.tau_d must be in [0, 1], got {cfg.novelty.tau_d}")
    if not (0.0 <= cfg.novelty.tau_r <= 1.0):
        raise ValueError(f"novelty.tau_r must be in [0, 1], got {cfg.novelty.tau_r}")
    if not (0.0 <= cfg.verifier.alpha <= 1.0):
        raise ValueError(f"verifier.alpha must be in [0, 1], got {cfg.verifier.alpha}")
    if not (0.0 <= cfg.verifier.tau_f <= 1.0):
        raise ValueError(f"verifier.tau_f must be in [0, 1], got {cfg.verifier.tau_f}")


def load_config(path_or_dict: Union[str, Path, Dict[str, Any]]) -> AppConfig:
    """
    Main entrypoint: load and validate configuration from a YAML file path or dictionary.
    Strictly rejects unrecognized keys.
    """
    if isinstance(path_or_dict, (str, Path)):
        raw_dict = load_raw_yaml(path_or_dict)
    elif isinstance(path_or_dict, dict):
        raw_dict = copy.deepcopy(path_or_dict)
    else:
        raise TypeError(f"Expected str, Path, or dict, got {type(path_or_dict).__name__}")

    return validate_config_dict(raw_dict)
