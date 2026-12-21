# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass, field
from typing import Any, Optional

from verl.base_config import BaseConfig
from verl.workers.config.rollout_correction import RolloutCorrectionConfig

__all__ = ["AlgoConfig", "FilterGroupsConfig", "KLControlConfig", "LengthControlConfig", "RolloutCorrectionConfig"]


@dataclass
class KLControlConfig(BaseConfig):
    """Configuration for KL control.

    The inheritance from BaseConfig provides omegaconf.DictConfig-like interface for a dataclass config.

    Args:
        type (str): Type of KL control. Can be "fixed" or "adaptive".
        kl_coef (float): Initial coefficient for KL penalty.
        horizon (int): Horizon value for adaptive controller.
        target_kl (float): Target KL divergence for adaptive controller.
    """

    type: str = "fixed"
    kl_coef: float = 0.001
    horizon: int = 10000
    target_kl: float = 0.1


@dataclass
class FilterGroupsConfig(BaseConfig):
    """Configuration for filter groups (used in DAPO and Entropy).

    The inheritance from BaseConfig provides omegaconf.DictConfig-like interface for a dataclass config.

    Args:
        enable (bool): Whether to enable filter groups.
        metric (Optional[str]): Metric to use for filtering. "reward" selects the canonical pre-KL reward from
            rm_scores; "acc", "score", "seq_reward", etc. select a reward_extra_info field.
        max_num_gen_batches (int): Non-positive values mean no upper limit.
        max_inflight_gen_batches (int): Maximum Sync DAPO prompt batches concurrently pending or running,
            measured in ``data.train_batch_size`` units.
    """

    enable: bool = False
    metric: Optional[str] = None
    max_num_gen_batches: int = 0
    max_inflight_gen_batches: int = 1


@dataclass
class LengthControlConfig(BaseConfig):
    """Configuration for v10 surgical cut-pass exclusion and Kimi K2.5 SR-gated group-relative length shaping.

    All features default to disabled (100% backward-compatible).
    """

    exclude_cut_passes: bool = False
    cut_pass_reward_threshold: float = 0.5
    enable_group_rel_shaping: bool = False
    sr_gate_threshold: float = 0.50
    group_rel_max_penalty: float = 0.25
    group_rel_percentile: float = 50.0
    group_rel_spread_floor: int = 8000
    min_pass_reward: float = 0.60
    toggle_period_steps: int = 0
    length_weighted_baseline: bool = False
    clip_pass_advantage_zero: bool = False
    rebalance_pos_neg_token_mass: bool = False
    pass_len_power_beta: float = 0.0
    pass_len_anchor_percentile: float = 25.0
    turn_spike_max_penalty: float = 0.0
    turn_spike_threshold: float = 2000.0
    turn_spike_scale: float = 6000.0
    adv_tpt_beta: float = 0.0
    adv_mean_excess_thresh: float = 1500.0
    adv_mean_excess_scale: float = 0.0
    adv_ep_len_alpha: float = 0.0
    adv_ep_len_percentile: float = 15.0
    adv_turn_thresh: float = 1200.0
    adv_turn_scale: float = 0.0
    adv_max_turns_cap: float = 32.0
    adv_max_turns_scale: float = 0.0
    dapo_overlong_max_len: int = 124928
    dapo_overlong_buffer_len: int = 30000
    dapo_overlong_penalty_factor: float = 0.0
    mimo_len_max_penalty: float = 0.0
    mimo_len_min_passes: int = 3
    mimo_len_anchor_percentile: float = 25.0
    mimo_len_slack: float = 0.20
    mimo_len_scale: float = 1.00

    def __post_init__(self):
        if not (0.0 <= self.sr_gate_threshold <= 1.0):
            raise ValueError(f"sr_gate_threshold must be in [0, 1], got {self.sr_gate_threshold}")
        if self.group_rel_max_penalty < 0.0:
            raise ValueError(f"group_rel_max_penalty must be >= 0, got {self.group_rel_max_penalty}")
        if not (0.0 <= self.group_rel_percentile <= 100.0):
            raise ValueError(f"group_rel_percentile must be in [0, 100], got {self.group_rel_percentile}")
        if self.group_rel_spread_floor < 0:
            raise ValueError(f"group_rel_spread_floor must be >= 0, got {self.group_rel_spread_floor}")
        if self.toggle_period_steps < 0:
            raise ValueError(f"toggle_period_steps must be >= 0, got {self.toggle_period_steps}")
        if self.turn_spike_max_penalty < 0.0:
            raise ValueError(f"turn_spike_max_penalty must be >= 0, got {self.turn_spike_max_penalty}")
        if self.turn_spike_threshold < 0.0:
            raise ValueError(f"turn_spike_threshold must be >= 0, got {self.turn_spike_threshold}")
        if self.turn_spike_scale <= 0.0:
            raise ValueError(f"turn_spike_scale must be > 0, got {self.turn_spike_scale}")
        if self.adv_tpt_beta < 0.0:
            raise ValueError(f"adv_tpt_beta must be >= 0, got {self.adv_tpt_beta}")
        if self.adv_mean_excess_thresh < 0.0:
            raise ValueError(f"adv_mean_excess_thresh must be >= 0, got {self.adv_mean_excess_thresh}")
        if self.adv_mean_excess_scale < 0.0:
            raise ValueError(f"adv_mean_excess_scale must be >= 0, got {self.adv_mean_excess_scale}")
        if self.adv_ep_len_alpha < 0.0:
            raise ValueError(f"adv_ep_len_alpha must be >= 0, got {self.adv_ep_len_alpha}")
        if not (0.0 <= self.adv_ep_len_percentile <= 100.0):
            raise ValueError(f"adv_ep_len_percentile must be in [0, 100], got {self.adv_ep_len_percentile}")
        if self.adv_turn_thresh < 0.0:
            raise ValueError(f"adv_turn_thresh must be >= 0, got {self.adv_turn_thresh}")
        if self.adv_turn_scale < 0.0:
            raise ValueError(f"adv_turn_scale must be >= 0, got {self.adv_turn_scale}")
        if self.adv_max_turns_cap < 0.0:
            raise ValueError(f"adv_max_turns_cap must be >= 0, got {self.adv_max_turns_cap}")
        if self.adv_max_turns_scale < 0.0:
            raise ValueError(f"adv_max_turns_scale must be >= 0, got {self.adv_max_turns_scale}")
        if self.dapo_overlong_penalty_factor < 0.0:
            raise ValueError(f"dapo_overlong_penalty_factor must be >= 0, got {self.dapo_overlong_penalty_factor}")
        if self.dapo_overlong_buffer_len <= 0:
            raise ValueError(f"dapo_overlong_buffer_len must be > 0, got {self.dapo_overlong_buffer_len}")
        if self.mimo_len_max_penalty < 0.0:
            raise ValueError(f"mimo_len_max_penalty must be >= 0, got {self.mimo_len_max_penalty}")
        if self.mimo_len_min_passes < 1:
            raise ValueError(f"mimo_len_min_passes must be >= 1, got {self.mimo_len_min_passes}")
        if not (0.0 <= self.mimo_len_anchor_percentile <= 100.0):
            raise ValueError(
                f"mimo_len_anchor_percentile must be in [0, 100], got {self.mimo_len_anchor_percentile}"
            )
        if self.mimo_len_slack < 0.0:
            raise ValueError(f"mimo_len_slack must be >= 0, got {self.mimo_len_slack}")
        if self.mimo_len_scale <= 0.0:
            raise ValueError(f"mimo_len_scale must be > 0, got {self.mimo_len_scale}")


@dataclass
class AlgoConfig(BaseConfig):
    """Configuration for the algorithm.

    The inheritance from BaseConfig provides omegaconf.DictConfig-like interface for a dataclass config.

    Args:
        gamma (float): Discount factor for future rewards.
        lam (float): Trade-off between bias and variance in the GAE estimator.
        adv_estimator (str): Advantage estimator type: "gae", "grpo", "reinforce_plus_plus", etc.
        norm_adv_by_std_in_grpo (bool): Whether to normalize advantages by std (specific to GRPO).
        use_kl_in_reward (bool): Whether to enable in-reward KL penalty.
        kl_penalty (str): How to estimate KL divergence: "kl", "abs", "mse", "low_var_kl", or "full".
        kl_ctrl (KLControlConfig): KL control configuration.
        use_pf_ppo (bool): Whether to enable preference feedback PPO.
        pf_ppo (dict[str, Any]): Preference feedback PPO settings.
        filter_groups (Optional[FilterGroupsConfig]): Filter groups configuration, used in DAPO and Entropy
        rollout_correction (Optional[RolloutCorrectionConfig]): Rollout Correction configuration.
            Addresses off-policy issues from policy mismatch, model staleness, and general distribution shifts.

            Set to None to disable entirely. Use factory methods for common presets:
            - RolloutCorrectionConfig.decoupled_token_is() - Decoupled mode with token-level IS
            - RolloutCorrectionConfig.decoupled_seq_is() - Decoupled mode with sequence-level IS
            - RolloutCorrectionConfig.decoupled_seq_is_rs() - Decoupled mode with sequence IS + RS
            - RolloutCorrectionConfig.decoupled_k1_rs() - Decoupled mode with K1-RS (divergence)
            - RolloutCorrectionConfig.decoupled_geo_rs() - Decoupled mode with Geo-RS (ratio)
            - RolloutCorrectionConfig.bypass_ppo_clip() - Bypass mode with PPO-clip
            - RolloutCorrectionConfig.bypass_ppo_clip_k1_rs() - Bypass mode with PPO-clip + K1-RS
            - RolloutCorrectionConfig.bypass_pg_is() - Bypass mode with REINFORCE + IS
            - RolloutCorrectionConfig.bypass_pg_k1_rs() - Bypass mode with REINFORCE + K1-RS

            For backward compatibility, you can still pass a dict, which will be converted to
            RolloutCorrectionConfig automatically.
    """

    gamma: float = 1.0
    lam: float = 1.0
    adv_estimator: str = "gae"
    norm_adv_by_std_in_grpo: bool = True
    adv_norm_mode: Optional[str] = None
    length_control: LengthControlConfig = field(default_factory=LengthControlConfig)
    use_kl_in_reward: bool = False
    kl_penalty: str = "kl"
    kl_ctrl: KLControlConfig = field(default_factory=KLControlConfig)
    use_pf_ppo: bool = False
    pf_ppo: dict[str, Any] = field(default_factory=dict)
    filter_groups: Optional[FilterGroupsConfig] = None
    # Rollout Correction: corrects off-policy issues (policy mismatch, model staleness, distribution shifts)
    # Set to None to disable, use RolloutCorrectionConfig presets (e.g., .tis(), .mis()), or pass dict
    rollout_correction: Optional[RolloutCorrectionConfig] = None
    # GDPO (Group reward-Decoupled Normalization Policy Optimization) settings.
    # gdpo_reward_keys: keys in non_tensor_batch (from compute_score's return dict) that
    #   correspond to individual reward dimensions, e.g. ["format_reward", "accuracy_reward"].
    # gdpo_reward_weights: per-dimension weights for aggregation (default: equal weights).
    gdpo_reward_keys: Optional[list[str]] = None
    gdpo_reward_weights: Optional[list[float]] = None

    def __post_init__(self):
        if self.adv_norm_mode is not None and self.adv_norm_mode not in ("group", "none", "batch"):
            raise ValueError(
                f"Invalid adv_norm_mode: {self.adv_norm_mode!r}. Expected None, 'group', 'none', or 'batch'."
            )
