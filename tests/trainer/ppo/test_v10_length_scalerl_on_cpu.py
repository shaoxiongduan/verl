# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""Comprehensive CPU unit tests for v10 Length Control & ScaleRL/DLER infrastructure."""

import sys
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict
from tensordict.tensorclass import NonTensorData, NonTensorStack

from verl import DataProto
from verl.trainer.config import AlgoConfig, LengthControlConfig
from verl.trainer.ppo.core_algos import (
    AdvantageEstimator,
    agg_loss,
    compute_grpo_outcome_advantage,
)
from verl.trainer.ppo.trainer_utils import compute_advantage
from verl.trainer.ppo.v1.utils import MetricsAggregator, compute_advantage_for_multi_trajectories
from verl.utils.logger.metric import AggregationType
from verl.utils.tensor import tensordict_utils as tu
from verl.workers.config import PolicyLossConfig, RolloutCorrectionConfig, VeOmniActorConfig
from verl.workers.engine.utils import compute_prompt_token_weights, maybe_assign_prompt_token_weights
from verl.workers.utils.losses import ppo_loss


def _make_grpo_batch(
    uids: list[str],
    shaped_rewards: list[float],
    seq_lens: list[int],
    *,
    raw_rewards: list[float] | None = None,
    is_rl_cut_stop: list[bool] | None = None,
    assistant_out_tokens: list[int] | None = None,
) -> DataProto:
    bsz = len(uids)
    max_len = max(seq_lens)
    response_mask = torch.zeros((bsz, max_len), dtype=torch.float32)
    token_level_rewards = torch.zeros((bsz, max_len), dtype=torch.float32)
    for i, (r, sl) in enumerate(zip(shaped_rewards, seq_lens, strict=True)):
        response_mask[i, :sl] = 1.0
        token_level_rewards[i, sl - 1] = float(r)

    non_tensor_batch: dict = {"uid": np.array(uids, dtype=object)}
    if raw_rewards is not None:
        non_tensor_batch["raw_reward"] = np.array(raw_rewards, dtype=float)
    if is_rl_cut_stop is not None:
        non_tensor_batch["is_rl_cut_stop"] = np.array(is_rl_cut_stop, dtype=bool)
    if assistant_out_tokens is not None:
        non_tensor_batch["assistant_out_tokens"] = np.array(assistant_out_tokens, dtype=int)

    return DataProto.from_dict(
        tensors={"token_level_rewards": token_level_rewards, "response_mask": response_mask},
        non_tensors=non_tensor_batch,
    )


# ---------------------------------------------------------------------------
# 1. Backward compatibility & config validation
# ---------------------------------------------------------------------------


def test_default_configs_are_backward_compatible():
    algo_cfg = AlgoConfig(adv_estimator="grpo")
    assert algo_cfg.adv_norm_mode is None
    assert algo_cfg.length_control.exclude_cut_passes is False
    assert algo_cfg.length_control.enable_group_rel_shaping is False

    data = _make_grpo_batch(
        uids=["p0", "p0", "p0", "p0", "p1", "p1", "p1", "p1"],
        shaped_rewards=[1.0, 0.0, 1.0, 0.0, 1.0, 0.85, 0.0, 0.0],
        seq_lens=[4, 5, 6, 3, 4, 4, 5, 6],
        raw_rewards=[1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0],
        is_rl_cut_stop=[True, False, False, True, False, False, False, False],
        assistant_out_tokens=[90000, 5000, 6000, 95000, 4000, 15000, 8000, 9000],
    )

    for norm_std in (True, False):
        adv_default, ret_default = compute_grpo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
            norm_adv_by_std_in_grpo=norm_std,
            config=algo_cfg,
            non_tensor_batch=data.non_tensor_batch,
        )
        adv_none_cfg, ret_none_cfg = compute_grpo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
            norm_adv_by_std_in_grpo=norm_std,
            config=None,
        )
        assert torch.allclose(adv_default, adv_none_cfg, atol=1e-7)
        assert torch.allclose(ret_default, ret_none_cfg, atol=1e-7)


def test_config_validation_and_yaml_loading():
    with pytest.raises(ValueError, match="adv_norm_mode"):
        AlgoConfig(adv_norm_mode="invalid")

    actor_cfg = VeOmniActorConfig(rollout_n=8, loss_agg_mode="prompt-mean-token-mean")
    assert actor_cfg.loss_agg_mode == "prompt-mean-token-mean"
    actor_cfg2 = VeOmniActorConfig(rollout_n=8, loss_agg_mode="prompt-level")
    assert actor_cfg2.loss_agg_mode == "prompt-level"
    with pytest.raises(ValueError, match="Invalid loss_agg_mode"):
        VeOmniActorConfig(rollout_n=8, loss_agg_mode="bogus-mode")

    yaml_path = Path(__file__).resolve().parents[3] / "verl" / "trainer" / "config" / "ppo_trainer.yaml"
    cfg = OmegaConf.load(yaml_path)
    assert cfg.algorithm.adv_norm_mode is None
    assert cfg.algorithm.length_control.exclude_cut_passes is False
    assert cfg.algorithm.length_control.enable_group_rel_shaping is False
    assert cfg.algorithm.length_control.sr_gate_threshold == pytest.approx(0.50)
    assert cfg.algorithm.length_control.group_rel_max_penalty == pytest.approx(0.25)
    assert cfg.algorithm.length_control.group_rel_percentile == pytest.approx(50.0)
    assert cfg.algorithm.length_control.group_rel_spread_floor == 8000
    assert cfg.algorithm.length_control.min_pass_reward == pytest.approx(0.60)
    assert cfg.algorithm.length_control.toggle_period_steps == 0


# ---------------------------------------------------------------------------
# 2. Surgical Cut-Pass Exclusion
# ---------------------------------------------------------------------------


def test_cut_pass_exclusion_1_of_8_zero_negative_bias_leak():
    """1/8 group whose ONLY pass is an rl_cut_stop: remaining 7 fails must all get A=0.0."""
    cfg = AlgoConfig(
        adv_estimator="grpo",
        adv_norm_mode="batch",
        length_control=LengthControlConfig(exclude_cut_passes=True),
    )
    data = _make_grpo_batch(
        uids=["p0"] * 8,
        shaped_rewards=[1.0] + [0.0] * 7,
        seq_lens=[10, 6, 5, 7, 4, 8, 5, 6],
        raw_rewards=[1.0] + [0.0] * 7,
        is_rl_cut_stop=[True] + [False] * 7,
        assistant_out_tokens=[120000] + [10000] * 7,
    )

    out = compute_advantage(data, AdvantageEstimator.GRPO, config=cfg)

    # Cut-pass row 0 is excluded from loss (mask zeroed) and has advantage 0.
    assert out.batch["response_mask"][0].sum().item() == 0.0
    assert torch.all(out.batch["advantages"][0] == 0.0)
    assert torch.all(out.batch["returns"][0] == 0.0)

    # All 7 remaining fails also get exact 0.0 advantage (zero negative-bias leak!).
    assert torch.all(out.batch["advantages"][1:] == 0.0)
    # Remaining 7 fails still keep their response_mask intact.
    assert out.batch["response_mask"][1].sum().item() == 6.0

    m = out.meta_info["length_ctrl_metrics"]
    assert m["training/length_ctrl/cut_pass_excluded_count"] == 1.0
    assert m["training/length_ctrl/cut_fail_count"] == 0.0


def test_cut_pass_exclusion_4_of_8_and_cut_fail_kept():
    """4/8 group: 1 cut-pass excluded, 3 clean passes + 3 clean fails + 1 cut-fail kept."""
    cfg = AlgoConfig(
        adv_estimator="grpo",
        adv_norm_mode="none",
        length_control=LengthControlConfig(exclude_cut_passes=True),
    )
    # Row 0: cut-pass (excluded)
    # Rows 1,2,3: clean passes (1.0)
    # Rows 4,5,6: clean fails (0.0)
    # Row 7: cut-fail (is_rl_cut_stop=True, raw_reward=0.0) -> MUST be kept!
    data = _make_grpo_batch(
        uids=["p0"] * 8,
        shaped_rewards=[1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        seq_lens=[8] * 8,
        raw_rewards=[1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        is_rl_cut_stop=[True, False, False, False, False, False, False, True],
        assistant_out_tokens=[125000, 10000, 12000, 11000, 15000, 14000, 13000, 130000],
    )

    out = compute_advantage(data, AdvantageEstimator.GRPO, config=cfg)

    # Cut-pass row 0 is excluded from both baseline and loss.
    assert out.batch["response_mask"][0].sum().item() == 0.0
    assert torch.all(out.batch["advantages"][0] == 0.0)

    # Group baseline mu_g is 3/7 (NOT 4/8 = 0.5!).
    expected_mu = 3.0 / 7.0
    for i in (1, 2, 3):
        assert out.batch["response_mask"][i].sum().item() == 8.0
        assert out.batch["advantages"][i, 0].item() == pytest.approx(1.0 - expected_mu, abs=1e-6)
    for i in (4, 5, 6, 7):
        assert out.batch["response_mask"][i].sum().item() == 8.0
        assert out.batch["advantages"][i, 0].item() == pytest.approx(0.0 - expected_mu, abs=1e-6)

    # Row 7 (cut-fail) explicitly gets negative advantage.
    assert out.batch["advantages"][7, 0].item() < -0.4

    # Sum of advantages over non-excluded rollouts is 0.
    per_row_adv = out.batch["advantages"][1:, 0]
    assert per_row_adv.sum().item() == pytest.approx(0.0, abs=1e-6)

    m = out.meta_info["length_ctrl_metrics"]
    assert m["training/length_ctrl/cut_pass_excluded_count"] == 1.0
    assert m["training/length_ctrl/cut_fail_count"] == 1.0


def test_cut_pass_exclusion_single_remaining_and_all_excluded_edge_cases():
    cfg = AlgoConfig(
        adv_estimator="grpo",
        adv_norm_mode="batch",
        length_control=LengthControlConfig(exclude_cut_passes=True),
    )
    # Group p0: 3 cut-passes + 1 clean pass (only 1 non-excluded rollout left -> A=0.0)
    # Group p1: 4 cut-passes (0 non-excluded rollouts left -> all A=0.0, mask=0)
    data = _make_grpo_batch(
        uids=["p0"] * 4 + ["p1"] * 4,
        shaped_rewards=[1.0] * 8,
        seq_lens=[5] * 8,
        raw_rewards=[1.0] * 8,
        is_rl_cut_stop=[True, True, True, False, True, True, True, True],
    )
    out = compute_advantage(data, AdvantageEstimator.GRPO, config=cfg)
    assert torch.isfinite(out.batch["advantages"]).all()
    assert torch.all(out.batch["advantages"] == 0.0)
    assert out.batch["response_mask"][3].sum().item() == 5.0
    for idx in (0, 1, 2, 4, 5, 6, 7):
        assert out.batch["response_mask"][idx].sum().item() == 0.0


def test_multi_trajectory_propagates_cut_pass_exclusion_and_metrics():
    cfg = AlgoConfig(
        adv_estimator="grpo",
        adv_norm_mode="none",
        length_control=LengthControlConfig(exclude_cut_passes=True),
    )
    # Session 0 (cut-pass) has 2 trajectory segments; sessions 1 & 2 are clean pass & clean fail.
    batch_keys = ["p0_0_0", "p0_0_1", "p0_1_0", "p0_2_0"]
    data = _make_grpo_batch(
        uids=["p0", "p0", "p0", "p0"],
        shaped_rewards=[1.0, 1.0, 1.0, 0.0],
        seq_lens=[4, 4, 4, 4],
        raw_rewards=[1.0, 1.0, 1.0, 0.0],
        is_rl_cut_stop=[True, True, False, False],
        assistant_out_tokens=[120000, 120000, 8000, 9000],
    )
    out = compute_advantage_for_multi_trajectories(
        data, batch_keys=batch_keys, adv_estimator=AdvantageEstimator.GRPO, config=cfg, global_steps=1
    )
    # Both segments of session 0 must be excluded!
    assert out.batch["response_mask"][0].sum().item() == 0.0
    assert out.batch["response_mask"][1].sum().item() == 0.0
    assert torch.all(out.batch["advantages"][:2] == 0.0)
    # Sessions 1 and 2 have mu=0.5 -> +0.5 and -0.5.
    assert out.batch["advantages"][2, 0].item() == pytest.approx(0.5, abs=1e-6)
    assert out.batch["advantages"][3, 0].item() == pytest.approx(-0.5, abs=1e-6)
    assert out.meta_info["length_ctrl_metrics"]["training/length_ctrl/cut_pass_excluded_count"] == 1.0
    assert out.meta_info["length_ctrl_excluded_mask"] == [True, True, False, False]

    # MetricsAggregator sums cut counts across steps.
    agg = MetricsAggregator()
    agg.add_step_metrics(out.meta_info["length_ctrl_metrics"], sample_count=4)
    agg.add_step_metrics(out.meta_info["length_ctrl_metrics"], sample_count=4)
    reduced = agg.get_aggregated_metrics()
    assert reduced["training/length_ctrl/cut_pass_excluded_count"] == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# 3. Kimi K2.5 SR-Gated Pass-Only Group-Relative Soft Length Shaping
# ---------------------------------------------------------------------------


def test_kimi_sr_gating_threshold_and_pass_only_semantics():
    cfg = AlgoConfig(
        adv_estimator="grpo",
        adv_norm_mode="none",
        length_control=LengthControlConfig(
            enable_group_rel_shaping=True,
            sr_gate_threshold=0.50,
            group_rel_max_penalty=0.25,
            group_rel_percentile=50.0,
            group_rel_spread_floor=8000,
            min_pass_reward=0.60,
        ),
    )
    # Group A (8 rollouts): 3/8 passes (SR=0.375 < 0.50) -> MUST NOT FIRE despite huge spread!
    # Group B (8 rollouts): 4/8 passes (SR=0.50 >= 0.50, 4>=2) -> FIRES!
    #   Pass lengths: [4000, 6000, 8000, 20000] -> median = 7000, max_excess = 13000 > 8000.
    #   Penalties: 0.0, 0.0, 0.25*(1000/13000), 0.25.
    # Group C (2 rollouts): 1/2 pass (SR=0.50, but only 1 pass < 2) -> MUST NOT FIRE!
    uids = ["A"] * 8 + ["B"] * 8 + ["C"] * 2
    raw = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0] + [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0] + [1.0, 0.0]
    out_toks = (
        [4000, 10000, 45000, 12000, 15000, 20000, 8000, 9000]
        + [4000, 6000, 8000, 20000, 50000, 50000, 50000, 50000]
        + [40000, 5000]
    )
    data = _make_grpo_batch(
        uids=uids,
        shaped_rewards=list(raw),
        seq_lens=[4] * len(uids),
        raw_rewards=raw,
        assistant_out_tokens=out_toks,
    )
    out = compute_advantage(data, AdvantageEstimator.GRPO, config=cfg)

    # Group A: SR < 0.50 -> all 3 passes identical (+5/8), all 5 fails identical (-3/8).
    adv_a = out.batch["advantages"][:8, 0]
    assert torch.allclose(adv_a[:3], torch.full((3,), 1.0 - 3.0 / 8.0), atol=1e-6)
    assert torch.allclose(adv_a[3:], torch.full((5,), -3.0 / 8.0), atol=1e-6)

    # Group B: SR == 0.50 -> passes shaped; fails stay strictly 0.0 before centering!
    pen_b = [0.0, 0.0, 0.25 * (1000.0 / 13000.0), 0.25]
    scores_b = [1.0 - p for p in pen_b] + [0.0, 0.0, 0.0, 0.0]
    mu_b = sum(scores_b) / 8.0
    adv_b = out.batch["advantages"][8:16, 0]
    for i, s in enumerate(scores_b):
        assert adv_b[i].item() == pytest.approx(s - mu_b, abs=1e-6)
    # Crisp passes strictly beat bloated pass; bloated pass (0.75) strictly beats fails (0.0).
    assert adv_b[0].item() > adv_b[2].item() > adv_b[3].item() > adv_b[4].item()
    # All fails in Group B have identical advantage (strictly pass-only shaping).
    assert torch.allclose(adv_b[4:], torch.full((4,), -mu_b), atol=1e-6)

    # Group C: only 1 clean pass -> no shaping.
    assert out.batch["advantages"][16, 0].item() == pytest.approx(0.5, abs=1e-6)
    assert out.batch["advantages"][17, 0].item() == pytest.approx(-0.5, abs=1e-6)

    m = out.meta_info["length_ctrl_metrics"]
    assert m["training/length_ctrl/sr_gated_groups_frac"] == pytest.approx(1.0 / 3.0, abs=1e-6)
    # 8 clean passes total: 3 in A (0 pen), 4 in B (pen_b), 1 in C (0 pen).
    assert m["training/length_ctrl/mean_pass_penalty"] == pytest.approx(sum(pen_b) / 8.0, abs=1e-6)
    expected_mean_tok = np.mean([4000, 10000, 45000, 4000, 6000, 8000, 20000, 40000])
    assert m["training/length_ctrl/mean_clean_pass_out_tok"] == pytest.approx(expected_mean_tok, abs=1e-6)


def test_kimi_spread_floor_and_min_pass_reward_clamping():
    """Verify spread floor prevents large penalties on tight spreads and combined DAPO+Kimi respects min_pass_reward."""
    cfg = AlgoConfig(
        adv_estimator="grpo",
        adv_norm_mode="none",
        length_control=LengthControlConfig(
            enable_group_rel_shaping=True,
            sr_gate_threshold=0.50,
            group_rel_max_penalty=0.25,
            group_rel_percentile=50.0,
            group_rel_spread_floor=8000,
            min_pass_reward=0.60,
        ),
    )
    # Group T (tight spread): 4/4 passes [5000, 5100, 5200, 5300] -> median=5150, max_excess=150 << 8000.
    # Group C (combined DAPO + Kimi floor): 4/4 passes where pass 3 was ALREADY discounted by DAPO to 0.70.
    #   Kimi wants -0.25 on pass 3, but min_pass_reward=0.60 clamps additional penalty to 0.10 (final=0.60)!
    data = _make_grpo_batch(
        uids=["T"] * 4 + ["C"] * 4,
        shaped_rewards=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.70],
        seq_lens=[4] * 8,
        raw_rewards=[1.0] * 8,
        assistant_out_tokens=[5000, 5100, 5200, 5300, 5000, 6000, 7000, 60000],
    )
    out = compute_advantage(data, AdvantageEstimator.GRPO, config=cfg)

    # Group T: max penalty on row 3 is 0.25 * (150 / 8000) = 0.0046875; diff between row 0 and row 3 equals that!
    adv_t = out.batch["advantages"][:4, 0]
    expected_t3_pen = 0.25 * (150.0 / 8000.0)
    assert (adv_t[0] - adv_t[3]).item() == pytest.approx(expected_t3_pen, abs=1e-6)

    # Group C: pass 3 starts at 0.70, median=6500, denom=53500 -> raw_pen=0.25 -> clamped to 0.10 -> score=0.60!
    pen_c2 = 0.25 * (500.0 / 53500.0)
    scores_c = [1.0, 1.0, 1.0 - pen_c2, 0.60]
    mu_c = sum(scores_c) / 4.0
    adv_c = out.batch["advantages"][4:, 0]
    for i, s in enumerate(scores_c):
        assert adv_c[i].item() == pytest.approx(s - mu_c, abs=1e-6)


def test_kimi_toggle_schedule_and_cut_pass_interaction():
    """Verify Kimi Toggle alternates m active / m unconstrained steps, and cut-passes do not distort SR or budget."""
    cfg = AlgoConfig(
        adv_estimator="grpo",
        adv_norm_mode="none",
        length_control=LengthControlConfig(
            exclude_cut_passes=True,
            enable_group_rel_shaping=True,
            sr_gate_threshold=0.50,
            group_rel_max_penalty=0.25,
            group_rel_percentile=50.0,
            group_rel_spread_floor=8000,
            min_pass_reward=0.60,
            toggle_period_steps=3,
        ),
    )
    # 5/8 passes where row 0 is a cut-pass (130k tok) -> non-excluded SR = 4/7 >= 0.50.
    # Clean passes: [4000, 6000, 8000, 20000] (cut-pass 130k must NOT pull up the median budget!).
    data = _make_grpo_batch(
        uids=["p0"] * 8,
        shaped_rewards=[1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        seq_lens=[4] * 8,
        raw_rewards=[1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        is_rl_cut_stop=[True, False, False, False, False, False, False, False],
        assistant_out_tokens=[130000, 4000, 6000, 8000, 20000, 10000, 10000, 10000],
    )

    for step, expect_active in [(1, True), (2, True), (3, True), (4, False), (5, False), (6, False), (7, True)]:
        out = compute_advantage(data, AdvantageEstimator.GRPO, config=cfg, global_steps=step)
        m = out.meta_info["length_ctrl_metrics"]
        assert m["training/length_ctrl/toggle_active"] == (1.0 if expect_active else 0.0)
        if expect_active:
            assert m["training/length_ctrl/sr_gated_groups_frac"] == 1.0
            # Row 4 (20k) got full -0.25 penalty because cut-pass (130k) was excluded from budget & denom!
            assert (out.batch["advantages"][1, 0] - out.batch["advantages"][4, 0]).item() == pytest.approx(0.25, abs=1e-6)
        else:
            assert m["training/length_ctrl/sr_gated_groups_frac"] == 0.0
            assert m["training/length_ctrl/mean_pass_penalty"] == 0.0
            assert out.batch["advantages"][1, 0].item() == pytest.approx(out.batch["advantages"][4, 0].item(), abs=1e-6)


# ---------------------------------------------------------------------------
# 4. ScaleRL / DLER Batch-Wise Advantage Normalization
# ---------------------------------------------------------------------------


def test_scalerl_batch_adv_norm_preserves_zero_sum_and_prevents_std_blowup():
    """Verify adv_norm_mode='batch' keeps sum(A_i)=0 per group and prevents tiny sigma_group blowup."""
    data_group = _make_grpo_batch(
        uids=["easy"] * 4 + ["hard"] * 4,
        shaped_rewards=[1.0, 1.0, 0.85, 0.85, 1.0, 1.0, 0.0, 0.0],
        seq_lens=[4] * 8,
    )
    data_batch = _make_grpo_batch(
        uids=["easy"] * 4 + ["hard"] * 4,
        shaped_rewards=[1.0, 1.0, 0.85, 0.85, 1.0, 1.0, 0.0, 0.0],
        seq_lens=[4] * 8,
    )

    cfg_group = AlgoConfig(adv_estimator="grpo", adv_norm_mode="group")
    cfg_batch = AlgoConfig(adv_estimator="grpo", adv_norm_mode="batch")

    out_group = compute_advantage(data_group, AdvantageEstimator.GRPO, config=cfg_group)
    out_batch = compute_advantage(data_batch, AdvantageEstimator.GRPO, config=cfg_batch)

    adv_g_easy = out_group.batch["advantages"][:4, 0]
    adv_g_hard = out_group.batch["advantages"][4:, 0]
    adv_b_easy = out_batch.batch["advantages"][:4, 0]
    adv_b_hard = out_batch.batch["advantages"][4:, 0]

    # Exact zero-sum inside every group under batch norm.
    assert adv_b_easy.sum().item() == pytest.approx(0.0, abs=1e-6)
    assert adv_b_hard.sum().item() == pytest.approx(0.0, abs=1e-6)

    # Under group norm, easy's 0.15 length nudge blows up to the EXACT same magnitude (~0.866) as hard's 1.0 pass/fail!
    assert abs(adv_g_easy[0].item()) == pytest.approx(abs(adv_g_hard[0].item()), abs=1e-4)
    assert abs(adv_g_easy[0].item()) > 0.85

    # Under batch norm, easy stays proportional (~0.21) while hard is 6.67x larger (~1.40)!
    expected_batch_std = float(np.std([0.075, 0.075, -0.075, -0.075, 0.5, 0.5, -0.5, -0.5]))
    assert adv_b_easy[0].item() == pytest.approx(0.075 / (expected_batch_std + 1e-6), abs=1e-5)
    assert adv_b_hard[0].item() == pytest.approx(0.5 / (expected_batch_std + 1e-6), abs=1e-5)
    assert abs(adv_b_hard[0].item() / adv_b_easy[0].item()) == pytest.approx(0.5 / 0.075, abs=1e-5)


# ---------------------------------------------------------------------------
# 5. Prompt-Level Loss Aggregation (Local + Distributed DP & Microbatch Exactness)
# ---------------------------------------------------------------------------


def test_prompt_level_loss_equal_prompt_weight_and_within_group_token_mean():
    """Prompt A (short, 10 tok) and Prompt B (verbose, 50 tok = 5x) get identical 1/2 gradient weight."""
    # Prompt A: 2 rollouts (len 4, len 6 -> T_A = 10), per-token loss = 2.0 on rollout 0, 4.0 on rollout 1.
    #   Within-group token-mean = (4*2 + 6*4) / 10 = 3.2
    # Prompt B: 2 rollouts (len 20, len 30 -> T_B = 50), per-token loss = 10.0 on rollout 2, 20.0 on rollout 3.
    #   Within-group token-mean = (20*10 + 30*20) / 50 = 16.0
    # Prompt-level loss = 0.5 * (3.2 + 16.0) = 9.6 (contrast token-mean = (32 + 800)/60 = 13.867!).
    max_len = 30
    lens = [4, 6, 20, 30]
    vals = [2.0, 4.0, 10.0, 20.0]
    uids = ["prompt_short", "prompt_short", "prompt_verbose", "prompt_verbose"]

    loss_mask = torch.zeros((4, max_len), dtype=torch.float32)
    loss_mat = torch.zeros((4, max_len), dtype=torch.float32)
    for i, (l, v) in enumerate(zip(lens, vals, strict=True)):
        loss_mask[i, :l] = 1.0
        loss_mat[i, :l] = v
    loss_mat.requires_grad_(True)

    for mode in ("prompt-mean-token-mean", "prompt-level"):
        loss_mat.grad = None
        loss = agg_loss(loss_mat, loss_mask, loss_agg_mode=mode, prompt_ids=uids)
        assert loss.item() == pytest.approx(9.6, abs=1e-6)
        loss.backward()
        # Total gradient mass on Prompt A == Total gradient mass on Prompt B == 0.5 (= 1/B)!
        grad_a = (loss_mat.grad[:2] * loss_mask[:2]).sum().item()
        grad_b = (loss_mat.grad[2:] * loss_mask[2:]).sum().item()
        assert grad_a == pytest.approx(0.5, abs=1e-6)
        assert grad_b == pytest.approx(0.5, abs=1e-6)
        # Within Prompt A, every valid token has equal grad 1/(2*10) = 0.05 (token-mean within group).
        assert loss_mat.grad[0, 0].item() == pytest.approx(0.05, abs=1e-6)
        assert loss_mat.grad[1, 0].item() == pytest.approx(0.05, abs=1e-6)
        # Within Prompt B, every valid token has equal grad 1/(2*50) = 0.01.
        assert loss_mat.grad[2, 0].item() == pytest.approx(0.01, abs=1e-6)
        assert loss_mat.grad[3, 0].item() == pytest.approx(0.01, abs=1e-6)


def test_prompt_level_loss_exact_equivalence_across_dp_and_microbatches():
    """Distributed DP=2 + split uneven microbatches with cross-rank prompt scattering must match full-batch grad."""
    torch.manual_seed(42)
    # 4 prompts x 4 rollouts = 16 sequences with 10x length disparity + 1 excluded cut-pass (len 0 mask).
    uids = ["p0"] * 4 + ["p1"] * 4 + ["p2"] * 4 + ["p3"] * 4
    lens = [3, 5, 4, 0, 20, 35, 25, 40, 8, 12, 10, 14, 50, 60, 45, 55]
    max_len = max(lens)
    loss_mask = torch.zeros((16, max_len), dtype=torch.float32)
    for i, l in enumerate(lens):
        if l > 0:
            loss_mask[i, :l] = 1.0

    # Shared parameter producing per-token loss so we verify exact parameter gradient equivalence!
    x = torch.randn((16, max_len, 4))
    w_full = torch.randn((4,), requires_grad=True)
    loss_mat_full = (x * w_full).sum(dim=-1)
    loss_full = agg_loss(loss_mat_full, loss_mask, loss_agg_mode="prompt-mean-token-mean", prompt_ids=uids)
    loss_full.backward()
    grad_full = w_full.grad.clone()

    # Compute global prompt_token_weight across all 16 samples (what all_gather_object produces on every DP rank).
    global_weights = torch.tensor(
        compute_prompt_token_weights(uids, [int(l) for l in lens], dp_group=None),
        dtype=torch.float32,
    )

    # Scatter rollouts across 2 DP ranks so EVERY prompt is split across BOTH ranks AND uneven microbatches!
    dp_size = 2
    rank_microbatches = [
        # DP rank 0: microbatch 0 has 3 samples from different prompts, microbatch 1 has 5 samples
        [[0, 4, 8], [1, 5, 9, 12, 13]],
        # DP rank 1: microbatch 0 has 4 samples, microbatch 1 has 4 samples
        [[2, 6, 10, 14], [3, 7, 11, 15]],
    ]

    rank_grads = []
    rank_losses = []
    for mb_list in rank_microbatches:
        w_rank = w_full.detach().clone().requires_grad_(True)
        rank_loss_sum = 0.0
        for idxs in mb_list:
            idx_t = torch.tensor(idxs, dtype=torch.long)
            mb_loss_mat = (x[idx_t] * w_rank).sum(dim=-1)
            mb_loss = agg_loss(
                mb_loss_mat,
                loss_mask[idx_t],
                loss_agg_mode="prompt-mean-token-mean",
                dp_size=dp_size,
                prompt_token_weight=global_weights[idx_t],
            )
            mb_loss.backward()
            rank_loss_sum += mb_loss.item()
        rank_grads.append(w_rank.grad.clone())
        rank_losses.append(rank_loss_sum)

    # DDP/FSDP averages gradients and losses across DP ranks.
    dp_avg_grad = sum(rank_grads) / dp_size
    dp_avg_loss = sum(rank_losses) / dp_size
    assert dp_avg_loss == pytest.approx(loss_full.item(), abs=1e-5)
    assert torch.allclose(dp_avg_grad, grad_full, atol=1e-5)


def test_ppo_loss_and_engine_helper_with_prompt_level_and_score_centering():
    """Verify maybe_assign_prompt_token_weights + ppo_loss + bypass_mode + score_centering end-to-end."""
    actor_cfg = VeOmniActorConfig(
        rollout_n=2,
        loss_agg_mode="prompt-mean-token-mean",
        policy_loss=PolicyLossConfig(
            loss_mode="bypass_mode",
            rollout_correction=RolloutCorrectionConfig(
                bypass_mode=True,
                loss_type="ppo_clip",
                rollout_is=None,
                score_centering=True,
            ),
        ),
    )
    loss_fn = partial(ppo_loss, config=actor_cfg)

    # Build a 4-sample nested TensorDict (2 prompts x 2 rollouts: short 4 tok vs long 12 tok).
    lens = [4, 4, 12, 12]
    prompt_len = 2
    prompts_list = [torch.arange(prompt_len, dtype=torch.long) for _ in lens]
    responses_list = [torch.arange(prompt_len, prompt_len + l, dtype=torch.long) for l in lens]
    input_ids_list = [torch.cat([p, r]) for p, r in zip(prompts_list, responses_list, strict=True)]
    resp_mask_list = [torch.ones(l, dtype=torch.float32) for l in lens]
    old_lp_list = [torch.full((l,), -1.0, dtype=torch.float32) for l in lens]
    adv_list = [torch.full((l,), 0.5 if i % 2 == 0 else -0.5, dtype=torch.float32) for i, l in enumerate(lens)]

    td = TensorDict(
        {
            "prompts": torch.nested.nested_tensor(prompts_list, layout=torch.jagged),
            "responses": torch.nested.nested_tensor(responses_list, layout=torch.jagged),
            "input_ids": torch.nested.nested_tensor(input_ids_list, layout=torch.jagged),
            "response_mask": torch.nested.nested_tensor(resp_mask_list, layout=torch.jagged),
            "loss_mask": torch.nested.nested_tensor(resp_mask_list, layout=torch.jagged),
            "old_log_probs": torch.nested.nested_tensor(old_lp_list, layout=torch.jagged),
            "advantages": torch.nested.nested_tensor(adv_list, layout=torch.jagged),
            "uid": NonTensorStack(*["short", "short", "long", "long"]),
        },
        batch_size=(4,),
    )
    tu.assign_non_tensor(td, dp_size=1, batch_num_tokens=sum(lens), global_batch_size=4)

    assigned = maybe_assign_prompt_token_weights(td, loss_function=loss_fn, dp_group=None)
    assert assigned is True
    assert "prompt_token_weight" in td
    # Prompt "short" T=8 -> weight 1/(2*8)=1/16; Prompt "long" T=24 -> weight 1/(2*24)=1/48.
    assert td["prompt_token_weight"][0].item() == pytest.approx(1.0 / 16.0, abs=1e-6)
    assert td["prompt_token_weight"][2].item() == pytest.approx(1.0 / 48.0, abs=1e-6)

    # Run ppo_loss with live log_probs and sc_correction nested tensors.
    flat_lp = torch.full((sum(prompt_len + l for l in lens),), -1.05, requires_grad=True)
    flat_sc = torch.full((sum(prompt_len + l for l in lens),), 0.02, requires_grad=True)
    offsets = td["input_ids"].offsets()
    model_output = {
        "log_probs": torch.nested.nested_tensor_from_jagged(flat_lp, offsets),
        "sc_correction": torch.nested.nested_tensor_from_jagged(flat_sc, offsets),
    }
    loss, metrics = ppo_loss(actor_cfg, model_output, td)
    assert torch.isfinite(loss)
    assert metrics["actor/pg_loss"].aggregation == AggregationType.SUM
    loss.backward()
    assert flat_lp.grad is not None and torch.isfinite(flat_lp.grad).all()
    assert flat_sc.grad is not None and torch.isfinite(flat_sc.grad).all()


# ---------------------------------------------------------------------------
# 6. rstack_v6_dev to_verl() Telemetry Plumbing & End-to-End Handoff
# ---------------------------------------------------------------------------


def test_rstack_v6_dev_to_verl_telemetry_and_end_to_end_v10_handoff():
    rstack_root = Path("/home/hal-shared/yuxuan-afd/shared/code/hal-shao/rstack_v6_dev")
    if not rstack_root.exists():
        pytest.skip("rstack_v6_dev workspace not present")
    if str(rstack_root) not in sys.path:
        sys.path.insert(0, str(rstack_root))

    from rstack.rollout.shaping import V10_DAPO_SAFETY_RAMP, shape_reward
    from rstack.rollout.verl import to_verl
    from rstack.types import Episode, Segment

    # Verify V10_DAPO_SAFETY_RAMP exact numbers & strict FAIL=0.0.
    assert V10_DAPO_SAFETY_RAMP["turn_soft"] == 6000
    assert V10_DAPO_SAFETY_RAMP["turn_hard"] == 16000
    assert V10_DAPO_SAFETY_RAMP["turn_max_penalty"] == pytest.approx(0.15)
    assert V10_DAPO_SAFETY_RAMP["episode_soft"] == 55000
    assert V10_DAPO_SAFETY_RAMP["episode_hard"] == 105000
    assert V10_DAPO_SAFETY_RAMP["episode_max_penalty"] == pytest.approx(0.20)
    assert V10_DAPO_SAFETY_RAMP["min_pass_reward"] == pytest.approx(0.60)
    assert shape_reward(0.0, [20000] * 10, V10_DAPO_SAFETY_RAMP) == (0.0, 0.0)
    r_bloated, pen_bloated = shape_reward(1.0, [16000] * 8, V10_DAPO_SAFETY_RAMP)
    assert pen_bloated == pytest.approx(0.35, abs=1e-6)
    assert r_bloated == pytest.approx(0.65, abs=1e-6)

    def _mk_ep(reward: float, end: str, reason: str, resp_len: int = 8) -> Episode:
        seg = Segment(
            tokens=[1, 2] + [10] * resp_len,
            mask=[0, 0] + [1] * resp_len,
            logprobs=[0.0, 0.0] + [-0.5] * resp_len,
            prompt_length=2,
        )
        return Episode(end=end, reason=reason, reward=reward, segments=[seg], stats={"calls": 2})

    # 1. Clean crisp pass
    out_clean = to_verl(
        _mk_ep(1.0, "done", "success"),
        response_length=32,
        fields={},
        turn_out_tokens=[2000, 3000],
        length_shaping=V10_DAPO_SAFETY_RAMP,
    )
    info_clean = out_clean.extra_fields["reward_extra_info"]
    assert info_clean["raw_reward"] == pytest.approx(1.0)
    assert info_clean["shaped_reward"] == pytest.approx(1.0)
    assert info_clean["is_rl_cut_stop"] is False
    assert info_clean["assistant_out_tokens"] == 5000
    assert info_clean["max_turn_out_tokens"] == 3000

    # 2. Bloated clean pass (mid-ramp turn=11000 -> -0.075; total=22000 -> 0.0; shaped=0.925)
    out_bloat = to_verl(
        _mk_ep(1.0, "done", "success"),
        response_length=32,
        fields={},
        turn_out_tokens=[11000, 11000],
        length_shaping=V10_DAPO_SAFETY_RAMP,
    )
    info_bloat = out_bloat.extra_fields["reward_extra_info"]
    assert info_bloat["raw_reward"] == pytest.approx(1.0)
    assert info_bloat["shaped_reward"] == pytest.approx(0.925)
    assert info_bloat["is_rl_cut_stop"] is False
    assert info_bloat["assistant_out_tokens"] == 22000
    assert info_bloat["max_turn_out_tokens"] == 11000

    # 3. Cut-pass (rl_cut_stop with reward=1.0)
    out_cut_pass = to_verl(
        _mk_ep(1.0, "budget", "rl_cut_stop (finish_reason=length)"),
        response_length=32,
        fields={},
        turn_out_tokens=[16000] * 8,
        length_shaping=V10_DAPO_SAFETY_RAMP,
    )
    info_cp = out_cut_pass.extra_fields["reward_extra_info"]
    assert info_cp["raw_reward"] == pytest.approx(1.0)
    assert info_cp["shaped_reward"] == pytest.approx(0.65)
    assert info_cp["is_rl_cut_stop"] is True
    assert info_cp["assistant_out_tokens"] == 128000
    assert info_cp["max_turn_out_tokens"] == 16000

    # 4. Cut-fail (rl_cut_stop with reward=0.0) -> strictly shaped_reward=0.0!
    out_cut_fail = to_verl(
        _mk_ep(0.0, "budget", "rl_cut_stop (finish_reason=length)"),
        response_length=32,
        fields={},
        turn_out_tokens=[16000] * 8,
        length_shaping=V10_DAPO_SAFETY_RAMP,
    )
    info_cf = out_cut_fail.extra_fields["reward_extra_info"]
    assert info_cf["raw_reward"] == pytest.approx(0.0)
    assert info_cf["shaped_reward"] == pytest.approx(0.0)
    assert info_cf["is_rl_cut_stop"] is True
    assert info_cf["assistant_out_tokens"] == 128000
    assert out_cut_fail.reward_score == pytest.approx(0.0)

    # End-to-end handoff of these 4 episodes into verl v10 compute_advantage!
    outs = [out_clean, out_bloat, out_cut_pass, out_cut_fail]
    infos = [o.extra_fields["reward_extra_info"] for o in outs]
    batch = _make_grpo_batch(
        uids=["ep_group"] * 4,
        shaped_rewards=[o.reward_score for o in outs],
        seq_lens=[len(o.response_mask) for o in outs],
        raw_rewards=[inf["raw_reward"] for inf in infos],
        is_rl_cut_stop=[inf["is_rl_cut_stop"] for inf in infos],
        assistant_out_tokens=[inf["assistant_out_tokens"] for inf in infos],
    )
    cfg = AlgoConfig(
        adv_estimator="grpo",
        adv_norm_mode="batch",
        length_control=LengthControlConfig(
            exclude_cut_passes=True,
            enable_group_rel_shaping=True,
            sr_gate_threshold=0.50,
            group_rel_max_penalty=0.25,
            group_rel_percentile=50.0,
            group_rel_spread_floor=8000,
            min_pass_reward=0.60,
        ),
    )
    res = compute_advantage(batch, AdvantageEstimator.GRPO, config=cfg)
    # Cut-pass (index 2) is excluded; remaining 3 have SR = 2/3 >= 0.50 and 2 clean passes -> SR gate fires!
    assert res.batch["response_mask"][2].sum().item() == 0.0
    assert torch.all(res.batch["advantages"][2] == 0.0)
    # Clean crisp pass (idx 0) > bloated pass (idx 1) > cut-fail (idx 3, kept with negative advantage!)
    assert res.batch["advantages"][0, 0].item() > res.batch["advantages"][1, 0].item() > 0.0
    assert res.batch["advantages"][3, 0].item() < 0.0
    assert res.batch["response_mask"][3].sum().item() == 8.0
    m = res.meta_info["length_ctrl_metrics"]
    assert m["training/length_ctrl/cut_pass_excluded_count"] == 1.0
    assert m["training/length_ctrl/cut_fail_count"] == 1.0
    assert m["training/length_ctrl/sr_gated_groups_frac"] == pytest.approx(1.0)
