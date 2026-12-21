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
"""CPU unit tests for MiMo-V2.6 §4.3.3 Eq. 4 length penalty and Wave-2 P0 fixes."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict
from tensordict.tensorclass import NonTensorData, NonTensorStack

from verl import DataProto
from verl.trainer.config import AlgoConfig, LengthControlConfig
from verl.trainer.ppo.core_algos import AdvantageEstimator, compute_grpo_outcome_advantage
from verl.trainer.ppo.trainer_utils import compute_advantage
from verl.trainer.ppo.v1.trainer_base import PPOTrainer, is_length_ctrl_enabled


def _make_batch_from_masks(
    uids: list[str],
    rewards: list[float],
    response_mask: torch.Tensor,
    *,
    raw_rewards: list[float] | None = None,
    is_rl_cut_stop: list[bool] | None = None,
    assistant_out_tokens: list[int] | None = None,
) -> DataProto:
    bsz, seq_len = response_mask.shape
    token_level_rewards = torch.zeros((bsz, seq_len), dtype=torch.float32)
    for i, r in enumerate(rewards):
        nz = torch.nonzero(response_mask[i] > 0, as_tuple=False)
        pos = int(nz[-1].item()) if nz.numel() > 0 else 0
        token_level_rewards[i, pos] = float(r)

    non_tensor_batch: dict = {"uid": np.array(uids, dtype=object)}
    if raw_rewards is not None:
        non_tensor_batch["raw_reward"] = np.array(raw_rewards, dtype=float)
    if is_rl_cut_stop is not None:
        non_tensor_batch["is_rl_cut_stop"] = np.array(is_rl_cut_stop, dtype=bool)
    if assistant_out_tokens is not None:
        non_tensor_batch["assistant_out_tokens"] = np.array(assistant_out_tokens, dtype=int)

    return DataProto.from_dict(
        tensors={"token_level_rewards": token_level_rewards, "response_mask": response_mask.float()},
        non_tensors=non_tensor_batch,
    )


def _row_scalar_adv(advantages: torch.Tensor, response_mask: torch.Tensor) -> list[float]:
    vals = []
    for i in range(advantages.shape[0]):
        nz = torch.nonzero(response_mask[i] > 0, as_tuple=False)
        if nz.numel() == 0:
            vals.append(0.0)
        else:
            vals.append(float(advantages[i, int(nz[0].item())].item()))
    return vals


# ---------------------------------------------------------------------------
# Config & YAML defaults
# ---------------------------------------------------------------------------


def test_mimo_len_config_defaults_validation_and_yaml():
    cfg = LengthControlConfig()
    assert cfg.mimo_len_max_penalty == pytest.approx(0.0)
    assert cfg.mimo_len_min_passes == 3
    assert cfg.mimo_len_anchor_percentile == pytest.approx(25.0)
    assert cfg.mimo_len_slack == pytest.approx(0.20)
    assert cfg.mimo_len_scale == pytest.approx(1.00)

    with pytest.raises(ValueError, match="mimo_len_max_penalty"):
        LengthControlConfig(mimo_len_max_penalty=-0.1)
    with pytest.raises(ValueError, match="mimo_len_min_passes"):
        LengthControlConfig(mimo_len_min_passes=0)
    with pytest.raises(ValueError, match="mimo_len_anchor_percentile"):
        LengthControlConfig(mimo_len_anchor_percentile=101.0)
    with pytest.raises(ValueError, match="mimo_len_slack"):
        LengthControlConfig(mimo_len_slack=-0.05)
    with pytest.raises(ValueError, match="mimo_len_scale"):
        LengthControlConfig(mimo_len_scale=0.0)

    yaml_path = Path(__file__).resolve().parents[3] / "verl" / "trainer" / "config" / "ppo_trainer.yaml"
    yaml_cfg = OmegaConf.load(yaml_path)
    lc = yaml_cfg.algorithm.length_control
    assert lc.mimo_len_max_penalty == pytest.approx(0.0)
    assert lc.mimo_len_min_passes == 3
    assert lc.mimo_len_anchor_percentile == pytest.approx(25.0)
    assert lc.mimo_len_slack == pytest.approx(0.20)
    assert lc.mimo_len_scale == pytest.approx(1.00)


# ---------------------------------------------------------------------------
# (a) |P_g| < 3 (1/8 and 2/8) -> zero penalty (max_diff == 0.0)
# ---------------------------------------------------------------------------


def test_mimo_len_below_min_passes_zero_penalty():
    uids = ["g_1of8"] * 8 + ["g_2of8"] * 8
    rewards = [1.0] + [0.0] * 7 + [1.0, 1.0] + [0.0] * 6
    asst_lens = [25000, 1000, 2000, 3000, 4000, 5000, 6000, 7000] + [
        1000,
        15000,
        2000,
        3000,
        4000,
        5000,
        6000,
        7000,
    ]
    response_mask = torch.ones((16, 8), dtype=torch.float32)

    batch = _make_batch_from_masks(
        uids=uids,
        rewards=rewards,
        response_mask=response_mask,
        raw_rewards=rewards,
        assistant_out_tokens=asst_lens,
    )

    cfg_off = AlgoConfig(adv_estimator="grpo", adv_norm_mode="none", length_control=LengthControlConfig())
    cfg_on = AlgoConfig(
        adv_estimator="grpo",
        adv_norm_mode="none",
        length_control=LengthControlConfig(
            mimo_len_max_penalty=0.25,
            mimo_len_min_passes=3,
            mimo_len_anchor_percentile=25.0,
            mimo_len_slack=0.20,
            mimo_len_scale=1.00,
        ),
    )

    metrics_on: dict[str, float] = {}
    adv_off, ret_off = compute_grpo_outcome_advantage(
        token_level_rewards=batch.batch["token_level_rewards"],
        response_mask=batch.batch["response_mask"],
        index=batch.non_tensor_batch["uid"],
        config=cfg_off,
        non_tensor_batch=batch.non_tensor_batch,
    )
    adv_on, ret_on = compute_grpo_outcome_advantage(
        token_level_rewards=batch.batch["token_level_rewards"],
        response_mask=batch.batch["response_mask"],
        index=batch.non_tensor_batch["uid"],
        config=cfg_on,
        non_tensor_batch=batch.non_tensor_batch,
        metrics_out=metrics_on,
    )

    assert float((adv_on - adv_off).abs().max().item()) == 0.0
    assert float((ret_on - ret_off).abs().max().item()) == 0.0
    assert metrics_on["training/length_ctrl/mimo_len_triggered_group_frac"] == 0.0
    assert metrics_on["training/length_ctrl/mimo_len_mean_pass_penalty"] == 0.0
    assert metrics_on["training/length_ctrl/mimo_len_mean_l_star"] == 0.0
    assert metrics_on["training/length_ctrl/mimo_len_mean_ratio"] == 0.0


# ---------------------------------------------------------------------------
# (b) |P_g| >= 3 -> exact hand-computed formula to 1e-6, passes >= 0.75, fails == 0.0
# ---------------------------------------------------------------------------


def test_mimo_len_exact_formula_ge_min_passes():
    # Group 0: 5 passes [1000, 1000, 1500, 2000, 3000], 3 fails [5000, 15000, 80000]
    # L_star = np.percentile([1000, 1000, 1500, 2000, 3000], 25, method="linear") = 1000.0
    # Ratios = [1.0, 1.0, 1.5, 2.0, 3.0]
    # Fracs  = [0.0, 0.0, 0.3, 0.8, 1.0]
    # Pens   = [0.0, 0.0, 0.075, 0.200, 0.250]
    # Scores = [1.0, 1.0, 0.925, 0.800, 0.750, 0.0, 0.0, 0.0]
    pass_lens = [1000, 1000, 1500, 2000, 3000]
    fail_lens = [5000, 15000, 80000]
    rewards = [1.0] * 5 + [0.0] * 3
    response_mask = torch.ones((8, 6), dtype=torch.float32)

    batch = _make_batch_from_masks(
        uids=["g0"] * 8,
        rewards=rewards,
        response_mask=response_mask,
        raw_rewards=rewards,
        assistant_out_tokens=pass_lens + fail_lens,
    )
    cfg = AlgoConfig(
        adv_estimator="grpo",
        adv_norm_mode="none",
        length_control=LengthControlConfig(
            mimo_len_max_penalty=0.25,
            mimo_len_min_passes=3,
            mimo_len_anchor_percentile=25.0,
            mimo_len_slack=0.20,
            mimo_len_scale=1.00,
        ),
    )

    metrics: dict[str, float] = {}
    adv, _ = compute_grpo_outcome_advantage(
        token_level_rewards=batch.batch["token_level_rewards"],
        response_mask=batch.batch["response_mask"],
        index=batch.non_tensor_batch["uid"],
        config=cfg,
        non_tensor_batch=batch.non_tensor_batch,
        metrics_out=metrics,
    )

    expected_scores = [1.0, 1.0, 0.925, 0.800, 0.750, 0.0, 0.0, 0.0]
    expected_mean = sum(expected_scores) / 8.0
    row_advs = _row_scalar_adv(adv, response_mask)

    for i, exp_s in enumerate(expected_scores):
        assert row_advs[i] == pytest.approx(exp_s - expected_mean, abs=1e-6)

    # Recover effective shaped scores relative to 0.0-reward fails.
    fail_adv = row_advs[5]
    recovered_scores = [a - fail_adv for a in row_advs]
    for i in range(5):
        assert recovered_scores[i] >= 0.75 - 1e-6
        assert recovered_scores[i] == pytest.approx(expected_scores[i], abs=1e-6)
    for i in range(5, 8):
        assert recovered_scores[i] == pytest.approx(0.0, abs=1e-7)

    assert metrics["training/length_ctrl/mimo_len_triggered_group_frac"] == pytest.approx(1.0, abs=1e-6)
    assert metrics["training/length_ctrl/mimo_len_mean_pass_penalty"] == pytest.approx(0.105, abs=1e-6)
    assert metrics["training/length_ctrl/mimo_len_mean_l_star"] == pytest.approx(1000.0, abs=1e-6)
    assert metrics["training/length_ctrl/mimo_len_mean_ratio"] == pytest.approx(1.7, abs=1e-6)


def test_mimo_len_interpolated_l_star_exact():
    # 4 passes [1000, 1400, 2200, 4000] -> L_star = 1000 + 0.75*(1400-1000) = 1300.0
    pass_lens = [1000, 1400, 2200, 4000]
    fail_lens = [9000, 12000]
    rewards = [1.0] * 4 + [0.0] * 2
    response_mask = torch.ones((6, 4), dtype=torch.float32)

    batch = _make_batch_from_masks(
        uids=["g0"] * 6,
        rewards=rewards,
        response_mask=response_mask,
        raw_rewards=rewards,
        assistant_out_tokens=pass_lens + fail_lens,
    )
    cfg = AlgoConfig(
        adv_estimator="grpo",
        adv_norm_mode="none",
        length_control=LengthControlConfig(
            mimo_len_max_penalty=0.25,
            mimo_len_min_passes=3,
            mimo_len_anchor_percentile=25.0,
            mimo_len_slack=0.20,
            mimo_len_scale=1.00,
        ),
    )

    metrics: dict[str, float] = {}
    adv, _ = compute_grpo_outcome_advantage(
        token_level_rewards=batch.batch["token_level_rewards"],
        response_mask=batch.batch["response_mask"],
        index=batch.non_tensor_batch["uid"],
        config=cfg,
        non_tensor_batch=batch.non_tensor_batch,
        metrics_out=metrics,
    )

    l_star = 1300.0
    expected_pens = [
        0.25 * float(np.clip((L / l_star - 1.2) / 1.0, 0.0, 1.0))
        for L in pass_lens
    ]
    expected_scores = [1.0 - p for p in expected_pens] + [0.0, 0.0]
    expected_mean = sum(expected_scores) / 6.0
    row_advs = _row_scalar_adv(adv, response_mask)

    for i, exp_s in enumerate(expected_scores):
        assert row_advs[i] == pytest.approx(exp_s - expected_mean, abs=1e-6)
    assert metrics["training/length_ctrl/mimo_len_mean_l_star"] == pytest.approx(l_star, abs=1e-6)
    assert metrics["training/length_ctrl/mimo_len_mean_pass_penalty"] == pytest.approx(
        float(np.mean(expected_pens)), abs=1e-6
    )


# ---------------------------------------------------------------------------
# (c) mask=0 vision/obs padding (+50,000 masked tokens) has ZERO effect
# ---------------------------------------------------------------------------


def test_mimo_len_mask0_vision_padding_has_zero_effect():
    # Assistant output token counts (4 passes, 2 fails), measured strictly via response_mask.sum()
    # (no assistant_out_tokens in non_tensor_batch).
    asst_lens = [100, 120, 180, 300, 200, 250]
    rewards = [1.0, 1.0, 1.0, 1.0, 0.0, 0.0]

    # Compact mask (no vision/obs mask=0 tokens)
    compact_mask = torch.zeros((6, max(asst_lens)), dtype=torch.float32)
    for i, L in enumerate(asst_lens):
        compact_mask[i, :L] = 1.0

    # Padded mask with +50,000 mask=0 vision/obs tokens interleaved before, between, and after turns
    vision_pad = 50_000
    padded_mask = torch.zeros((6, max(asst_lens) + vision_pad + 100), dtype=torch.float32)
    for i, L in enumerate(asst_lens):
        half = L // 2
        rest = L - half
        # Put 20,000 vision mask=0 tokens before turn 1, 30,000 vision mask=0 tokens between turn 1 & turn 2
        padded_mask[i, 20_000 : 20_000 + half] = 1.0
        padded_mask[i, 50_000 + half : 50_000 + half + rest] = 1.0
        assert int(padded_mask[i].sum().item()) == L

    batch_compact = _make_batch_from_masks(uids=["g0"] * 6, rewards=rewards, response_mask=compact_mask)
    batch_padded = _make_batch_from_masks(uids=["g0"] * 6, rewards=rewards, response_mask=padded_mask)

    cfg = AlgoConfig(
        adv_estimator="grpo",
        adv_norm_mode="none",
        length_control=LengthControlConfig(
            mimo_len_max_penalty=0.25,
            mimo_len_min_passes=3,
            mimo_len_anchor_percentile=25.0,
            mimo_len_slack=0.20,
            mimo_len_scale=1.00,
        ),
    )

    m_compact: dict[str, float] = {}
    adv_compact, _ = compute_grpo_outcome_advantage(
        token_level_rewards=batch_compact.batch["token_level_rewards"],
        response_mask=batch_compact.batch["response_mask"],
        index=batch_compact.non_tensor_batch["uid"],
        config=cfg,
        non_tensor_batch=batch_compact.non_tensor_batch,
        metrics_out=m_compact,
    )

    m_padded: dict[str, float] = {}
    adv_padded, _ = compute_grpo_outcome_advantage(
        token_level_rewards=batch_padded.batch["token_level_rewards"],
        response_mask=batch_padded.batch["response_mask"],
        index=batch_padded.non_tensor_batch["uid"],
        config=cfg,
        non_tensor_batch=batch_padded.non_tensor_batch,
        metrics_out=m_padded,
    )

    assert _row_scalar_adv(adv_compact, compact_mask) == pytest.approx(
        _row_scalar_adv(adv_padded, padded_mask), abs=1e-6
    )
    assert m_padded["training/length_ctrl/mimo_len_mean_l_star"] == pytest.approx(
        m_compact["training/length_ctrl/mimo_len_mean_l_star"], abs=1e-6
    )
    assert m_padded["training/length_ctrl/mimo_len_mean_ratio"] == pytest.approx(
        m_compact["training/length_ctrl/mimo_len_mean_ratio"], abs=1e-6
    )
    assert m_padded["training/length_ctrl/mimo_len_mean_pass_penalty"] == pytest.approx(
        m_compact["training/length_ctrl/mimo_len_mean_pass_penalty"], abs=1e-6
    )
    # Also confirm L_star is ~115 (on assistant tokens), NOT >50,000!
    assert m_padded["training/length_ctrl/mimo_len_mean_l_star"] == pytest.approx(115.0, abs=1e-6)


# ---------------------------------------------------------------------------
# (d) exclude_cut_passes=True runs BEFORE P_g and L_star computation
# ---------------------------------------------------------------------------


def test_mimo_len_exclude_cut_passes_before_pg_and_lstar():
    cfg = AlgoConfig(
        adv_estimator="grpo",
        adv_norm_mode="none",
        length_control=LengthControlConfig(
            exclude_cut_passes=True,
            mimo_len_max_penalty=0.25,
            mimo_len_min_passes=3,
            mimo_len_anchor_percentile=25.0,
            mimo_len_slack=0.20,
            mimo_len_scale=1.00,
        ),
    )

    # Case 1: 1 cut-pass + 2 clean passes + 5 fails -> after excluding cut-pass, |P_g| = 2 < 3 -> NO MiMo penalty!
    response_mask_1 = torch.ones((8, 6), dtype=torch.float32)
    batch_1 = _make_batch_from_masks(
        uids=["g1"] * 8,
        rewards=[1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        response_mask=response_mask_1,
        raw_rewards=[1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        is_rl_cut_stop=[True, False, False, False, False, False, False, False],
        assistant_out_tokens=[120000, 1000, 8000, 5000, 5000, 5000, 5000, 5000],
    )
    out_1 = compute_advantage(batch_1, AdvantageEstimator.GRPO, config=cfg)
    assert out_1.batch["response_mask"][0].sum().item() == 0.0
    assert torch.all(out_1.batch["advantages"][0] == 0.0)
    m1 = out_1.meta_info["length_ctrl_metrics"]
    assert m1["training/length_ctrl/cut_pass_excluded_count"] == 1.0
    assert m1["training/length_ctrl/mimo_len_triggered_group_frac"] == 0.0
    assert m1["training/length_ctrl/mimo_len_mean_pass_penalty"] == 0.0
    # Both remaining clean passes stay unpenalized (equal advantage = 1 - 2/7)
    assert out_1.batch["advantages"][1, 0].item() == pytest.approx(1.0 - 2.0 / 7.0, abs=1e-6)
    assert out_1.batch["advantages"][2, 0].item() == pytest.approx(1.0 - 2.0 / 7.0, abs=1e-6)

    # Case 2: 1 cut-pass (len=500) + 3 clean passes (len=1000, 1400, 2600) + 4 fails.
    # Excluding cut-pass FIRST means P_g = [1000, 1400, 2600], L_star = 1200.0 (NOT 875.0!).
    response_mask_2 = torch.ones((8, 6), dtype=torch.float32)
    batch_2 = _make_batch_from_masks(
        uids=["g2"] * 8,
        rewards=[1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        response_mask=response_mask_2,
        raw_rewards=[1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        is_rl_cut_stop=[True, False, False, False, False, False, False, False],
        assistant_out_tokens=[500, 1000, 1400, 2600, 5000, 5000, 5000, 5000],
    )
    out_2 = compute_advantage(batch_2, AdvantageEstimator.GRPO, config=cfg)
    assert out_2.batch["response_mask"][0].sum().item() == 0.0
    assert torch.all(out_2.batch["advantages"][0] == 0.0)
    m2 = out_2.meta_info["length_ctrl_metrics"]
    assert m2["training/length_ctrl/cut_pass_excluded_count"] == 1.0
    assert m2["training/length_ctrl/mimo_len_triggered_group_frac"] == pytest.approx(1.0, abs=1e-6)
    assert m2["training/length_ctrl/mimo_len_mean_l_star"] == pytest.approx(1200.0, abs=1e-6)

    # Hand-compute penalties with L_star = 1200.0:
    # len=1000: ratio=1000/1200=0.8333 < 1.2 -> pen=0.0, score=1.0
    # len=1400: ratio=1400/1200=1.1667 < 1.2 -> pen=0.0, score=1.0
    # len=2600: ratio=2600/1200=2.1667 -> frac=(2.1666667 - 1.2)/1.0 = 0.9666667 -> pen=0.2416667, score=0.7583333
    pen_2600 = 0.25 * ((2600.0 / 1200.0) - 1.2)
    valid_scores = [1.0, 1.0, 1.0 - pen_2600, 0.0, 0.0, 0.0, 0.0]
    mean_s = sum(valid_scores) / 7.0
    for j, exp_s in enumerate(valid_scores):
        assert out_2.batch["advantages"][j + 1, 0].item() == pytest.approx(exp_s - mean_s, abs=1e-6)


# ---------------------------------------------------------------------------
# (e) trainer_base.py use_length_ctrl flag activates for mimo_len and dapo_overlong
# ---------------------------------------------------------------------------


def test_trainer_base_use_length_ctrl_flag():
    assert is_length_ctrl_enabled(None) is False
    assert is_length_ctrl_enabled(LengthControlConfig()) is False
    assert is_length_ctrl_enabled(OmegaConf.create({})) is False
    assert is_length_ctrl_enabled(LengthControlConfig(mimo_len_max_penalty=0.25)) is True
    assert is_length_ctrl_enabled(OmegaConf.create({"mimo_len_max_penalty": 0.25})) is True
    assert is_length_ctrl_enabled(LengthControlConfig(dapo_overlong_penalty_factor=0.5)) is True
    assert is_length_ctrl_enabled(OmegaConf.create({"dapo_overlong_penalty_factor": 0.5})) is True
    assert is_length_ctrl_enabled(LengthControlConfig(exclude_cut_passes=True)) is True

    # Verify PPOTrainer._compute_advantage requests "extra_fields" from TransferQueue
    # when either mimo_len_max_penalty > 0 or dapo_overlong_penalty_factor > 0.
    for lc_override in (
        {"mimo_len_max_penalty": 0.25},
        {"dapo_overlong_penalty_factor": 0.5},
    ):
        captured_fields: list[list[str]] = []

        def _fake_kv_batch_get(*, keys, partition_id, select_fields):
            captured_fields.append(list(select_fields))
            rm = torch.nested.nested_tensor([torch.ones(4, dtype=torch.float32) for _ in range(4)], layout=torch.jagged)
            rew = torch.nested.nested_tensor(
                [torch.tensor([0.0, 0.0, 0.0, 1.0 if i < 3 else 0.0]) for i in range(4)], layout=torch.jagged
            )
            zeros = torch.nested.nested_tensor([torch.zeros(4, dtype=torch.float32) for _ in range(4)], layout=torch.jagged)
            td = TensorDict(
                {
                    "uid": NonTensorStack(*["g0"] * 4),
                    "response_mask": rm,
                    "rm_scores": rew,
                    "rollout_log_probs": zeros,
                    "old_log_probs": zeros,
                    "ref_log_prob": zeros,
                    "extra_fields": NonTensorStack(
                        *[
                            NonTensorData(
                                {
                                    "reward_extra_info": {
                                        "raw_reward": 1.0 if i < 3 else 0.0,
                                        "is_rl_cut_stop": False,
                                        "assistant_out_tokens": 1000 * (i + 1),
                                    }
                                }
                            )
                            for i in range(4)
                        ]
                    ),
                },
                batch_size=(4,),
            )
            return td

        def _fake_kv_batch_put(*, keys, partition_id, fields):
            return SimpleNamespace(keys=keys, partition_id=partition_id)

        class _DummyTrainer(PPOTrainer):
            def on_sample_end(self, *args, **kwargs):
                pass

            def on_step_end(self, *args, **kwargs):
                pass

        trainer = object.__new__(_DummyTrainer)
        trainer.use_critic = False
        trainer.global_steps = 1
        trainer.config = OmegaConf.create(
            {
                "algorithm": {
                    "adv_estimator": "grpo",
                    "gamma": 1.0,
                    "lam": 1.0,
                    "norm_adv_by_std_in_grpo": False,
                    "adv_norm_mode": "none",
                    "use_kl_in_reward": False,
                    "length_control": lc_override,
                },
                "actor_rollout_ref": {"rollout": {"n": 4}},
            }
        )
        class _FakeBatch:
            def __init__(self, keys, partition_id):
                self.keys = keys
                self.partition_id = partition_id

            def __len__(self):
                return len(self.keys)

        fake_batch = _FakeBatch(keys=["g0_0_0", "g0_1_0", "g0_2_0", "g0_3_0"], partition_id="p0")
        metrics: dict[str, float] = {}
        with (
            patch("verl.trainer.ppo.v1.trainer_base.tq.kv_batch_get", side_effect=_fake_kv_batch_get),
            patch("verl.trainer.ppo.v1.trainer_base.tq.kv_batch_put", side_effect=_fake_kv_batch_put),
        ):
            trainer._compute_advantage(fake_batch, metrics)

        assert len(captured_fields) == 1
        assert "extra_fields" in captured_fields[0]
        if "mimo_len_max_penalty" in lc_override:
            assert metrics["training/length_ctrl/mimo_len_triggered_group_frac"] == pytest.approx(1.0, abs=1e-6)
        if "dapo_overlong_penalty_factor" in lc_override:
            assert "training/length_ctrl/dapo_overlong_triggered_frac" in metrics


# ---------------------------------------------------------------------------
# (f) dapo_overlong fix: pass-only (fails stay 0.0) and ignores mask=0 tokens
# ---------------------------------------------------------------------------


def test_dapo_overlong_fix_pass_only_and_ignores_mask0():
    # expected_len = max_len - buffer_len = 1000 - 400 = 600
    cfg = AlgoConfig(
        adv_estimator="grpo",
        adv_norm_mode="none",
        length_control=LengthControlConfig(
            dapo_overlong_max_len=1000,
            dapo_overlong_buffer_len=400,
            dapo_overlong_penalty_factor=0.5,
        ),
    )

    # Row 0: pass, 500 mask=1 tokens + 50,000 mask=0 vision tokens -> asst_len=500 <= 600 -> pen=0.0, score=1.0
    # Row 1: pass, 800 mask=1 tokens + 50,000 mask=0 vision tokens -> asst_len=800 -> pen=(200/400)*0.5=0.25, score=0.75
    # Row 2: fail, 1200 mask=1 tokens + 50,000 mask=0 vision tokens -> FAIL, untouched -> pen=0.0, score=0.0
    # Row 3: fail, 200 mask=1 tokens -> FAIL, untouched -> pen=0.0, score=0.0
    total_len = 52_000
    response_mask = torch.zeros((4, total_len), dtype=torch.float32)
    response_mask[0, 50_000 : 50_500] = 1.0
    response_mask[1, 50_000 : 50_800] = 1.0
    response_mask[2, 50_000 : 51_200] = 1.0
    response_mask[3, 0:200] = 1.0

    batch = _make_batch_from_masks(
        uids=["g0"] * 4,
        rewards=[1.0, 1.0, 0.0, 0.0],
        response_mask=response_mask,
        raw_rewards=[1.0, 1.0, 0.0, 0.0],
    )

    metrics: dict[str, float] = {}
    adv, _ = compute_grpo_outcome_advantage(
        token_level_rewards=batch.batch["token_level_rewards"],
        response_mask=batch.batch["response_mask"],
        index=batch.non_tensor_batch["uid"],
        config=cfg,
        non_tensor_batch=batch.non_tensor_batch,
        metrics_out=metrics,
    )

    expected_scores = [1.0, 0.75, 0.0, 0.0]
    expected_mean = sum(expected_scores) / 4.0
    row_advs = _row_scalar_adv(adv, response_mask)

    for i, exp_s in enumerate(expected_scores):
        assert row_advs[i] == pytest.approx(exp_s - expected_mean, abs=1e-6)
    # Both fails (1200-tok + 50k vision pad vs 200-tok) have identical advantage -> exact 0.0 score!
    assert row_advs[2] == pytest.approx(row_advs[3], abs=1e-7)
    assert metrics["training/length_ctrl/dapo_overlong_triggered_frac"] == pytest.approx(1.0 / 4.0, abs=1e-6)
    assert metrics["training/length_ctrl/dapo_overlong_mean_penalty"] == pytest.approx(0.25 / 4.0, abs=1e-6)
