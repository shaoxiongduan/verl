import numpy as np
import pytest
import torch

from verl.trainer.config.algorithm import AlgoConfig, LengthControlConfig
from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage


def _make_group_batch(rewards, lengths, group_ids):
    max_len = max(lengths)
    bsz = len(rewards)
    token_level_rewards = torch.zeros((bsz, max_len), dtype=torch.float32)
    response_mask = torch.zeros((bsz, max_len), dtype=torch.float32)
    for i, (r, L) in enumerate(zip(rewards, lengths, strict=True)):
        response_mask[i, :L] = 1.0
        token_level_rewards[i, L - 1] = float(r)
    return token_level_rewards, response_mask, np.array(group_ids, dtype=object)


def test_opo_length_weighted_baseline_exact_zero_token_mean_and_50_50_mass():
    """OPO Eq. 10: with 1.7x longer FAILs than PASSes, token-weighted advantage mean == 0 and neg mass == 50.0%."""
    rewards = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    lengths = [30, 32, 34, 52, 55, 58, 54, 56]
    gids = ["g0"] * 8
    tlr, mask, idx = _make_group_batch(rewards, lengths, gids)

    # Standard GRPO baseline has strong negative skew
    m_grpo = {}
    adv_grpo, _ = compute_grpo_outcome_advantage(
        token_level_rewards=tlr,
        response_mask=mask,
        index=idx,
        norm_adv_by_std_in_grpo=True,
        config=AlgoConfig(length_control=LengthControlConfig(length_weighted_baseline=False)),
        metrics_out=m_grpo,
    )
    grpo_tok_mean = (adv_grpo * mask).sum() / mask.sum()
    assert grpo_tok_mean.item() < -0.10

    # OPO length-weighted baseline yields exact 0.0 token mean, unit token RMS, exact 50/50 mass!
    m_opo = {}
    adv_opo, _ = compute_grpo_outcome_advantage(
        token_level_rewards=tlr,
        response_mask=mask,
        index=idx,
        norm_adv_by_std_in_grpo=True,
        config=AlgoConfig(length_control=LengthControlConfig(length_weighted_baseline=True)),
        metrics_out=m_opo,
    )
    opo_tok_mean = (adv_opo * mask).sum() / mask.sum()
    opo_tok_rms = torch.sqrt(((adv_opo ** 2) * mask).sum() / mask.sum())
    assert opo_tok_mean.item() == pytest.approx(0.0, abs=1e-5)
    assert opo_tok_rms.item() == pytest.approx(1.0, abs=1e-4)
    assert m_opo["training/length_ctrl/opo_baseline_active"] == 1.0
    assert m_opo["training/length_ctrl/neg_token_adv_mass_frac"] == pytest.approx(0.5, abs=1e-5)


def test_opo_with_cut_pass_exclusion_and_multi_group():
    """OPO preserves exact 50/50 per-group mass even when cut PASSes are excluded and groups differ."""
    rewards = [1.0, 1.0, 0.0, 0.0,   1.0, 0.0, 0.0, 0.0]
    lengths = [90,  25,  60,  50,    20,  40,  45,  55]
    gids = ["g0", "g0", "g0", "g0", "g1", "g1", "g1", "g1"]
    tlr, mask, idx = _make_group_batch(rewards, lengths, gids)

    cfg = AlgoConfig(
        length_control=LengthControlConfig(
            exclude_cut_passes=True,
            length_weighted_baseline=True,
        )
    )
    ntb = {
        "raw_reward": np.array(rewards, dtype=object),
        "is_rl_cut_stop": np.array([True, False, False, False, False, True, False, False], dtype=bool),
        "assistant_out_tokens": np.array(lengths, dtype=object),
    }
    m = {}
    excl = []
    adv, _ = compute_grpo_outcome_advantage(
        token_level_rewards=tlr,
        response_mask=mask,
        index=idx,
        norm_adv_by_std_in_grpo=True,
        config=cfg,
        non_tensor_batch=ntb,
        metrics_out=m,
        excluded_mask_out=excl,
    )
    assert excl == [True, False, False, False, False, False, False, False]
    assert adv[0].abs().sum().item() == 0.0
    eff = mask.clone()
    eff[0] = 0.0
    # Each group sums to 0 independently
    assert (adv[1:4] * eff[1:4]).sum().item() == pytest.approx(0.0, abs=1e-4)
    assert (adv[4:8] * eff[4:8]).sum().item() == pytest.approx(0.0, abs=1e-4)
    assert m["training/length_ctrl/neg_token_adv_mass_frac"] == pytest.approx(0.5, abs=1e-5)


def test_opo_equal_rewards_zero_advantage_no_nan():
    rewards = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
    lengths = [20, 40, 60, 80, 15, 30, 45, 60]
    gids = ["z"] * 4 + ["o"] * 4
    tlr, mask, idx = _make_group_batch(rewards, lengths, gids)
    adv, _ = compute_grpo_outcome_advantage(
        token_level_rewards=tlr,
        response_mask=mask,
        index=idx,
        norm_adv_by_std_in_grpo=True,
        config=AlgoConfig(length_control=LengthControlConfig(length_weighted_baseline=True)),
    )
    assert not torch.isnan(adv).any()
    assert adv.abs().max().item() == 0.0
