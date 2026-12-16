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
"""CPU-only unit tests for Pre-v11 P0/P1/P2 audit fixes."""

import importlib.util
import os
import subprocess
import sys
import types
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.nn as nn
from tensordict import TensorDict

from verl.trainer.config.algorithm import RolloutCorrectionConfig
from verl.trainer.ppo.v1.utils import MetricsAggregator
from verl.utils.logger.metric import AggregationType, Metric
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.padding import left_right_2_no_padding
from verl.workers.config import ActorConfig, PolicyLossConfig
from verl.workers.utils.losses import ppo_loss

VERL_ROOT = Path(__file__).resolve().parents[4]
RUN_SH = VERL_ROOT / "examples" / "rstack_qwen4_nvl72" / "run_nvl72_qwen4_async_sc.sh"
LAUNCHER_PY = VERL_ROOT / "examples" / "rstack_qwen4_nvl72" / "launch_async_sc_nvl72.py"
SCRIPTS_LAUNCHER_PY = Path("/home/hal-shared/yuxuan-afd/shared/code/hal-shao/scripts/launch_async_sc_nvl72.py")


# --------------------------------------------------------------------------- #
# P0-1: Deterministic _get_veomni_fsdp_basic_modules across PYTHONHASHSEED
# --------------------------------------------------------------------------- #


def test_p0_1_veomni_basic_modules_deterministic_across_hash_seeds():
    pytest.importorskip("veomni")
    code = r"""
import types
import torch.nn as nn
from verl.workers.engine.veomni.transformer_impl import _get_veomni_fsdp_basic_modules
from veomni.utils import recompute_utils

class Qwen4ExpTextDecoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4)

class Qwen4ExpVisionBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4)
        for p in self.parameters():
            p.requires_grad_(False)

class DummyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(16, 4)
        self.layers = nn.ModuleList([Qwen4ExpTextDecoderLayer() for _ in range(4)])

class DummyVisual(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([Qwen4ExpVisionBlock() for _ in range(3)])

class DummyInner(nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = DummyLM()
        self.visual = DummyVisual()

class DummyQwen4(nn.Module):
    _no_split_modules = ["Qwen4ExpVisionBlock", "Qwen4ExpDecoderLayer", "Qwen4ExpTextDecoderLayer"]
    def __init__(self):
        super().__init__()
        self.config = types.SimpleNamespace(tie_word_embeddings=False, text_config=types.SimpleNamespace(tie_word_embeddings=False))
        self.model = DummyInner()
        self.lm_head = nn.Linear(4, 16, bias=False)
    def get_input_embeddings(self):
        return self.model.language_model.embed_tokens
    def get_output_embeddings(self):
        return self.lm_head

m = DummyQwen4()
bm = _get_veomni_fsdp_basic_modules(m, extra_basic_modules=["ZCustomBlock"])
assert bm.index("Qwen4ExpTextDecoderLayer") < bm.index("Qwen4ExpVisionBlock"), bm
assert bm.index("ZCustomBlock") < bm.index("Qwen4ExpVisionBlock"), bm
assert bm.index("Qwen4ExpVisionBlock") < bm.index("lm_head.Linear"), bm
assert bm.index("Qwen4ExpVisionBlock") < bm.index("model.language_model.embed_tokens.Embedding"), bm
assert bm == [
    "Qwen4ExpDecoderLayer",
    "Qwen4ExpTextDecoderLayer",
    "ZCustomBlock",
    "Qwen4ExpVisionBlock",
    "lm_head.Linear",
    "model.language_model.embed_tokens.Embedding",
], bm

main_stack, excluded = recompute_utils.discover_block_stack(m, basic_modules=bm)
assert main_stack is not None and main_stack.fqn == "model.language_model.layers", f"wrong stack: {main_stack}, excluded={excluded}"
assert [s.fqn for s in excluded] == ["model.visual.blocks"], excluded
print("OK", bm[0], main_stack.fqn)
"""
    for seed in range(1, 11):
        env = {**os.environ, "PYTHONHASHSEED": str(seed), "CUDA_VISIBLE_DEVICES": ""}
        res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"seed={seed} failed:\nSTDOUT:{res.stdout}\nSTDERR:{res.stderr}"
        assert "model.language_model.layers" in res.stdout


# --------------------------------------------------------------------------- #
# P1-2: VeOmniEngine.forward_backward_batch pops model_output during training
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "forward_only,return_model_output,expect_kept",
    [
        (False, False, False),
        (False, True, True),
        (True, False, True),
    ],
)
def test_p1_2_veomni_forward_backward_batch_pops_model_output(
    monkeypatch, forward_only, return_model_output, expect_kept
):
    pytest.importorskip("veomni")
    from verl.workers.engine.veomni import transformer_impl

    eng = object.__new__(transformer_impl.VeOmniEngine)
    eng.enable_routing_replay = False
    eng._router_replay = None
    eng.get_data_parallel_group = lambda: None
    eng.get_data_parallel_size = lambda: 1

    monkeypatch.setattr(
        transformer_impl.parallel_state,
        "get_parallel_state",
        lambda: types.SimpleNamespace(ulysses_size=1),
    )
    monkeypatch.setattr(transformer_impl, "get_device_id", lambda: torch.device("cpu"))
    monkeypatch.setattr(transformer_impl.torch.distributed, "all_reduce", lambda *a, **k: None)
    monkeypatch.setattr(transformer_impl, "maybe_assign_prompt_token_weights", lambda *a, **k: None)

    mb_a = TensorDict({"x": torch.ones(1, 4)}, batch_size=[1])
    mb_b = TensorDict({"x": torch.ones(1, 4)}, batch_size=[1])
    monkeypatch.setattr(transformer_impl, "prepare_micro_batches", lambda **kw: ([mb_a, mb_b], [[0], [1]]))

    def fake_forward_step(mb, loss_function, forward_only):
        p = torch.tensor(1.0, requires_grad=not forward_only)
        loss = p * 2.0
        meta_info = {"metrics": {}, "model_output": {"log_probs": torch.zeros(1, 4)}}
        return loss, meta_info

    eng.forward_step = fake_forward_step

    captured = {}

    def fake_postprocess(output_lst, indices, data):
        captured["output_lst"] = output_lst
        return {"ok": True}

    monkeypatch.setattr(transformer_impl, "postprocess_batch_func", fake_postprocess)

    data = TensorDict({"loss_mask": torch.ones(2, 4)}, batch_size=[2])
    if return_model_output:
        tu.assign_non_tensor(data, return_model_output=True)

    eng.forward_backward_batch(data, loss_function=lambda *a, **k: None, forward_only=forward_only)
    assert len(captured["output_lst"]) == 2
    for meta in captured["output_lst"]:
        assert ("model_output" in meta) is expect_kept


# --------------------------------------------------------------------------- #
# P0-3: MetricsAggregator never doubles curriculum/* cumulative gauges
# --------------------------------------------------------------------------- #


def test_p0_3_metrics_aggregator_curriculum_uses_last():
    agg = MetricsAggregator()
    agg.add_step_metrics(
        {
            "curriculum/promotions_total": 38,
            "curriculum/total_observed_groups": 900,
            "curriculum/retirements_total": 2,
            "curriculum/demotions_total": 1,
            "curriculum/reactivations_total": 3,
            "curriculum/quarantines_total": 0,
            "curriculum/n_active_frontier": 296,
            "actor/lr": 7.5e-7,
            "some/total_tokens": 100,
        },
        sample_count=32,
    )
    agg.add_step_metrics(
        {
            "curriculum/promotions_total": 38,
            "curriculum/total_observed_groups": 954,
            "curriculum/retirements_total": 2,
            "curriculum/demotions_total": 1,
            "curriculum/reactivations_total": 4,
            "curriculum/quarantines_total": 1,
            "curriculum/n_active_frontier": 297,
            "actor/lr": 1.5e-6,
            "some/total_tokens": 200,
        },
        sample_count=32,
    )
    out = agg.get_aggregated_metrics()
    assert out["curriculum/promotions_total"] == pytest.approx(38.0)
    assert out["curriculum/total_observed_groups"] == pytest.approx(954.0)
    assert out["curriculum/retirements_total"] == pytest.approx(2.0)
    assert out["curriculum/demotions_total"] == pytest.approx(1.0)
    assert out["curriculum/reactivations_total"] == pytest.approx(4.0)
    assert out["curriculum/quarantines_total"] == pytest.approx(1.0)
    assert out["curriculum/n_active_frontier"] == pytest.approx(297.0)
    assert out["actor/lr"] == pytest.approx(1.5e-6)
    # Non-curriculum total metrics still sum as before
    assert out["some/total_tokens"] == pytest.approx(300.0)


# --------------------------------------------------------------------------- #
# P2-1 / F6: sc_sampler_head_mass & sc_train_head_mass globally token-weighted
# --------------------------------------------------------------------------- #


def _build_sc_microbatch(response_length, mask_active, head_s, head_t, tail_s, dp_size, global_tokens):
    prompt_length = 2
    sequence_length = prompt_length + response_length
    mask = torch.ones(1, response_length, dtype=torch.long) if mask_active else torch.zeros(1, response_length, dtype=torch.long)
    data = TensorDict(
        {
            "prompts": torch.zeros(1, prompt_length, dtype=torch.long),
            "responses": torch.zeros(1, response_length, dtype=torch.long),
            "input_ids": torch.zeros(1, sequence_length, dtype=torch.long),
            "attention_mask": torch.ones(1, sequence_length, dtype=torch.long),
            "position_ids": torch.arange(sequence_length).unsqueeze(0),
            "response_mask": mask,
            "old_log_probs": torch.zeros(1, response_length),
            "advantages": torch.zeros(1, response_length),
        },
        batch_size=[1],
    )
    tu.assign_non_tensor(data, dp_size=dp_size, batch_num_tokens=global_tokens, global_batch_size=2)
    data = left_right_2_no_padding(data)

    def packed(val):
        row = torch.full((sequence_length,), 999.0)
        row[prompt_length - 1 : prompt_length - 1 + response_length] = val
        return torch.nested.as_nested_tensor([row], layout=torch.jagged)

    zero = torch.nested.as_nested_tensor([torch.zeros(sequence_length)], layout=torch.jagged)
    model_output = {
        "log_probs": zero,
        "sc_correction": zero,
        "sc_sampler_head_mass": packed(head_s),
        "sc_train_head_mass": packed(head_t),
        "sc_sampler_tail_mass": packed(tail_s),
        "sc_support_aligned": packed(1.0),
        "sc_support_unknown": packed(0.0),
    }
    config = ActorConfig(
        strategy="fsdp",
        rollout_n=1,
        ppo_micro_batch_size_per_gpu=1,
        policy_loss=PolicyLossConfig(
            loss_mode="bypass_mode", rollout_correction=RolloutCorrectionConfig.bypass_pg_sc()
        ),
        loss_agg_mode="token-mean",
    )
    _, metrics = ppo_loss(config, model_output, data)
    return metrics


def test_p2_1_sc_head_mass_ignores_zero_token_excluded_microbatch():
    # mb0 has 10 valid tokens; mb1 is an excluded cut-pass microbatch with 0 valid tokens.
    m0 = _build_sc_microbatch(10, True, head_s=0.99, head_t=0.98, tail_s=0.01, dp_size=1, global_tokens=10)
    m1 = _build_sc_microbatch(8, False, head_s=0.0, head_t=0.0, tail_s=0.0, dp_size=1, global_tokens=10)

    for key in ("actor/sc_sampler_head_mass", "actor/sc_train_head_mass", "actor/sc_sampler_tail_mass"):
        assert m0[key].aggregation is AggregationType.SUM
        assert m1[key].aggregation is AggregationType.SUM

    rank_metrics = {}
    for m in (m0, m1):
        for key in ("actor/sc_sampler_head_mass", "actor/sc_train_head_mass", "actor/sc_sampler_tail_mass"):
            rank_metrics.setdefault(key, m[key].init_list()).extend(m[key])

    combined = {k: Metric.aggregate_dp([v]) for k, v in rank_metrics.items()}
    assert combined["actor/sc_sampler_head_mass"] == pytest.approx(0.99)
    assert combined["actor/sc_train_head_mass"] == pytest.approx(0.98)
    assert combined["actor/sc_sampler_head_mass"] + combined["actor/sc_sampler_tail_mass"] == pytest.approx(1.0)


def test_p2_1_sc_head_mass_falls_back_to_mean_when_global_tokens_none():
    m0 = _build_sc_microbatch(10, True, head_s=0.95, head_t=0.94, tail_s=0.05, dp_size=1, global_tokens=None)
    assert m0["actor/sc_sampler_head_mass"].aggregation is AggregationType.MEAN
    assert m0["actor/sc_train_head_mass"].aggregation is AggregationType.MEAN
    assert Metric.aggregate_dp([m0["actor/sc_sampler_head_mass"]]) == pytest.approx(0.95)
    assert Metric.aggregate_dp([m0["actor/sc_train_head_mass"]]) == pytest.approx(0.94)


# --------------------------------------------------------------------------- #
# P1-5 / F3 / F1 guard / Sweep 4: run_nvl72_qwen4_async_sc.sh & launcher
# --------------------------------------------------------------------------- #


def _load_launcher(path: Path):
    spec = importlib.util.spec_from_file_location(f"launcher_{path.stem}_{abs(hash(str(path)))}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_run_sh_safe_defaults_and_recompute_forwarding(tmp_path):
    env = {
        **os.environ,
        "DRY_RUN_HYDRA": "1",
        "OUT": str(tmp_path / "out"),
        "RSTACK_RUNS": str(tmp_path / "rstack_runs"),
    }
    env.pop("FILTER_GROUPS_METRIC", None)
    env.pop("SAVE_CONTENTS", None)
    env.pop("LOAD_CONTENTS", None)
    env.pop("VEOMNI_RECOMPUTE_LAYERS", None)
    env.pop("TQ_PIXEL_VALUES_DTYPE", None)

    res = subprocess.run(["bash", str(RUN_SH)], env=env, capture_output=True, text=True, check=True)
    lines = res.stdout.splitlines()
    assert "algorithm.filter_groups.metric=raw_reward" in lines
    assert "actor_rollout_ref.actor.checkpoint.save_contents=[model,optimizer,extra]" in lines
    assert "actor_rollout_ref.actor.checkpoint.load_contents=[model,optimizer,extra]" in lines
    assert not any("VEOMNI_RECOMPUTE_LAYERS" in ln for ln in lines)

    # When VEOMNI_RECOMPUTE_LAYERS and TQ_PIXEL_VALUES_DTYPE are set, they are forwarded
    env2 = {**env, "VEOMNI_RECOMPUTE_LAYERS": "20", "TQ_PIXEL_VALUES_DTYPE": "bfloat16"}
    res2 = subprocess.run(["bash", str(RUN_SH)], env=env2, capture_output=True, text=True, check=True)
    lines2 = res2.stdout.splitlines()
    assert "+ray_kwargs.ray_init.runtime_env.env_vars.VEOMNI_RECOMPUTE_LAYERS=20" in lines2
    assert "actor_rollout_ref.rollout.agent.tq_pixel_values_dtype=bfloat16" in lines2
    assert "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_TQ_PIXEL_VALUES_DTYPE=bfloat16" in lines2


def test_run_sh_parquet_path_check_passes_and_fails_fast(tmp_path):
    r_dir = tmp_path / "rstack_v67"
    ru_dir = tmp_path / "robouniverse_v67"
    other_dir = tmp_path / "rstack_v6_old"
    r_dir.mkdir()
    ru_dir.mkdir()
    other_dir.mkdir()

    def write_pq(path: Path, rows: list[dict]):
        pq.write_table(pa.Table.from_pylist(rows), path)

    valid_train = tmp_path / "train_ok.parquet"
    valid_val = tmp_path / "val_ok.parquet"
    write_pq(
        valid_train,
        [
            {
                "data_source": "libero",
                "extra_info": {
                    "env": {"args": {"cwd": str(r_dir)}},
                    "sandbox": {"prompt": str(r_dir / "prompts" / "shell.md")},
                    "episode": {"task": "libero_spatial/0"},
                },
            },
            {
                "data_source": "robouniverse",
                "extra_info": {
                    "env": {"args": {"cwd": str(ru_dir)}},
                    "sandbox": {"prompt": str(r_dir / "prompts" / "shell.md")},
                    "episode": {"task": "000098_sweep"},
                },
            },
        ],
    )
    write_pq(
        valid_val,
        [
            {
                "data_source": "libero",
                "extra_info": {
                    "env": {"args": {"cwd": str(r_dir)}},
                    "sandbox": {"prompt": str(r_dir / "prompts" / "shell.md")},
                    "episode": {"task": "libero_spatial/1"},
                },
            }
        ],
    )

    base_env = {
        **os.environ,
        "CHECK_PARQUET_ONLY": "1",
        "OUT": str(tmp_path / "out"),
        "RSTACK_RUNS": str(tmp_path / "rstack_runs"),
        "R": str(r_dir),
        "ROBOUNIVERSE_SRC": str(ru_dir),
        "TRAIN_FILES": str(valid_train),
        "VAL_FILES": str(valid_val),
    }
    res_ok = subprocess.run(["bash", str(RUN_SH)], env=base_env, capture_output=True, text=True, check=False)
    assert res_ok.returncode == 0, f"Expected pass:\n{res_ok.stdout}\n{res_ok.stderr}"
    assert "[startup-check]" in res_ok.stdout
    assert "Verified" in res_ok.stdout

    # Mismatched cwd must abort with clear error
    bad_train = tmp_path / "train_bad.parquet"
    write_pq(
        bad_train,
        [
            {
                "data_source": "libero",
                "extra_info": {
                    "env": {"args": {"cwd": str(other_dir)}},
                    "sandbox": {"prompt": str(r_dir / "prompts" / "shell.md")},
                    "episode": {"task": "libero_spatial/0"},
                },
            }
        ],
    )
    res_bad = subprocess.run(
        ["bash", str(RUN_SH)],
        env={**base_env, "TRAIN_FILES": str(bad_train)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_bad.returncode != 0
    assert "FATAL: Parquet checkout path mismatch" in res_bad.stderr
    assert "env.args.cwd" in res_bad.stderr

    # SKIP_PARQUET_PATH_CHECK=1 bypasses the failure
    res_skip = subprocess.run(
        ["bash", str(RUN_SH)],
        env={**base_env, "TRAIN_FILES": str(bad_train), "SKIP_PARQUET_PATH_CHECK": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_skip.returncode == 0


@pytest.mark.parametrize("launcher_path", [LAUNCHER_PY, SCRIPTS_LAUNCHER_PY])
def test_launcher_dry_run_hydra_matches_live_env(tmp_path, launcher_path):
    if not launcher_path.exists():
        pytest.skip(f"{launcher_path} not present")
    mod = _load_launcher(launcher_path)
    cfg = {
        "tag": "test_dry_run_v11",
        "data_dir": str(tmp_path),
        "verl_src": str(VERL_ROOT),
        "rstack_src": str(tmp_path),
        "robouniverse_src": str(tmp_path),
        "run_script": str(RUN_SH),
        "trainer_nnodes": 2,
        "trainer_ngpus": 4,
        "rollout_nnodes": 2,
        "rollout_ngpus": 4,
        "tp": 1,
        "ep": 8,
        "sp": 2,
        "ple": 8,
        "batch": 64,
        "mini_batch": 32,
        "lr": "1.5e-6",
        "lr_scheduler": "constant",
        "lr_min": "0.0",
        "lr_warmup": 0,
        "weight_decay": "0.01",
        "norm_adv_std": "True",
        "adv_norm_mode": "group",
        "loss_agg_mode": "token-mean",
        "loss_scale_factor": 4096,
        "loss_type": "reinforce",
        "clip_ratio_low": 0.2,
        "clip_ratio_high": 0.2,
        "use_kl_loss": "False",
        "kl_loss_coef": "0.003",
        "kl_loss_type": "low_var_kl",
        "freeze_vision": "True",
        "kv_cache_dtype": "nvfp4",
        "rollout_is": "token",
        "rollout_is_threshold": 2.0,
        "data_shuffle": "False",
        "val_n": 4,
        "val_top_p": 1.0,
        "record_mode": "sample",
        "n": 8,
        "workers": 16,
        "steps": 10,
        "save_freq": 10,
        "max_ckpts": 6,
        "test_freq": -1,
        "prompt_len": 10240,
        "resp_len": 124928,
        "util": 0.8,
        "filter_groups": "True",
        "filter_groups_metric": "raw_reward",
        "exclude_cut_passes": "True",
        "cut_pass_reward_threshold": 0.5,
        "enable_group_rel_shaping": "True",
        "sr_gate_threshold": 0.75,
        "group_rel_max_penalty": 0.15,
        "group_rel_percentile": 50.0,
        "group_rel_spread_floor": 8000,
        "min_pass_reward": 0.60,
        "toggle_period_steps": 0,
        "param_offload": "False",
        "optim_offload": "False",
        "optim_state_offload": "none",
        "swap_mem_frac": 0.35,
        "async_act_offload": "False",
        "low_prec_rs": "True",
        "veomni_compile_hyper_conn": "0",
        "veomni_recompute_layers": "24",
        "tq_pixel_values_dtype": "bfloat16",
        "save_contents": "[model,optimizer,extra]",
        "load_contents": "[model,optimizer,extra]",
        "param_sync_step": 2,
        "max_off_policy_threshold": 4,
        "max_off_policy_strategy": "drop",
        "watermark_batches": 1.0,
        "max_outstanding_batches": 1.8,
        "topk_log_probs": 64,
        "bucket_mb": 1024,
        "tq_storage_units": 8,
        "fleet_max_uses": 4,
    }
    live_env = mod._build_train_env({}, cfg, ray_address="127.0.0.1:6440", dry_run=False)
    dry_env = mod._build_train_env({}, cfg, dry_run=True)

    for k in (
        "LOW_PREC_RS",
        "LOSS_SCALE_FACTOR",
        "VEOMNI_COMPILE_HYPER_CONN",
        "VEOMNI_RECOMPUTE_LAYERS",
        "TQ_PIXEL_VALUES_DTYPE",
        "SAVE_CONTENTS",
        "LOAD_CONTENTS",
    ):
        assert k in live_env and k in dry_env, f"Missing {k}"
        assert live_env[k] == dry_env[k], f"Mismatch for {k}: {live_env[k]} vs {dry_env[k]}"

    # Also invoke CLI --dry-run-hydra end-to-end
    cli_env = {**os.environ, "OUT": str(tmp_path / "out")}
    res = subprocess.run(
        [
            sys.executable,
            str(launcher_path),
            "--trainer-nodes",
            "10.0.0.1,10.0.0.2",
            "--rollout-nodes",
            "10.0.0.3,10.0.0.4",
            "--tag",
            "test_cli_dry_v11",
            "--run-script",
            str(RUN_SH),
            "--rstack-src",
            str(tmp_path),
            "--trainer-ngpus",
            "4",
            "--rollout-ngpus",
            "4",
            "--low-prec-rs",
            "True",
            "--loss-scale-factor",
            "4096",
            "--veomni-compile-hyper-conn",
            "0",
            "--veomni-recompute-layers",
            "24",
            "--tq-pixel-values-dtype",
            "bfloat16",
            "--save-contents",
            "[model,optimizer,extra]",
            "--load-contents",
            "[model,optimizer,extra]",
            "--dry-run-hydra",
        ],
        env=cli_env,
        capture_output=True,
        text=True,
        check=True,
    )
    out_lines = res.stdout.splitlines()
    assert "actor_rollout_ref.actor.veomni.low_precision_reduce_scatter_comm=True" in out_lines
    assert "actor_rollout_ref.actor.loss_scale_factor=4096" in out_lines
    assert "+ray_kwargs.ray_init.runtime_env.env_vars.VEOMNI_COMPILE_HYPER_CONN='0'" in out_lines
    assert "+ray_kwargs.ray_init.runtime_env.env_vars.VEOMNI_RECOMPUTE_LAYERS=24" in out_lines
    assert "actor_rollout_ref.rollout.agent.tq_pixel_values_dtype=bfloat16" in out_lines
    assert "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_TQ_PIXEL_VALUES_DTYPE=bfloat16" in out_lines
    assert "actor_rollout_ref.actor.checkpoint.save_contents=[model,optimizer,extra]" in out_lines
    assert "actor_rollout_ref.actor.checkpoint.load_contents=[model,optimizer,extra]" in out_lines
    assert "algorithm.filter_groups.metric=raw_reward" in out_lines
