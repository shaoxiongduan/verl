#!/usr/bin/env python3
"""Comprehensive unit test suite & 50-step simulation for `rstack_simple_sampler.py`
and the clean 793-task dataset (`v12_6_muse15_clean793`).
"""
from __future__ import annotations

from collections import Counter, defaultdict
import inspect
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pyarrow.parquet as pq
import pytest

SCRIPTS_DIR = Path("/home/hal-shared/yuxuan-afd/shared/code/hal-shao/scripts")
VERL_DIR = Path("/home/hal-shared/yuxuan-afd/shared/code/hal-shao/verl_v12_muse")
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
if str(VERL_DIR) not in sys.path:
    sys.path.insert(0, str(VERL_DIR))

import rstack_simple_sampler as rss  # noqa: E402

DS_793 = Path("/home/hal-shared/yuxuan-afd/shared/runs/hal-shao/datasets/v12_6_muse15_clean793")
DS_790 = Path("/home/hal-shared/yuxuan-afd/shared/runs/hal-shao/datasets/v12_6_muse15_clean790")
DS_606 = Path("/home/hal-shared/yuxuan-afd/shared/runs/hal-shao/datasets/v12_5_muse15_606tasks")
DS_PROBE = Path("/home/hal-shared/yuxuan-afd/shared/runs/hal-shao/datasets/v12_5_muse15_diag_probe")


@pytest.fixture(scope="module")
def clean793_catalog() -> dict[str, dict]:
    _, _, catalog = rss.load_heterogeneous_parquets([DS_793 / "train.parquet"])
    return catalog


@pytest.fixture(scope="module")
def clean790_catalog() -> dict[str, dict]:
    _, _, catalog = rss.load_heterogeneous_parquets([DS_790 / "train.parquet"])
    return catalog


@pytest.fixture(scope="module")
def clean790_config() -> rss.SimpleSamplerConfig:
    raw = json.loads((DS_790 / "simple_sampler_config.json").read_text(encoding="utf-8"))
    return rss.SimpleSamplerConfig.from_dict(raw)


@pytest.fixture(scope="module")
def clean793_config() -> rss.SimpleSamplerConfig:
    raw = json.loads((DS_793 / "simple_sampler_config.json").read_text(encoding="utf-8"))
    return rss.SimpleSamplerConfig.from_dict(raw)


# --------------------------------------------------------------------------- #
# 1. Dataset Integrity & Arm Classification on ALL 793 Tasks
# --------------------------------------------------------------------------- #


def test_dataset_v12_6_clean793_integrity(clean793_catalog: dict[str, dict]) -> None:
    manifest = json.loads((DS_793 / "dataset_manifest.json").read_text(encoding="utf-8"))
    assert len(clean793_catalog) == 793
    assert manifest["counts"]["train_unique_tasks"] == 793
    assert manifest["counts"]["quarantined_tasks"] == 13
    assert manifest["counts"]["added_agx200_tasks"] == 200

    # Verify val.parquet symlink -> val_ood_149_clean.parquet
    val_link = DS_793 / "val.parquet"
    assert val_link.is_symlink()
    assert val_link.resolve() == (DS_606 / "val_ood_149_clean.parquet").resolve()

    # Verify all 13 quarantined tasks are absent from train.parquet
    for qtid in manifest["quarantined_13"]:
        assert qtid not in clean793_catalog, f"Quarantined task leaked into train.parquet: {qtid}"

    # Verify all 200 probe_unseen_agx200 tasks are present with train schema
    probe_manifest = json.loads((DS_PROBE / "probe_manifest.json").read_text(encoding="utf-8"))
    agx200 = set(probe_manifest["tasks"]["probe_unseen_agx200"])
    assert len(agx200) == 200
    assert agx200.issubset(clean793_catalog.keys())

    # Verify agx200 rows use rstack/robouniverse_mujoco + 8 seeds + obj_pose_rand + rgbd_realism
    rows = pq.read_table(DS_793 / "train.parquet").to_pylist()
    agx200_rows = [r for r in rows if r["extra_info"]["episode"]["task"] in agx200]
    assert len(agx200_rows) == 200 * 8
    for r in agx200_rows[:16]:
        assert r["data_source"] == "rstack/robouniverse_mujoco"
        opts = r["extra_info"]["episode"]["options"]
        assert opts["budget"] == 460
        assert isinstance(opts["obj_pose_rand"], dict)
        assert isinstance(opts["rgbd_realism"], dict)

    # Verify 0 overlap of agx200 vs val_ood_149_clean, and 0 overlap of all 793 vs heldout47
    val_rows = pq.read_table(DS_606 / "val_ood_149_clean.parquet").to_pylist()
    val_tasks = {r["extra_info"]["episode"]["task"].strip().lower() for r in val_rows}
    assert not ({t.strip().lower() for t in agx200} & val_tasks)
    heldout_tasks = {
        r["extra_info"]["episode"]["task"].strip().lower()
        for r in pq.read_table(DS_606 / "heldout47_ruval31_dojo16_v12_5_clean.parquet").to_pylist()
    }
    assert not ({t.strip().lower() for t in clean793_catalog} & heldout_tasks)


def test_arm_classification_all_793_tasks(clean793_catalog: dict[str, dict]) -> None:
    counts = Counter()
    for tid, meta in clean793_catalog.items():
        arm = rss.classify_arm(tid, meta)
        assert arm in rss.ALL_ARMS
        assert arm == rss.classify_arm(tid)  # deterministic from task ID alone
        counts[arm] += 1

    assert counts[rss.ARM_SINGLE] == 337
    assert counts[rss.ARM_TWIN] == 456
    assert sum(counts.values()) == 793

    with pytest.raises(ValueError):
        rss.classify_arm("mystery_robot_unknown_task")


# --------------------------------------------------------------------------- #
# 2. Static Arm Weights, Cap, & Bucket Transitions
# --------------------------------------------------------------------------- #


def test_static_arm_weights_and_cap(
    clean793_catalog: dict[str, dict], clean793_config: rss.SimpleSamplerConfig
) -> None:
    eng = rss.SimpleSamplerEngine(clean793_catalog, config=clean793_config)
    ws = eng.arm_weights[rss.ARM_SINGLE]
    wt = eng.arm_weights[rss.ARM_TWIN]
    # Weighted average across all tasks equals 1.0 when uncapped
    mean_w = (337 * ws + 456 * wt) / 793.0
    assert abs(mean_w - 1.0) < 1e-9
    assert ws > wt  # smaller arm gets slight upweight
    assert ws <= clean793_config.arm_weight_cap
    assert wt <= clean793_config.arm_weight_cap

    # Expected initial arm mass share: single ~44.7%, twin ~55.3%
    s_share = (337 * ws) / (337 * ws + 456 * wt)
    assert 0.44 <= s_share <= 0.46

    # Extreme imbalance hits arm_weight_cap=2.5 strictly
    skewed = [f"libero_10/{i}" for i in range(10)] + [f"agx8000__ep_{i:04d}" for i in range(1000)]
    eng_skew = rss.SimpleSamplerEngine(skewed, config=clean793_config)
    assert eng_skew.arm_weights[rss.ARM_SINGLE] == pytest.approx(2.5)
    assert eng_skew.arm_weights[rss.ARM_TWIN] <= 2.5


def test_bucket_transitions_default_and_hysteresis() -> None:
    tasks = ["libero_10/0", "agx8000__ep_0001"]
    eng = rss.SimpleSamplerEngine(tasks, config={"easy_enter_hits": 1, "hard_enter_hits": 1})
    assert eng.tasks["libero_10/0"].bucket == rss.BUCKET_MIXED

    # 0/8 -> hard (w=0.25)
    assert eng.observe_group("u1", "libero_10/0", [0.0] * 8, global_step=1) == rss.BUCKET_HARD
    assert eng.bucket_weight(eng.tasks["libero_10/0"].bucket) == pytest.approx(0.25)

    # Duplicate UID is ignored (idempotent)
    assert eng.observe_group("u1", "libero_10/0", [1.0] * 8, global_step=1) is None
    assert eng.tasks["libero_10/0"].bucket == rss.BUCKET_HARD
    assert eng.tasks["libero_10/0"].n_seen == 1

    # 8/8 -> easy (w=0.15)
    assert eng.observe_group("u2", "libero_10/0", [1.0] * 8, global_step=2) == rss.BUCKET_EASY
    assert eng.bucket_weight(eng.tasks["libero_10/0"].bucket) == pytest.approx(0.15)

    # 1/8..7/8 -> mixed (w=1.0)
    assert eng.observe_group("u3", "libero_10/0", [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], global_step=3) == rss.BUCKET_MIXED
    assert eng.bucket_weight(eng.tasks["libero_10/0"].bucket) == pytest.approx(1.0)

    # Hysteresis = 2
    eng2 = rss.SimpleSamplerEngine(tasks, config={"easy_enter_hits": 2, "hard_enter_hits": 2})
    assert eng2.observe_group("h1", "agx8000__ep_0001", [0.0] * 8) == rss.BUCKET_MIXED
    assert eng2.observe_group("h2", "agx8000__ep_0001", [0.0] * 8) == rss.BUCKET_HARD
    # Single 8/8 leaves hard -> mixed, second consecutive 8/8 -> easy
    assert eng2.observe_group("e1", "agx8000__ep_0001", [1.0] * 8) == rss.BUCKET_MIXED
    assert eng2.observe_group("e2", "agx8000__ep_0001", [1.0] * 8) == rss.BUCKET_EASY
    # Single 0/8 immediately leaves easy -> mixed
    assert eng2.observe_group("z1", "agx8000__ep_0001", [0.0] * 8) == rss.BUCKET_MIXED


# --------------------------------------------------------------------------- #
# 3. 50-Step Simulations: Arm Shares, Zero In-Flight Dupes, No Tiny-Pool Hammering
# --------------------------------------------------------------------------- #


def test_50_step_simulation_realized_shares_and_zero_inflight_dupes(
    clean793_catalog: dict[str, dict], clean793_config: rss.SimpleSamplerConfig
) -> None:
    eng = rss.SimpleSamplerEngine(clean793_catalog, config=clean793_config)
    arm_draws = Counter()
    seen_cursors: dict[str, list[int]] = defaultdict(list)
    active_uids: list[tuple[str, str]] = []
    uid_seq = 0

    for step in range(50):
        eng.set_step(step)
        # Keep ~24 groups in-flight from previous step while dispatching 32 new prompts (56 total)
        batch = eng.sample_tasks(32)
        assert len(batch) == 32
        batch_tids = [t for t, _ in batch]
        inflight_before = {t for _, t in active_uids}

        # Zero duplicates within batch AND zero overlap with currently in-flight tasks!
        assert len(set(batch_tids)) == 32
        assert not (set(batch_tids) & inflight_before)

        for tid, cursor in batch:
            arm_draws[eng.tasks[tid].arm] += 1
            seen_cursors[tid].append(cursor)
            uid_seq += 1
            uid = f"u_{uid_seq}"
            eng.register_inflight(uid, tid, dispatch_step=step)
            active_uids.append((uid, tid))

        # Retire oldest 32 groups (leave 24 in-flight once ramped up)
        if len(active_uids) > 24:
            done = active_uids[:-24]
            active_uids = active_uids[-24:]
            for uid, tid in done:
                eng.observe_group(uid, tid, [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], global_step=step)
            eng.release_inflight([uid for uid, _ in done])

    total = sum(arm_draws.values())
    assert total == 50 * 32
    single_share = arm_draws[rss.ARM_SINGLE] / total
    twin_share = arm_draws[rss.ARM_TWIN] / total
    # Expect ~44.7% single_arm / ~55.3% twin_arm
    assert 0.42 <= single_share <= 0.48, f"Unexpected single_arm share: {single_share:.4f}"
    assert 0.52 <= twin_share <= 0.58, f"Unexpected twin_arm share: {twin_share:.4f}"

    # Verify monotonic per-task seed cursors (0, 1, 2, ...)
    for tid, cursors in seen_cursors.items():
        assert cursors == list(range(len(cursors))), f"Non-monotonic cursors for {tid}: {cursors}"


def test_no_tiny_pool_hammering_when_80pct_single_arm_easy(
    clean793_catalog: dict[str, dict], clean793_config: rss.SimpleSamplerConfig
) -> None:
    eng = rss.SimpleSamplerEngine(clean793_catalog, config=clean793_config)
    single_tids = sorted(t for t, e in eng.tasks.items() if e.arm == rss.ARM_SINGLE)
    twin_tids = sorted(t for t, e in eng.tasks.items() if e.arm == rss.ARM_TWIN)
    easy_single = set(single_tids[: int(round(0.80 * len(single_tids)))])  # 270 / 337
    mixed_single = set(single_tids) - easy_single  # 67 / 337

    for i, tid in enumerate(sorted(easy_single)):
        eng.observe_group(f"init_easy_{i}", tid, [1.0] * 8, global_step=0)
        assert eng.tasks[tid].bucket == rss.BUCKET_EASY

    draws = Counter()
    for step in range(50):
        batch = eng.sample_tasks(32)
        draws.update(tid for tid, _ in batch)

    total = sum(draws.values())
    single_total = sum(draws[t] for t in single_tids)
    easy_total = sum(draws[t] for t in easy_single)
    single_mixed_avg = sum(draws[t] for t in mixed_single) / len(mixed_single)
    twin_mixed_avg = sum(draws[t] for t in twin_tids) / len(twin_tids)

    # Single-arm share naturally shrinks (~20.5% theoretical) instead of hammering the 67 mixed tasks
    assert 0.16 <= (single_total / total) <= 0.26, f"single_arm share={single_total/total:.3f}"
    # Easy tasks still get soft rehearsal (~7.7% theoretical), NEVER permanently retired
    assert 0.04 <= (easy_total / total) <= 0.12, f"easy share={easy_total/total:.3f}"
    # Per-task draw rate on the 67 single_arm mixed tasks stays right near twin_arm mixed tasks
    ratio = single_mixed_avg / twin_mixed_avg
    assert 0.90 <= ratio <= 1.30, (
        f"Tiny-pool hammering detected: single_mixed_avg={single_mixed_avg:.2f} vs twin_mixed_avg={twin_mixed_avg:.2f}"
    )
    assert max(draws[t] for t in mixed_single) <= 5


# --------------------------------------------------------------------------- #
# 4. Exact Serialization Roundtrip (`state_dict` / `load_state_dict` / `save_atomic`)
# --------------------------------------------------------------------------- #


def test_state_dict_roundtrip_bit_exact(
    tmp_path: Path, clean793_catalog: dict[str, dict], clean793_config: rss.SimpleSamplerConfig
) -> None:
    eng1 = rss.SimpleSamplerEngine(clean793_catalog, config=clean793_config)
    for step in range(15):
        eng1.set_step(step)
        picks = eng1.sample_tasks(32)
        for j, (tid, _) in enumerate(picks):
            uid = f"s{step}_p{j}"
            eng1.register_inflight(uid, tid, dispatch_step=step)
            if j % 3 == 0:
                eng1.observe_group(uid, tid, [0.0] * 8, global_step=step)
            elif j % 3 == 1:
                eng1.observe_group(uid, tid, [1.0] * 8, global_step=step)
            else:
                eng1.observe_group(uid, tid, [1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], global_step=step)
            if step < 14:
                eng1.release_inflight([uid])

    state_file = tmp_path / "simple_sampler_state.json"
    eng1.save_atomic(state_file, global_steps=15)

    eng2 = rss.SimpleSamplerEngine(clean793_catalog, config=clean793_config)
    eng2.load_state_dict(json.loads(state_file.read_text(encoding="utf-8")))

    assert eng2.state_dict() == eng1.state_dict(global_steps=15)
    for _ in range(20):
        assert eng2.sample_tasks(32) == eng1.sample_tasks(32)


# --------------------------------------------------------------------------- #
# 5. verl Compatibility: DAPO Pre-Eviction Hook, Seed Injection, Dataset & Signatures
# --------------------------------------------------------------------------- #


def test_verl_interface_dapo_observation_and_seed_injection() -> None:
    assert rss._HAS_VERL, "Expected verl_v12_muse to be importable in test environment"
    from verl.trainer.ppo.v1.streaming_dataloader import StreamingDataloaderAsync

    assert issubclass(rss.RStackSimpleSampler, StreamingDataloaderAsync)

    # Verify required verl & v12 compatibility methods and __init__ signature match exactly
    import rstack_curriculum_sampler_v12 as rcs12

    init_params = list(inspect.signature(rss.RStackSimpleSampler.__init__).parameters.keys())
    base_init_params = [
        p
        for p in inspect.signature(StreamingDataloaderAsync.__init__).parameters.keys()
        if p != "_ray_trace_ctx"
    ]
    v12_init_params = list(inspect.signature(rcs12.CurriculumStreamingDataloaderAsync.__init__).parameters.keys())
    assert init_params == base_init_params
    assert init_params == v12_init_params

    for method in (
        "_build_train_dataloader",
        "_build_rlhf_sample",
        "_next_train_batch",
        "_dapo_filtered_keys",
        "materialize_sampleable",
        "_materialize_batch",
        "_clear_groups",
        "save_checkpoint",
        "load_checkpoint",
        "get_metrics",
        "state_dict",
        "load_state_dict",
        "set_step",
    ):
        assert callable(getattr(rss.RStackSimpleSampler, method, None)), f"Missing method {method}"

    # Test HeterogeneousParquetRLHFDataset on clean793 train.parquet (max_samples=16)
    ds = rss.HeterogeneousParquetRLHFDataset(
        data_files=[str(DS_793 / "train.parquet")],
        tokenizer=None,
        config={"prompt_key": "prompt", "shuffle": False},
        max_samples=16,
    )
    assert len(ds) == 16
    sample0 = ds[0]
    for k in ("raw_prompt", "dummy_tensor", "extra_info", "index", "tools_kwargs", "interaction_kwargs"):
        assert k in sample0

    # Test RStackSimpleSampler._build_rlhf_sample seed injection (LIBERO vs non-LIBERO)
    dl = object.__new__(rss.RStackSimpleSampler)
    dl.config = SimpleNamespace(data={"prompt_key": "prompt"})
    dl._source_rows, dl._task_row_index, catalog = rss.load_heterogeneous_parquets([DS_793 / "train.parquet"])
    dl.engine = rss.SimpleSamplerEngine(catalog)

    agx_tid = next(t for t in catalog if t.startswith("agx8000__"))
    lib_tid = next(t for t in catalog if t.startswith("libero_"))
    lib_pool_seeds = {
        int(dl._source_rows[si][ri]["extra_info"]["episode"]["seed"]) for si, ri in dl._task_row_index[lib_tid]
    }

    agx_s99 = dl._build_rlhf_sample(agx_tid, seed_cursor=99)
    assert agx_s99["extra_info"]["episode"]["seed"] == 99
    assert agx_s99["extra_info"]["episode"]["options"]["rgbd_realism_seed"] == 99

    lib_s99 = dl._build_rlhf_sample(lib_tid, seed_cursor=99)
    assert lib_s99["extra_info"]["episode"]["seed"] in lib_pool_seeds
    assert lib_s99["extra_info"]["episode"]["options"]["rgbd_realism_seed"] == 99

    # Test _dapo_filtered_keys observes 0/8 and 8/8 BEFORE DAPO evicts them!
    from verl.trainer.ppo.v1 import tq_schema

    dl.global_steps = 7
    dl.filter_groups_metric = "raw_reward"
    dl.finished_keys = {"train": {"uid-zero", "uid-perf", "uid-mix"}}
    dl._dapo_classification_cache = {"train": {}}

    t_zero, t_perf, t_mix = agx_tid, lib_tid, next(t for t in catalog if t.startswith("robolab__"))
    dl.engine.register_inflight("uid-zero", t_zero, dispatch_step=6)
    dl.engine.register_inflight("uid-perf", t_perf, dispatch_step=6)
    dl.engine.register_inflight("uid-mix", t_mix, dispatch_step=6)

    # 8 trajectories per group using real tq_schema.trajectory_key format
    part = {}
    traj_rewards = {}
    for uid, rews in [
        ("uid-zero", [0.0] * 8),
        ("uid-perf", [1.0] * 8),
        ("uid-mix", [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ]:
        for s_idx, r in enumerate(rews):
            k = tq_schema.trajectory_key(uid, s_idx, 0)
            part[k] = {"uid": uid}
            traj_rewards[k] = r
    dl.partitions = {"train": part}

    def fake_kv_batch_get(keys, partition_id, select_fields):
        del partition_id, select_fields
        return {
            "rm_scores": [traj_rewards[k] for k in keys],
            "extra_fields": [{"reward_extra_info": {"raw_reward": traj_rewards[k]}} for k in keys],
        }

    with patch.object(rss.tq, "kv_batch_get", side_effect=fake_kv_batch_get):
        filtered_uids, filtered_counts = dl._dapo_filtered_keys("train")

    assert filtered_uids == {"uid-zero", "uid-perf"}
    assert filtered_counts == Counter({0.0: 1, 1.0: 1})
    assert dl.engine.tasks[t_zero].bucket == rss.BUCKET_HARD
    assert dl.engine.tasks[t_perf].bucket == rss.BUCKET_EASY
    assert dl.engine.tasks[t_mix].bucket == rss.BUCKET_MIXED

    # Test real _next_train_batch producing a collated verl TensorDict across heterogeneous rows
    dl.gen_batch_size = 1
    batch = dl._next_train_batch(num_prompts=8)
    assert len(batch) == 8
    assert "uid" in batch and "raw_prompt" in batch and "extra_info" in batch
    metrics = dl.get_metrics()
    assert metrics["simple_sampler/total_dispatched"] == 8.0
    assert metrics["simple_sampler/n_hard"] == 1.0
    assert metrics["simple_sampler/n_easy"] == 1.0
    assert metrics["simple_sampler/n_mixed"] == 791.0


# --------------------------------------------------------------------------- #
# 6. clean790 + robot3 Mode + Anti-Hammering + verl load_extern_type
# --------------------------------------------------------------------------- #


def test_clean790_robot3_integrity_and_weights(
    clean790_catalog: dict[str, dict], clean790_config: rss.SimpleSamplerConfig
) -> None:
    assert len(clean790_catalog) == 790
    assert clean790_config.group_mode == rss.GROUP_MODE_ROBOT3
    assert clean790_config.arm_weight_cap == pytest.approx(2.0)

    # All 3 Tier-2 subprocess.Popen/_QueueConn reset crashers are quarantined
    for crasher in (
        "agx8000__ep_2c66b75895bf97752f8b",
        "agx8000__ep_61a7ba9673adef9ac26b",
        "agx8000__ep_4a6e34990619eca57102",
    ):
        assert crasher not in clean790_catalog

    eng = rss.SimpleSamplerEngine(clean790_catalog, config=clean790_config)
    assert eng.arm_counts == {
        rss.ROBOT_FRANKA: 337,
        rss.ROBOT_AGILEX: 410,
        rss.ROBOT_ARX5: 43,
    }
    for grp, w in eng.arm_weights.items():
        assert 0.0 < w <= 2.0, f"Weight out of cap for {grp}: {w}"
    assert eng.arm_weights[rss.ROBOT_ARX5] == pytest.approx(1.823827, abs=1e-4)
    assert eng.arm_weights[rss.ROBOT_FRANKA] == pytest.approx(0.983412, abs=1e-4)
    assert eng.arm_weights[rss.ROBOT_AGILEX] == pytest.approx(0.927233, abs=1e-4)

    metrics = eng.get_metrics()
    assert 0.41 <= metrics["simple_sampler/weight_share_franka_single"] <= 0.43
    assert 0.47 <= metrics["simple_sampler/weight_share_agilex_bimanual"] <= 0.49
    assert 0.09 <= metrics["simple_sampler/weight_share_arx5_bimanual"] <= 0.11

    # Verify cap=2.0 strictly binds under extreme tiny-group imbalance
    skewed = [f"robotwin__t{i}" for i in range(5)] + [f"agx8000__ep_{i:04d}" for i in range(500)]
    eng_skew = rss.SimpleSamplerEngine(skewed, config=clean790_config)
    assert eng_skew.arm_weights[rss.ROBOT_ARX5] == pytest.approx(2.0)


def test_robot3_no_arx5_hammering_when_80pct_arx5_easy(
    clean790_catalog: dict[str, dict], clean790_config: rss.SimpleSamplerConfig
) -> None:
    """Prove soft weights NEVER hammer remaining arx5 mixed tasks even if 80% (34/43) hit easy."""
    eng = rss.SimpleSamplerEngine(clean790_catalog, config=clean790_config)
    arx5_tids = sorted(t for t, e in eng.tasks.items() if e.arm == rss.ROBOT_ARX5)
    assert len(arx5_tids) == 43
    easy_arx5 = set(arx5_tids[:34])  # 79.1% easy
    mixed_arx5 = set(arx5_tids) - easy_arx5  # 9 mixed tasks left

    for i, tid in enumerate(sorted(easy_arx5)):
        eng.observe_group(f"arx_easy_{i}", tid, [1.0] * 8, global_step=0)
        assert eng.tasks[tid].bucket == rss.BUCKET_EASY

    draws = Counter()
    last_step: dict[str, int] = {}
    gaps: list[int] = []
    for step in range(50):
        batch = eng.sample_tasks(32)
        for tid, _ in batch:
            draws[tid] += 1
            if tid in mixed_arx5:
                if tid in last_step:
                    gaps.append(step - last_step[tid])
                last_step[tid] = step

    total = sum(draws.values())
    arx5_share = sum(draws[t] for t in arx5_tids) / total
    mixed_arx5_per_step = sum(draws[t] for t in mixed_arx5) / 50.0
    avg_gap = sum(gaps) / max(1, len(gaps))

    # Share shrinks naturally from ~9.9% down to ~3.2% instead of rigid quota hammering!
    assert 0.015 <= arx5_share <= 0.060, f"Unexpected arx5 share when 80% easy: {arx5_share:.4f}"
    # Only ~1.0 mixed arx5 task per step (out of 32), average repeat gap >= 7 steps!
    assert mixed_arx5_per_step <= 2.0, f"Too many mixed arx5 draws/step: {mixed_arx5_per_step:.2f}"
    assert avg_gap >= 7.0, f"Repeat gap too small (hammering): avg_gap={avg_gap:.2f}"


def test_verl_load_extern_type_imports_cleanly() -> None:
    """Guard against Python 3.12 `from __future__ import annotations` + `@dataclass` crash."""
    from verl.utils.misc.import_utils import load_extern_type

    cls = load_extern_type(str(SCRIPTS_DIR / "rstack_simple_sampler.py"), "RStackSimpleSampler")
    assert cls.__name__ == "RStackSimpleSampler"
    ds_cls = load_extern_type(str(SCRIPTS_DIR / "rstack_simple_sampler.py"), "HeterogeneousParquetRLHFDataset")
    assert ds_cls.__name__ == "HeterogeneousParquetRLHFDataset"


def test_clean790_family5_rebalanced_and_anti_hammering(clean790_catalog: dict[str, dict]) -> None:
    cfg = rss.SimpleSamplerConfig.from_dict(
        json.loads((DS_790 / "simple_sampler_config.v12_8_family5.json").read_text(encoding="utf-8"))
    )
    assert cfg.group_mode == rss.GROUP_MODE_FAMILY5
    assert cfg.arm_alpha == pytest.approx(0.5)
    assert cfg.arm_weight_cap == pytest.approx(2.0)

    eng = rss.SimpleSamplerEngine(clean790_catalog, config=cfg)
    assert eng.arm_counts == {
        rss.FAM_LIBERO: 75,
        rss.FAM_ROBOLAB: 73,
        rss.FAM_RU_FRANKA: 189,
        rss.FAM_RU_AGILEX: 410,
        rss.FAM_ROBOTWIN: 43,
    }
    for grp, w in eng.arm_weights.items():
        assert 0.0 < w <= 2.0, f"Weight out of cap for {grp}: {w}"
    m = eng.get_metrics()
    assert 0.34 <= m["simple_sampler/weight_share_robouniverse_agilex"] <= 0.365
    assert 0.23 <= m["simple_sampler/weight_share_robouniverse_franka"] <= 0.25
    assert 0.14 <= m["simple_sampler/weight_share_libero_franka"] <= 0.16
    assert 0.14 <= m["simple_sampler/weight_share_robolab_franka"] <= 0.16
    assert 0.10 <= m["simple_sampler/weight_share_robotwin_arx5"] <= 0.12

    # 80% of robotwin_arx5 hits easy -> share shrinks smoothly with ZERO hammering
    arx5 = sorted(t for t, e in eng.tasks.items() if e.arm == rss.FAM_ROBOTWIN)
    for i, tid in enumerate(arx5[:34]):
        eng.observe_group(f"f5_easy_{i}", tid, [1.0] * 8, global_step=0)
    mixed_arx5 = set(arx5[34:])
    draws = Counter()
    last_step: dict[str, int] = {}
    gaps: list[int] = []
    for step in range(50):
        for tid, _ in eng.sample_tasks(32):
            draws[tid] += 1
            if tid in mixed_arx5:
                if tid in last_step:
                    gaps.append(step - last_step[tid])
                last_step[tid] = step
    assert (sum(draws[t] for t in mixed_arx5) / 50.0) <= 2.0
    assert (sum(gaps) / max(1, len(gaps))) >= 6.5
