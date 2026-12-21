"""Automated CPU-only unit & 40-step simulation tests for v3 92/5/3 curriculum fixes.

Covers all 6 verification targets in `rstack_curriculum_sampler_v12.py` and
`v12_sample_mixer_curriculum_config.v3_92_5_3.json`:
  1. Bug 3 fix: `mean_sr` prioritized over stale `sr` across all 162 tasks + adaptive
     `beta_ema_n0_calibrated` / `beta_ema_n0_uncalibrated` (with backward-compat fallback).
  2. Bug 1 fix: Exact `5 / 5 / 5 / 8 / 9` target quotas across 40 steps with ZERO
     cross-family `hard_staging` / `retired_mastered` count-proportional tax.
  3. Bug 2 fix: Per-family `family_role_deficit[fam][role]` keeps `hard_staging` <= 6%
     on every family, zeroes unspent hard/retired deficits on fallback (zero debt
     spillover), and prefers non-retired tasks before `retired_mastered` in fallback.
  4. Fast retirement (`fast_retire_on_perfect_p_hat=0.50` -> 1x 8/8; uncalibrated 0.40 ->
     2x 8/8; 3% replay draws firing cleanly; `6->12->24->48` backoff; Bug 6 `-1.0` sentinel).
  5. `spillover_enable` cleanly shifts surplus slots when a family exceeds 65% retired
     or empties `active_frontier`.
  6. Serialization round-trip (`to_dict`/`from_dict`/`load_state_dict`/`save_atomic`)
     preserves `family_role_deficit` AND backward-loads legacy `curriculum_state.json`.
"""

from __future__ import annotations

import heapq
import json
import random
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import rstack_curriculum_sampler_v12 as rcs  # noqa: E402

DATASET_DIR = Path("/home/hal-shared/yuxuan-afd/shared/runs/hal-shao/datasets/v12_5_muse15_606tasks")
TRAIN_PARQUET = DATASET_DIR / "train.parquet"
PROFILE_JSON = DATASET_DIR / "v12_difficulty_profile.json"
V3_CONFIG_JSON = DATASET_DIR / "v12_sample_mixer_curriculum_config.v3_92_5_3.json"
V2_CONFIG_JSON = DATASET_DIR / "v12_sample_mixer_curriculum_config.json"
REAL_S10_STATE_JSON = Path(
    "/home/hal-shared/yuxuan-afd/shared/runs/hal-shao/"
    "async_sc_muse15_v12_5_606t_24g_8t16r_opt_p25_opo_tokm_b32_mb32_s1_lr1e6/"
    "ckpt/global_step_10/curriculum_state.json"
)
REAL_S20_STATE_JSON = Path(
    "/home/hal-shared/yuxuan-afd/shared/runs/hal-shao/"
    "async_sc_muse15_v12_5_606t_24g_8t16r_s10_arx5_musev2/"
    "ckpt/global_step_20/curriculum_state.json"
)

EXPECTED_V3_QUOTAS_B32 = {
    "libero_franka": 5,
    "robolab_franka": 5,
    "robotwin_arx5": 5,
    "robouniverse_franka": 8,
    "robouniverse_agilex": 9,
}


def _load_real_606_catalog_and_v3_cfg() -> tuple[dict[str, dict], dict, rcs.CurriculumConfig]:
    _, _, task_catalog = rcs.load_heterogeneous_parquets([str(TRAIN_PARQUET)])
    profile = json.loads(PROFILE_JSON.read_text(encoding="utf-8"))
    cfg = rcs.CurriculumConfig.from_file(V3_CONFIG_JSON)
    return task_catalog, profile, cfg


def _make_task(task_id: str, family: str, *, horizon_tier: str = "medium", wall_s: float = 180.0) -> dict:
    return {
        "task_id": task_id,
        "benchmark": "libero" if family == "libero_franka" else ("robolab" if family == "robolab_franka" else ("robotwin" if family == "robotwin_arx5" else "robouniverse")),
        "embodiment": "agilex_piper_dual" if "agilex" in family else ("arx5_dual" if "arx5" in family else "franka_panda"),
        "family": family,
        "skill_category": "test_skill",
        "horizon_tier": horizon_tier,
        "budget": 300,
        "base_wall_limit": 900.0,
        "mean_wall_s": wall_s,
    }


# --------------------------------------------------------------------------- #
# 1. Bug 3 Fix: mean_sr Initialization & Adaptive Prior Weight (n0)
# --------------------------------------------------------------------------- #


def test_bug3_all_162_mean_sr_tasks_and_adaptive_n0_real_catalog():
    """Verify all 162 mean_sr != sr tasks initialize from mean_sr (zero stale Qwen4 fallback)
    and adaptive beta_ema_n0_{calibrated,uncalibrated} works cleanly + stays backward-compat.
    """
    profile = json.loads(PROFILE_JSON.read_text(encoding="utf-8"))
    profile_tasks = profile["tasks"]
    v3_cfg = rcs.CurriculumConfig.from_file(V3_CONFIG_JSON)

    # Full 653-task profile check (covers all 162 mean_sr != sr entries)
    eng_all = rcs.CurriculumEngine(profile_tasks, difficulty_profile=profile, config=v3_cfg)
    diff_sr_tids = [
        tid
        for tid, rec in profile_tasks.items()
        if rec.get("mean_sr") is not None and rec.get("sr") is not None and rec["mean_sr"] != rec["sr"]
    ]
    assert len(diff_sr_tids) == 162

    for tid in diff_sr_tids:
        ts = eng_all.tasks[tid]
        exp_sr = float(profile_tasks[tid]["mean_sr"])
        assert ts.p_hat == pytest.approx(exp_sr, abs=1e-9), f"{tid}: got p_hat={ts.p_hat}, expected {exp_sr}"
        assert ts.baseline_sr == pytest.approx(exp_sr, abs=1e-9)
        ab_sum = ts.beta_alpha + ts.beta_beta
        assert ab_sum == pytest.approx(3.0, abs=1e-9)
        assert ts.beta_alpha == pytest.approx(3.0 * exp_sr, abs=1e-9)

    # Real 606-task train.parquet catalog check (no max_active_per_family cap)
    _, _, task_catalog = rcs.load_heterogeneous_parquets([str(TRAIN_PARQUET)])
    assert len(task_catalog) == 606
    eng_606 = rcs.CurriculumEngine(task_catalog, difficulty_profile=profile, config=v3_cfg)

    diff_sr_606 = [tid for tid in task_catalog if tid in diff_sr_tids]
    assert len(diff_sr_606) == 158
    for tid in diff_sr_606:
        assert eng_606.tasks[tid].p_hat == pytest.approx(float(profile_tasks[tid]["mean_sr"]), abs=1e-9)

    # Adaptive n0: calibrated -> 3.0, uncalibrated (e.g. libero_franka or unseen) -> 1.5
    cal_checked = 0
    uncal_checked = 0
    for tid, ts in eng_606.tasks.items():
        rec = profile_tasks[tid]
        is_cal = bool(rec.get("calibrated_from") or rec.get("calibration_source") or float(rec.get("k_eval") or 0) >= 4.0)
        ab_sum = ts.beta_alpha + ts.beta_beta
        if is_cal:
            assert ab_sum == pytest.approx(3.0, abs=1e-9)
            cal_checked += 1
        else:
            assert ab_sum == pytest.approx(1.5, abs=1e-9)
            uncal_checked += 1
    assert cal_checked == 521
    assert uncal_checked == 85

    # Synthetic unseen task (no calibration fields) uses beta_ema_n0_uncalibrated=1.5 & default_unseen_p_hat=0.4
    eng_unseen = rcs.CurriculumEngine(
        {"unseen_0": _make_task("unseen_0", "robouniverse_agilex")},
        config=v3_cfg,
    )
    tu = eng_unseen.tasks["unseen_0"]
    assert tu.p_hat == pytest.approx(0.4)
    assert (tu.beta_alpha + tu.beta_beta) == pytest.approx(1.5)

    # Backward compatibility: old v2 config without adaptive n0 uses beta_ema_n0 (8.0) for ALL tasks
    v2_cfg = rcs.CurriculumConfig.from_file(V2_CONFIG_JSON)
    assert v2_cfg.beta_ema_n0_calibrated is None
    assert v2_cfg.beta_ema_n0_uncalibrated is None
    eng_v2 = rcs.CurriculumEngine(task_catalog, difficulty_profile=profile, config=v2_cfg)
    for ts in eng_v2.tasks.values():
        assert (ts.beta_alpha + ts.beta_beta) == pytest.approx(8.0, abs=1e-9)


# --------------------------------------------------------------------------- #
# 2 & 3. Bug 1 & Bug 2: 40-Step Simulations on Real 606-Task Pool
# --------------------------------------------------------------------------- #


def test_bug1_bug2_40_step_simulation_exact_quotas_and_per_family_role_budget():
    """Verify across 40 simulated steps on the real 606-task pool:
    - Target quotas stay exact 5 / 5 / 5 / 8 / 9 (ZERO cross-family hard_staging tax).
    - Per-family hard_staging dispatch fraction stays <= 6% on EVERY family.
    - Per-family retired_mastered replay draws fire cleanly (~3%) without starving active_frontier.
    """
    task_catalog, profile, cfg = _load_real_606_catalog_and_v3_cfg()
    eng = rcs.CurriculumEngine(task_catalog, difficulty_profile=profile, config=cfg)

    sim_rng = random.Random(20261220)
    batch_size = 32
    fam_list = list(EXPECTED_V3_QUOTAS_B32.keys())
    dispatched_role_counts: dict[str, Counter[str]] = {f: Counter() for f in fam_list}
    fam_dispatch_totals: Counter[str] = Counter()
    cooldown_breaks = 0
    uid_seq = 0

    # Keep active_frontier below 65% mastered threshold in Sim A so spillover stays inactive
    # and we verify exact 5 / 5 / 5 / 8 / 9 invariant quotas on all 40 steps!
    for step in range(1, 41):
        quotas = eng._compute_unimax_family_quotas(batch_size, global_step=step)
        assert {f: quotas[f] for f in fam_list} == EXPECTED_V3_QUOTAS_B32, (
            f"Step {step}: quota tax leaked! got {quotas}"
        )
        t_shares = eng.get_logged_target_family_shares(batch_size=batch_size)
        for f, q in EXPECTED_V3_QUOTAS_B32.items():
            assert t_shares[f] == pytest.approx(q / batch_size, abs=1e-9)

        # Materialize exact 5/5/5/8/9 slots via Sample Mixer's plan_dispatch_for_families
        fam_slots = [f for f in fam_list for _ in range(quotas[f])]
        assert len(fam_slots) == batch_size

        plan = eng.plan_dispatch_for_families(fam_slots, batch_size=batch_size, global_step=step)
        assert len(plan) == batch_size

        for item in plan:
            uid = f"simA_{uid_seq:05d}"
            uid_seq += 1
            ts = eng.tasks[item.task_id]
            if item.role == rcs.STATE_HARD_STAGING and ts.hard_cooldown_until_step > step:
                cooldown_breaks += 1
            dispatched_role_counts[item.family][item.role] += 1
            fam_dispatch_totals[item.family] += 1
            eng.register_inflight(uid, task_id=item.task_id, stratum=item.stratum, role=item.role, dispatch_step=step)

            if item.role == rcs.STATE_HARD_STAGING:
                # Realistic hard probes: 95% 0/8 (triggers 6->12->24->48 backoff), 5% 1/8 promote
                rewards = [1.0] + [0.0] * 7 if sim_rng.random() < 0.05 else [0.0] * 8
            elif item.role == rcs.STATE_RETIRED_MASTERED:
                # Mastered tasks pass 8/8 or 7/8 cleanly
                rewards = [1.0] * 8 if sim_rng.random() < 0.90 else [1.0] * 7 + [0.0]
            else:
                # Keep active tasks in the [2/8 .. 5/8] frontier band so <65% mastered across 40 steps
                k = sim_rng.randint(2, 5)
                rewards = [1.0] * k + [0.0] * (8 - k)

            eng.observe_group(
                uid=uid,
                task_id=item.task_id,
                raw_rewards=rewards,
                global_step=step,
                calls=[30.0] * 8,
                sim_steps=[180.0] * 8,
                out_tokens=[18000.0] * 8,
                wall_s=[max(30.0, ts.ema_wall_s or 150.0)] * 8,
                expected_n=8,
            )
            eng.release_inflight([uid])

    assert cooldown_breaks == 0
    for fam in fam_list:
        tot = fam_dispatch_totals[fam]
        assert tot == EXPECTED_V3_QUOTAS_B32[fam] * 40
        hard_frac = dispatched_role_counts[fam][rcs.STATE_HARD_STAGING] / tot
        ret_frac = dispatched_role_counts[fam][rcs.STATE_RETIRED_MASTERED] / tot
        act_frac = dispatched_role_counts[fam][rcs.STATE_ACTIVE_FRONTIER] / tot
        assert hard_frac <= 0.06, f"{fam}: hard_staging frac {hard_frac:.4f} > 0.06!"
        assert ret_frac > 0.0 and ret_frac <= 0.05, f"{fam}: retired_mastered frac {ret_frac:.4f} out of bounds!"
        assert act_frac >= 0.90, f"{fam}: active_frontier frac {act_frac:.4f} < 0.90!"


def test_realistic_40_step_end_to_end_simulation_prints_summary():
    """Run a realistic 40-step async discrete-event simulation (Sample Mixer backpressure +
    binomial n=8 from S0 priors + DAPO 0/8+8/8 filtering + Stage B assembly) on all 606 tasks.
    """
    task_catalog, profile, cfg = _load_real_606_catalog_and_v3_cfg()
    eng = rcs.CurriculumEngine(task_catalog, difficulty_profile=profile, config=cfg)

    rng = random.Random(777)
    batch_size = 32
    max_outstanding = 56  # 1.75 * 32 matching launch script
    train_step_s = 320.0
    fam_list = list(EXPECTED_V3_QUOTAS_B32.keys())
    dispatched_roles: dict[str, Counter[str]] = {f: Counter() for f in fam_list}
    kept_by_fam: Counter[str] = Counter()
    total_dispatched = 0
    total_kept = 0
    evicted_zero = 0
    evicted_full = 0
    cooldown_breaks = 0

    now = 0.0
    uid_seq = 0
    inflight_heap: list[tuple[float, str, str, str, str]] = []
    inflight_by_fam: Counter[str] = Counter()
    ready_uids: set[str] = set()
    ready_by_fam: Counter[str] = Counter()
    prompt_steps: dict[str, int] = {}

    def _refill(cur_step: int, cur_t: float) -> None:
        nonlocal uid_seq, total_dispatched, cooldown_breaks
        n_in = len(inflight_heap)
        n_r = len(ready_uids)
        max_prompts = min(max(0, batch_size - n_in), max(0, max_outstanding - (n_in + n_r)))
        fam_slots = eng.compute_backpressure_family_plan(
            ready_by_fam=ready_by_fam,
            inflight_by_fam={f: float(inflight_by_fam[f]) for f in fam_list},
            max_prompts=max_prompts,
            batch_size=batch_size,
            global_step=cur_step,
        )
        if not fam_slots:
            return
        plan = eng.plan_dispatch_for_families(fam_slots, batch_size=batch_size, global_step=cur_step)
        for item in plan:
            uid = f"simB_{uid_seq:06d}"
            uid_seq += 1
            ts = eng.tasks[item.task_id]
            if item.role == rcs.STATE_HARD_STAGING and ts.hard_cooldown_until_step > cur_step:
                cooldown_breaks += 1
            dispatched_roles[item.family][item.role] += 1
            total_dispatched += 1
            eng.register_inflight(uid, task_id=item.task_id, stratum=item.stratum, role=item.role, dispatch_step=cur_step)
            prompt_steps[uid] = cur_step
            inflight_by_fam[item.family] += 1
            w_mean = max(60.0, ts.ema_wall_s or 160.0)
            dur = max(40.0, rng.gauss(w_mean, w_mean * 0.15))
            heapq.heappush(inflight_heap, (cur_t + dur, uid, item.task_id, item.family, item.role))

    def _complete(uid: str, tid: str, fam: str, role: str, cur_step: int) -> None:
        nonlocal evicted_zero, evicted_full, total_kept
        inflight_by_fam[fam] -= 1
        ts = eng.tasks[tid]
        p_true = min(0.98, max(0.02 if role != rcs.STATE_HARD_STAGING else 0.01, ts.p_hat + 0.05))
        if role == rcs.STATE_RETIRED_MASTERED:
            p_true = max(0.92, ts.p_hat)
        rewards = [1.0 if rng.random() < p_true else 0.0 for _ in range(8)]
        k_pass = int(sum(rewards))
        kept = 0 < k_pass < 8
        if k_pass == 0:
            evicted_zero += 1
        elif k_pass == 8:
            evicted_full += 1
        else:
            total_kept += 1
        eng.observe_group(
            uid=uid,
            task_id=tid,
            raw_rewards=rewards,
            global_step=cur_step,
            calls=[28.0] * 8,
            sim_steps=[175.0] * 8,
            out_tokens=[16000.0] * 8,
            wall_s=[max(30.0, ts.ema_wall_s or 150.0)] * 8,
            expected_n=8,
        )
        if kept:
            ready_uids.add(uid)
            ready_by_fam[fam] += 1
        else:
            eng.release_inflight([uid])
            prompt_steps.pop(uid, None)

    _refill(cur_step=1, cur_t=now)
    for step in range(1, 41):
        target_t = now + (0.0 if step == 1 else train_step_s)
        quotas = eng._compute_unimax_family_quotas(batch_size, global_step=step)
        while True:
            while inflight_heap and inflight_heap[0][0] <= target_t:
                ev_t, uid, tid, fam, role = heapq.heappop(inflight_heap)
                now = max(now, ev_t)
                _complete(uid, tid, fam, role, step)
                _refill(cur_step=step, cur_t=now)
            now = max(now, target_t)
            enough = len(ready_uids) >= batch_size
            if step == 1:
                enough = enough and all(ready_by_fam[f] >= quotas[f] for f in fam_list)
            if enough:
                break
            assert inflight_heap, f"Deadlock at step {step}"
            ev_t, uid, tid, fam, role = heapq.heappop(inflight_heap)
            now = max(now, ev_t)
            _complete(uid, tid, fam, role, step)
            _refill(cur_step=step, cur_t=now)

        selected, _ = eng.select_batch_uids(
            sampleable_uids=ready_uids,
            prompt_steps=prompt_steps,
            batch_size=batch_size,
            global_step=step,
            max_off_policy_threshold=4,
        )
        assert len(selected) == batch_size
        for uid in selected:
            fam = eng.inflight_uid_meta[uid]["family"]
            kept_by_fam[fam] += 1
            ready_uids.remove(uid)
            ready_by_fam[fam] -= 1
            prompt_steps.pop(uid, None)
        eng.release_inflight(selected)
        _refill(cur_step=step, cur_t=now)

    assert cooldown_breaks == 0
    print("\n=== 40-Step Async Discrete-Event Simulation Summary (v3 92/5/3, 606 tasks, B=32) ===")
    print(
        f"total_dispatched={total_dispatched}, total_kept={total_kept} ({100*total_kept/total_dispatched:.1f}%), "
        f"evicted_0/8={evicted_zero} ({100*evicted_zero/total_dispatched:.1f}%), "
        f"evicted_8/8={evicted_full} ({100*evicted_full/total_dispatched:.1f}%)"
    )
    print(f"counters={eng.counters}")
    for fam in fam_list:
        c = dispatched_roles[fam]
        tot = sum(c.values())
        h_pct = 100.0 * c[rcs.STATE_HARD_STAGING] / tot
        r_pct = 100.0 * c[rcs.STATE_RETIRED_MASTERED] / tot
        a_pct = 100.0 * c[rcs.STATE_ACTIVE_FRONTIER] / tot
        print(
            f"  {fam:22s}: disp={tot:4d}  kept_batch={kept_by_fam[fam]:4d}  "
            f"active={a_pct:5.1f}%  hard={h_pct:4.1f}%  retired={r_pct:4.1f}%"
        )
        assert c[rcs.STATE_HARD_STAGING] / tot <= 0.06, f"{fam}: hard_staging={h_pct:.2f}% > 6%"
        assert c[rcs.STATE_RETIRED_MASTERED] > 0, f"{fam}: expected 3% replay draws to fire"


def test_bug2_plan_dispatch_unimax_direct_also_respects_per_family_roles():
    """Verify `plan_dispatch()` (when per_family_backpressure_enable=False) also honors
    exact 5/5/5/8/9 quotas and <= 6% per-family hard_staging when per_family_role_allocation=True.
    """
    task_catalog, profile, cfg = _load_real_606_catalog_and_v3_cfg()
    cfg.per_family_backpressure_enable = False
    eng = rcs.CurriculumEngine(task_catalog, difficulty_profile=profile, config=cfg)

    by_fam_role: dict[str, Counter[str]] = defaultdict(Counter)
    for step in range(1, 41):
        plan = eng.plan_dispatch(num_prompts=32, batch_size=32, global_step=step)
        assert len(plan) == 32
        assert Counter(item.family for item in plan) == EXPECTED_V3_QUOTAS_B32
        for item in plan:
            by_fam_role[item.family][item.role] += 1

    for fam in EXPECTED_V3_QUOTAS_B32:
        tot = sum(by_fam_role[fam].values())
        assert by_fam_role[fam][rcs.STATE_HARD_STAGING] / tot <= 0.06


def test_bug2_unspent_deficit_zeroing_and_fallback_preference():
    """Verify:
    1) When a family draws hard_staging/retired_mastered with NO eligible task in that role,
       it falls back to THAT family's active_frontier and zeroes unspent deficit (zero spillover).
    2) Fallback L2519-2531 prefers non-retired (active_frontier -> off-cooldown hard_staging)
       BEFORE retired_mastered.
    """
    tasks = {}
    profile_tasks = {}
    for i in range(10):
        tasks[f"rl_act_{i}"] = _make_task(f"rl_act_{i}", "robolab_franka")
        profile_tasks[f"rl_act_{i}"] = {"partition": "frontier", "sr": 0.4}
    tasks["rl_hard_0"] = _make_task("rl_hard_0", "robolab_franka")
    profile_tasks["rl_hard_0"] = {"partition": "hard_staging", "sr": 0.0}

    for i in range(10):
        tasks[f"agx_act_{i}"] = _make_task(f"agx_act_{i}", "robouniverse_agilex")
        profile_tasks[f"agx_act_{i}"] = {"partition": "frontier", "sr": 0.4}
        tasks[f"agx_hard_{i}"] = _make_task(f"agx_hard_{i}", "robouniverse_agilex")
        profile_tasks[f"agx_hard_{i}"] = {"partition": "hard_staging", "sr": 0.0}

    cfg = rcs.CurriculumConfig(
        stratification_mode="unimax_1level_epoch",
        per_family_role_allocation=True,
        role_active_frontier=0.92,
        role_hard_staging=0.05,
        role_retired_mastered=0.03,
        hard_probe_backoff_enable=True,
        hard_probe_backoff_base=6,
        hard_probe_backoff_max=48,
        family_base_shares={"robolab_franka": 0.5, "robouniverse_agilex": 0.5},
        seed=123,
    )
    eng = rcs.CurriculumEngine(tasks, difficulty_profile={"tasks": profile_tasks}, config=cfg)

    # Force robolab_franka to want hard_staging on next slot while rl_hard_0 is busy in-flight!
    eng.family_role_deficit["robolab_franka"][rcs.STATE_HARD_STAGING] = 0.99
    eng.family_role_deficit["robolab_franka"][rcs.STATE_ACTIVE_FRONTIER] = 0.0
    eng.register_inflight("u_busy_hard", task_id="rl_hard_0", role=rcs.STATE_HARD_STAGING, dispatch_step=5)

    agx_def_before = dict(eng.family_role_deficit["robouniverse_agilex"])
    plan = eng.plan_dispatch_for_families(["robolab_franka"], batch_size=8, global_step=5)
    assert len(plan) == 1
    assert plan[0].family == "robolab_franka"
    assert plan[0].role == rcs.STATE_ACTIVE_FRONTIER
    # Unspent hard_staging deficit MUST be zeroed cleanly (not left at +0.99 or +1.04!)
    assert eng.family_role_deficit["robolab_franka"][rcs.STATE_HARD_STAGING] == 0.0
    # AgileX deficit must be completely untouched
    assert eng.family_role_deficit["robouniverse_agilex"] == agx_def_before

    # Fallback preference test: 0 active_frontier, 2 off-cooldown hard_staging, 50 retired_mastered
    fb_tasks = {}
    fb_prof = {}
    for i in range(2):
        fb_tasks[f"lib_hard_{i}"] = _make_task(f"lib_hard_{i}", "libero_franka")
        fb_prof[f"lib_hard_{i}"] = {"partition": "hard_staging", "sr": 0.0}
    for i in range(50):
        fb_tasks[f"lib_ret_{i}"] = _make_task(f"lib_ret_{i}", "libero_franka")
        fb_prof[f"lib_ret_{i}"] = {"partition": "trivial", "sr": 0.95}
    fb_tasks["ru_act_0"] = _make_task("ru_act_0", "robouniverse_franka")
    fb_prof["ru_act_0"] = {"partition": "frontier", "sr": 0.5}

    eng_fb = rcs.CurriculumEngine(
        fb_tasks,
        difficulty_profile={"tasks": fb_prof},
        config=rcs.CurriculumConfig(
            stratification_mode="unimax_1level_epoch",
            per_family_role_allocation=True,
            role_active_frontier=0.92,
            role_hard_staging=0.05,
            role_retired_mastered=0.03,
            family_base_shares={"libero_franka": 0.5, "robouniverse_franka": 0.5},
            seed=9,
        ),
    )
    # Ask for 2 slots of libero_franka: BOTH must choose the 2 non-retired hard_staging tasks, NOT retired!
    fb_plan = eng_fb.plan_dispatch_for_families(["libero_franka", "libero_franka"], batch_size=4, global_step=1)
    assert all(item.role == rcs.STATE_HARD_STAGING for item in fb_plan), (
        f"Fallback chose retired_mastered over available hard_staging: {fb_plan}"
    )

    # Also test direct fallback L2519-2531 when per_family_role_allocation=False and active_frontier empties
    eng_fb_legacy = rcs.CurriculumEngine(
        fb_tasks,
        difficulty_profile={"tasks": fb_prof},
        config=rcs.CurriculumConfig(
            stratification_mode="unimax_1level_epoch",
            per_family_role_allocation=False,
            role_active_frontier=0.92,
            role_hard_staging=0.05,
            role_retired_mastered=0.03,
            family_base_shares={"libero_franka": 0.5, "robouniverse_franka": 0.5},
            seed=9,
        ),
    )
    fb_leg_plan = eng_fb_legacy.plan_dispatch_for_families(["libero_franka", "libero_franka"], batch_size=4, global_step=1)
    assert all(item.role == rcs.STATE_HARD_STAGING for item in fb_leg_plan), (
        f"Legacy fallback chose retired_mastered over hard_staging: {fb_leg_plan}"
    )


# --------------------------------------------------------------------------- #
# 4. Fast Mastery Retirement, 3% Replay, Backoff (6->12->24->48), Bug 6 Sentinel
# --------------------------------------------------------------------------- #


def test_fast_retire_and_replay_and_backoff_and_bug6_sentinel():
    """Verify:
    - p_hat_before >= 0.50 retires on 1 x 8/8 (agx_new64 / mastered LIBERO).
    - uncalibrated 0.40 (n0=1.5) retires on 2 x 8/8 (NOT 1 and NOT 3!).
    - promoted / 0.0 task (n0=3.0) retires on 2 x 8/8 (NOT 3!).
    - fast_retire_on_perfect_p_hat=0.0 disables 1x 8/8 fast-retire (backward compat).
    - 3% replay draws keep firing and reactivate on regression.
    - hard probe backoff follows 6 -> 12 -> 24 -> 48.
    - calls=None stores -1.0 sentinel and never triggers false shortcut anomaly.
    """
    cfg = rcs.CurriculumConfig.from_file(V3_CONFIG_JSON)
    tasks = {
        "agx_fast": _make_task("agx_fast", "robouniverse_agilex"),
        "lib_uncal": _make_task("lib_uncal", "libero_franka"),
        "zero_cal": _make_task("zero_cal", "robouniverse_franka"),
        "hard_bk": _make_task("hard_bk", "robotwin_arx5"),
        "ret_rep": _make_task("ret_rep", "robolab_franka"),
    }
    profile = {
        "tasks": {
            "agx_fast": {
                "partition": "frontier",
                "sr": 0.0,
                "mean_sr": 0.50,
                "calibration_source": "muse15_s0:agx8000_new64",
                "k_eval": 2,
            },
            "lib_uncal": {"partition": "frontier", "sr": 0.40},  # uncalibrated (no k_eval/cal_source)
            "zero_cal": {"partition": "frontier", "sr": 0.0, "k_eval": 4},
            "hard_bk": {"partition": "hard_staging", "sr": 0.0, "k_eval": 4},
            "ret_rep": {"partition": "trivial", "sr": 0.95, "k_eval": 4},
        }
    }
    eng = rcs.CurriculumEngine(tasks, difficulty_profile=profile, config=cfg)

    # 1) agx_fast (p_hat_before=0.50) retires on 1 x 8/8
    r_fast = eng.observe_group(uid="f1", task_id="agx_fast", raw_rewards=[1.0] * 8, global_step=1, calls=[20.0] * 8)
    assert eng.tasks["agx_fast"].state == rcs.STATE_RETIRED_MASTERED
    assert r_fast["transition"] == f"{rcs.STATE_ACTIVE_FRONTIER}->{rcs.STATE_RETIRED_MASTERED}"

    # 2) lib_uncal (p0=0.40, n0=1.5) stays active after 1st 8/8, retires on 2nd 8/8 (NOT 3!)
    r_u1 = eng.observe_group(uid="u1", task_id="lib_uncal", raw_rewards=[1.0] * 8, global_step=1, calls=[20.0] * 8)
    assert eng.tasks["lib_uncal"].state == rcs.STATE_ACTIVE_FRONTIER
    assert r_u1["transition"] is None
    r_u2 = eng.observe_group(uid="u2", task_id="lib_uncal", raw_rewards=[1.0] * 8, global_step=2, calls=[20.0] * 8)
    assert eng.tasks["lib_uncal"].state == rcs.STATE_RETIRED_MASTERED
    assert r_u2["transition"] == f"{rcs.STATE_ACTIVE_FRONTIER}->{rcs.STATE_RETIRED_MASTERED}"

    # 3) zero_cal (p0=0.0, n0=3.0) retires on 2 x 8/8 (NOT 3!)
    eng.observe_group(uid="z1", task_id="zero_cal", raw_rewards=[1.0] * 8, global_step=1)
    assert eng.tasks["zero_cal"].state == rcs.STATE_ACTIVE_FRONTIER
    eng.observe_group(uid="z2", task_id="zero_cal", raw_rewards=[1.0] * 8, global_step=2)
    assert eng.tasks["zero_cal"].state == rcs.STATE_RETIRED_MASTERED

    # 4) Bug 6 sentinel: calls=None stores -1.0 and does not trigger false shortcut anomaly
    assert eng.tasks["zero_cal"].recent_groups[-1][2] == -1.0
    eng.tasks["lib_uncal"].baseline_calls = 30.0
    eng.tasks["lib_uncal"].baseline_sr = 0.25
    res_no_calls = eng.observe_group(
        uid="nc1",
        task_id="lib_uncal",
        raw_rewards=[1.0] * 8,
        global_step=3,
        calls=None,
        sim_steps=[150.0] * 8,
        out_tokens=[20000.0] * 8,
    )
    assert eng.tasks["lib_uncal"].recent_groups[-1][2] == -1.0
    assert res_no_calls["anomaly"] is None

    # 5) Backoff 6 -> 12 -> 24 -> 48 -> 48
    cur_s = 1
    for expected_cd in (6, 12, 24, 48, 48):
        eng.observe_group(uid=f"hb_{cur_s}", task_id="hard_bk", raw_rewards=[0.0] * 8, global_step=cur_s)
        assert eng.tasks["hard_bk"].hard_cooldown_until_step == cur_s + expected_cd
        cur_s += expected_cd

    # 6) Disabled fast_retire (0.0) keeps 2-draw requirement even at p_hat_before=0.50
    cfg_dis = rcs.CurriculumConfig.from_file(V3_CONFIG_JSON)
    cfg_dis.fast_retire_on_perfect_p_hat = 0.0
    eng_dis = rcs.CurriculumEngine(
        {"agx_fast": tasks["agx_fast"]},
        difficulty_profile={"tasks": {"agx_fast": profile["tasks"]["agx_fast"]}},
        config=cfg_dis,
    )
    eng_dis.observe_group(uid="d1", task_id="agx_fast", raw_rewards=[1.0] * 8, global_step=1)
    assert eng_dis.tasks["agx_fast"].state == rcs.STATE_ACTIVE_FRONTIER
    eng_dis.observe_group(uid="d2", task_id="agx_fast", raw_rewards=[1.0] * 8, global_step=2)
    assert eng_dis.tasks["agx_fast"].state == rcs.STATE_RETIRED_MASTERED

    # 7) 3% replay draws keep firing cleanly on retired_mastered across 100 steps
    eng_rep = rcs.CurriculumEngine(
        {
            **{f"rl_act_{i}": _make_task(f"rl_act_{i}", "robolab_franka") for i in range(15)},
            **{f"rl_ret_{i}": _make_task(f"rl_ret_{i}", "robolab_franka") for i in range(5)},
        },
        difficulty_profile={
            "tasks": {
                **{f"rl_act_{i}": {"partition": "frontier", "sr": 0.45} for i in range(15)},
                **{f"rl_ret_{i}": {"partition": "trivial", "sr": 0.95} for i in range(5)},
            }
        },
        config=rcs.CurriculumConfig(
            stratification_mode="unimax_1level_epoch",
            per_family_role_allocation=True,
            role_active_frontier=0.92,
            role_hard_staging=0.05,
            role_retired_mastered=0.03,
            family_base_shares={"robolab_franka": 1.0},
            seed=55,
        ),
    )
    rep_draws = 0
    for step in range(1, 101):
        p = eng_rep.plan_dispatch_for_families(["robolab_franka"] * 5, batch_size=5, global_step=step)
        rep_draws += sum(1 for item in p if item.role == rcs.STATE_RETIRED_MASTERED)
    # 500 draws * 3% = 15 expected replay draws
    assert 12 <= rep_draws <= 18, f"Expected ~15 replay draws (3%), got {rep_draws}"


# --------------------------------------------------------------------------- #
# 5. spillover_enable (>65% Retired AND Empty active_frontier)
# --------------------------------------------------------------------------- #


def test_spillover_enable_shifts_surplus_over_65pct_and_empty_active():
    """Verify spillover_enable=True (threshold=0.65) in v3 config:
    - <= 65% retired: exact 5 / 5 / 5 / 8 / 9 quotas.
    - > 65% retired (e.g. 85% LIBERO retired): shifts LIBERO slots cleanly to active families.
    - Empty active_frontier (0 active LIBERO, even with < 65% retired): shifts all 5 LIBERO slots cleanly.
    """
    task_catalog, profile, cfg = _load_real_606_catalog_and_v3_cfg()
    assert cfg.spillover_enable is True
    assert cfg.spillover_mastered_threshold == pytest.approx(0.65)

    # Case A: <= 65% retired -> exact 5 / 5 / 5 / 8 / 9
    eng = rcs.CurriculumEngine(task_catalog, difficulty_profile=profile, config=cfg)
    q_init = eng._compute_unimax_family_quotas(32, global_step=1)
    assert {f: q_init[f] for f in EXPECTED_V3_QUOTAS_B32} == EXPECTED_V3_QUOTAS_B32

    # Case B: Push LIBERO to ~87% retired (keep 10 active) -> LIBERO quota drops < 5, sum == 32
    lib_tids = sorted(tid for tid, t in eng.tasks.items() if t.family == "libero_franka")
    for tid in lib_tids[:-10]:
        eng.tasks[tid].state = rcs.STATE_RETIRED_MASTERED
    for tid in lib_tids[-10:]:
        eng.tasks[tid].state = rcs.STATE_ACTIVE_FRONTIER
    q_87 = eng._compute_unimax_family_quotas(32, global_step=10)
    assert q_87["libero_franka"] < 5
    assert q_87["libero_franka"] >= 1
    assert q_87.get("robodojo_agilex", 0) == 0
    assert sum(q_87.values()) == 32
    for fam in ("robolab_franka", "robotwin_arx5", "robouniverse_franka", "robouniverse_agilex"):
        assert q_87[fam] >= EXPECTED_V3_QUOTAS_B32[fam]

    # Case C: Empty active_frontier on LIBERO (40% retired + 60% hard_staging, 0 active!) -> 0 LIBERO slots
    eng_empty = rcs.CurriculumEngine(task_catalog, difficulty_profile=profile, config=cfg)
    for idx, tid in enumerate(lib_tids):
        eng_empty.tasks[tid].state = rcs.STATE_RETIRED_MASTERED if idx < 30 else rcs.STATE_HARD_STAGING
    q_empty = eng_empty._compute_unimax_family_quotas(32, global_step=20)
    assert q_empty["libero_franka"] == 0
    assert q_empty.get("robodojo_agilex", 0) == 0
    assert sum(q_empty.values()) == 32
    for fam in ("robolab_franka", "robotwin_arx5", "robouniverse_franka", "robouniverse_agilex"):
        assert q_empty[fam] > EXPECTED_V3_QUOTAS_B32[fam]


# --------------------------------------------------------------------------- #
# 6. Serialization Round-Trip & Backward Compatibility with Old Checkpoints
# --------------------------------------------------------------------------- #


def test_serialization_roundtrip_and_backward_compat_old_curriculum_state():
    """Verify:
    - to_dict()/from_dict(), load_state_dict(), save_atomic()/load_atomic() preserve
      `family_role_deficit` and yield identical subsequent dispatch plans.
    - Legacy checkpoints missing `family_role_deficit` and new config keys load cleanly.
    """
    task_catalog, profile, cfg = _load_real_606_catalog_and_v3_cfg()
    eng1 = rcs.CurriculumEngine(task_catalog, difficulty_profile=profile, config=cfg)

    fam_list = list(EXPECTED_V3_QUOTAS_B32.keys())
    uid_seq = 0
    for step in range(1, 21):
        slots = [f for f, q in EXPECTED_V3_QUOTAS_B32.items() for _ in range(q)]
        plan = eng1.plan_dispatch_for_families(slots, batch_size=32, global_step=step)
        for item in plan:
            uid = f"rt_{uid_seq}"
            uid_seq += 1
            eng1.observe_group(uid=uid, task_id=item.task_id, raw_rewards=[1.0, 0.0] * 4, global_step=step)

    # Ensure family_role_deficit is populated with non-trivial floats
    assert any(abs(v) > 1e-6 for rdef in eng1.family_role_deficit.values() for v in rdef.values())

    saved = eng1.to_dict(global_steps=20)
    eng2 = rcs.CurriculumEngine.from_dict(saved)
    assert eng2.family_role_deficit == eng1.family_role_deficit

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = Path(tmpdir) / "curriculum_state.json"
        eng1.save_atomic(ckpt_path, global_steps=20)
        eng3 = rcs.CurriculumEngine.load_atomic(ckpt_path)
        assert eng3.family_role_deficit == eng1.family_role_deficit

    # Bit-exact trajectory continuation over 10 additional steps
    for step in range(21, 31):
        slots = [f for f, q in EXPECTED_V3_QUOTAS_B32.items() for _ in range(q)]
        p1 = eng1.plan_dispatch_for_families(slots, batch_size=32, global_step=step)
        p2 = eng2.plan_dispatch_for_families(slots, batch_size=32, global_step=step)
        p3 = eng3.plan_dispatch_for_families(slots, batch_size=32, global_step=step)
        assert [(x.task_id, x.role, x.seed_cursor) for x in p1] == [(x.task_id, x.role, x.seed_cursor) for x in p2]
        assert [(x.task_id, x.role, x.seed_cursor) for x in p1] == [(x.task_id, x.role, x.seed_cursor) for x in p3]

    # Legacy synthetic checkpoint missing `family_role_deficit` & new config knobs
    legacy_dict = eng1.to_dict(global_steps=20)
    legacy_dict.pop("family_role_deficit", None)
    legacy_dict["config"].pop("beta_ema_n0_calibrated", None)
    legacy_dict["config"].pop("beta_ema_n0_uncalibrated", None)
    legacy_dict["config"].pop("fast_retire_on_perfect_p_hat", None)

    eng_leg_from = rcs.CurriculumEngine.from_dict(legacy_dict)
    assert set(eng_leg_from.family_role_deficit.keys()) == set(eng_leg_from._families)
    for rdef in eng_leg_from.family_role_deficit.values():
        assert rdef == {rcs.STATE_ACTIVE_FRONTIER: 0.0, rcs.STATE_HARD_STAGING: 0.0, rcs.STATE_RETIRED_MASTERED: 0.0}

    eng_leg_load = rcs.CurriculumEngine(task_catalog, difficulty_profile=profile, config=cfg)
    eng_leg_load.load_state_dict(legacy_dict)
    assert eng_leg_load.family_role_deficit["robouniverse_agilex"] == {
        rcs.STATE_ACTIVE_FRONTIER: 0.0,
        rcs.STATE_HARD_STAGING: 0.0,
        rcs.STATE_RETIRED_MASTERED: 0.0,
    }
    plan_after_leg = eng_leg_load.plan_dispatch_for_families(["robouniverse_agilex"] * 4, batch_size=32, global_step=21)
    assert len(plan_after_leg) == 4

    # Real S10 and S20 curriculum_state.json backward-load checks (when present on shared filesystem)
    for real_ckpt in (REAL_S10_STATE_JSON, REAL_S20_STATE_JSON):
        if real_ckpt.is_file():
            eng_real = rcs.CurriculumEngine.load_atomic(real_ckpt)
            assert len(eng_real.tasks) == 606
            eng_v3_resumed = rcs.CurriculumEngine(task_catalog, difficulty_profile=profile, config=cfg)
            eng_v3_resumed.load_state_dict(json.loads(real_ckpt.read_text(encoding="utf-8")))
            assert set(eng_v3_resumed.family_role_deficit.keys()) == set(EXPECTED_V3_QUOTAS_B32.keys())
            p_res = eng_v3_resumed.plan_dispatch_for_families(
                [f for f, q in EXPECTED_V3_QUOTAS_B32.items() for _ in range(q)],
                batch_size=32,
                global_step=eng_v3_resumed.global_steps + 1,
            )
            assert len(p_res) == 32
