"""Comprehensive CPU-only verification suite for v12 Async Sample Mixer,
Curriculum Fixes, Seed Unwrapping, and verl_v12_dev MetricsAggregator.

Covers:
  1. 50-step Asymmetric Async Discrete-Event Simulation (B=64 and B=32, sync=1)
     proving LIBERO ready buffer NEVER overflows, staleness_shield_picks == 0,
     kept batch shares match UniMax targets within +-2 pp every step, and
     within-family active Gini < 0.05.
  2. Cooldown-aware hard_staging (0 cooldown breaks with 132/141 or 141/141 on cooldown)
     & beta_ema hysteresis (1/8 blocked, 2/8 promotes, 3x 0/8 re-demotes,
     3x 8/8 retires from 0.50, 1x 3/8 reactivates from 0.90).
  3. Seed unwrapping & eval-leakage guard (monotonic rgbd_realism_seed 0..25+,
     monotonic non-LIBERO episode.seed, LIBERO episode.seed strictly inside
     train seeds 0..39 / 5..46).
  4. verl_v12_dev MetricsAggregator aggregation rules (weighted_avg / sum / last)
     and StreamingDataloaderAsync 0-prompt backpressure non-spinning refill.
  5. should_soft_wait threshold fix, dispatch_seq FIFO ordering, throttled anomaly
     handling, load_state_dict empty epoch-queue init, UniMax target share telemetry,
     and all adapted v11 regression tests.
"""

from __future__ import annotations

import ast
import heapq
import inspect
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parent
VERL_V12_DIR = SCRIPTS_DIR.parent / "verl_v12_dev"
for p in (str(VERL_V12_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import rstack_curriculum_sampler_v12 as rcs  # noqa: E402
from verl.trainer.ppo.v1.utils import MetricsAggregator  # noqa: E402


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _gini(values: list[int | float]) -> float:
    xs = sorted(float(v) for v in values)
    n = len(xs)
    if n == 0:
        return 0.0
    total = sum(xs)
    if total <= 0.0:
        return 0.0
    weighted = sum((2 * (i + 1) - n - 1) * x for i, x in enumerate(xs))
    return weighted / (n * total)


def _make_task(
    task_id: str,
    *,
    family: str,
    horizon_tier: str = "medium",
    budget: int = 300,
    base_wall_limit: float = 900.0,
    skill_category: str = "pick",
    ema_wall_s: float = 0.0,
) -> dict:
    return {
        "task_id": task_id,
        "benchmark": "libero" if family == "libero_franka" else ("robolab" if family == "robolab_franka" else "robouniverse"),
        "embodiment": "agilex_piper_dual" if "agilex" in family else "franka_panda",
        "family": family,
        "skill_category": skill_category,
        "horizon_tier": horizon_tier,
        "budget": budget,
        "base_wall_limit": base_wall_limit,
        "mean_wall_s": ema_wall_s,
    }


def _build_realistic_v12_catalog() -> tuple[dict[str, dict], dict[str, dict]]:
    """Build a 528-task catalog mirroring v11 S70 family/state/latency profiles."""
    specs = {
        # family: (n_active, n_hard, n_retired, mean_wall_s)
        "libero_franka": (67, 5, 6, 324.0),
        "robouniverse_franka": (144, 46, 15, 424.0),
        "robouniverse_agilex": (89, 72, 4, 423.0),
        "robolab_franka": (47, 18, 10, 452.0),
    }
    tasks: dict[str, dict] = {}
    profile_tasks: dict[str, dict] = {}
    for fam, (n_act, n_hard, n_ret, wall_s) in specs.items():
        for i in range(n_act):
            tid = f"{fam}__act_{i:03d}"
            tasks[tid] = _make_task(tid, family=fam, ema_wall_s=wall_s)
            profile_tasks[tid] = {"partition": "frontier", "sr": 0.40, "mean_wall_s": wall_s}
        for i in range(n_hard):
            tid = f"{fam}__hard_{i:03d}"
            tasks[tid] = _make_task(tid, family=fam, ema_wall_s=wall_s * 1.1)
            profile_tasks[tid] = {"partition": "hard_staging", "sr": 0.0, "mean_wall_s": wall_s * 1.1}
        for i in range(n_ret):
            tid = f"{fam}__ret_{i:03d}"
            tasks[tid] = _make_task(tid, family=fam, ema_wall_s=wall_s * 0.6)
            profile_tasks[tid] = {"partition": "trivial", "sr": 0.95, "mean_wall_s": wall_s * 0.6}
    # Add zero-share family to ensure it never leaks
    tasks["robodojo__zero_0"] = _make_task("robodojo__zero_0", family="robodojo_agilex", ema_wall_s=500.0)
    profile_tasks["robodojo__zero_0"] = {"partition": "frontier", "sr": 0.30, "mean_wall_s": 500.0}
    return tasks, {"tasks": profile_tasks}


# --------------------------------------------------------------------------- #
# 1. 50-Step Asymmetric Async Discrete-Event Simulation (B=64 & B=32, sync=1)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "batch_size,train_step_s,max_outstanding_mult",
    [
        (64, 1200.0, 1.8),
        (32, 600.0, 1.8),
    ],
)
def test_50_step_asymmetric_async_discrete_event_simulation(
    batch_size: int,
    train_step_s: float,
    max_outstanding_mult: float,
):
    """Simulate 50 async RL steps with exact v11 asymmetric family latencies & keep efficiencies."""
    tasks, profile = _build_realistic_v12_catalog()
    cfg = rcs.CurriculumConfig(
        seed=1234,
        stratification_mode="unimax_1level_epoch",
        unimax_alpha=0.70,
        unimax_max_repeat_frac=0.25,
        ring_min_repeat_steps=4,
        role_active_frontier=0.92,
        role_hard_staging=0.05,
        role_retired_mastered=0.03,
        hard_probe_backoff_enable=True,
        hard_probe_backoff_base=4,
        hard_probe_backoff_max=24,
        per_family_backpressure_enable=True,
        family_base_shares={
            "libero_franka": 0.1875,
            "robouniverse_franka": 0.34375,
            "robouniverse_agilex": 0.28125,
            "robolab_franka": 0.1875,
            "robodojo_agilex": 0.0,
        },
        adaptive_family_mixing=False,
    )
    eng = rcs.CurriculumEngine(tasks, difficulty_profile=profile, config=cfg)

    # Family physics matching v11 forensic audit
    fam_wall_mean = {
        "libero_franka": 324.0,
        "robolab_franka": 452.0,
        "robouniverse_franka": 424.0,
        "robouniverse_agilex": 423.0,
    }
    fam_keep_prob = {
        "libero_franka": 0.88,
        "robolab_franka": 0.77,
        "robouniverse_franka": 0.70,
        "robouniverse_agilex": 0.66,
    }
    max_outstanding_groups = round(max_outstanding_mult * batch_size)
    watermark_groups = batch_size
    max_off_policy_threshold = 4

    sim_rng = random.Random(2026 + batch_size)
    now = 0.0
    next_uid_idx = 0
    # Priority queue of (finish_time, uid, task_id, family, role)
    inflight_heap: list[tuple[float, str, str, str, str]] = []
    inflight_by_fam: Counter[str] = Counter()
    ready_uids: set[str] = set()
    ready_by_fam: Counter[str] = Counter()
    prompt_steps: dict[str, int] = {}

    always_active_draws: dict[str, Counter[str]] = defaultdict(Counter)
    initial_active = {
        fam: [tid for tid, t in eng.tasks.items() if t.family == fam and t.state == rcs.STATE_ACTIVE_FRONTIER]
        for fam in fam_wall_mean
    }

    max_R_libero = 0
    max_R_libero_cap_seen = 0
    total_shield_picks = 0
    max_share_err_pp = 0.0
    zero_dispatch_ticks = 0

    def _refill(cur_step: int, cur_t: float) -> int:
        nonlocal next_uid_idx, zero_dispatch_ticks
        n_inflight = len(inflight_heap)
        n_ready = len(ready_uids)
        free_water = max(0, watermark_groups - n_inflight)
        free_out = max(0, max_outstanding_groups - (n_inflight + n_ready))
        max_prompts = min(free_water, free_out)
        fam_slots = eng.compute_backpressure_family_plan(
            ready_by_fam=ready_by_fam,
            inflight_by_fam={f: float(inflight_by_fam[f]) for f in fam_wall_mean},
            max_prompts=max_prompts,
            batch_size=batch_size,
            global_step=cur_step,
        )
        if not fam_slots:
            zero_dispatch_ticks += 1
            return 0
        plan = eng.plan_dispatch_for_families(fam_slots, batch_size=batch_size, global_step=cur_step)
        for item in plan:
            uid = f"u_{next_uid_idx:06d}"
            next_uid_idx += 1
            eng.register_inflight(
                uid,
                task_id=item.task_id,
                stratum=item.stratum,
                role=item.role,
                dispatch_step=cur_step,
            )
            prompt_steps[uid] = cur_step
            inflight_by_fam[item.family] += 1
            w_mean = fam_wall_mean[item.family]
            # Realistic bounded log-normal-ish spread around family mean wall time
            dur = max(120.0, sim_rng.gauss(w_mean, w_mean * 0.15))
            heapq.heappush(inflight_heap, (cur_t + dur, uid, item.task_id, item.family, item.role))
            if item.role == rcs.STATE_ACTIVE_FRONTIER:
                always_active_draws[item.family][item.task_id] += 1
        return len(plan)

    def _process_completion(ev_t: float, uid: str, tid: str, fam: str, role: str, cur_step: int) -> None:
        nonlocal max_R_libero, max_R_libero_cap_seen
        inflight_by_fam[fam] -= 1
        # Generate group rewards with target keep efficiency (keep active tasks stable so active set stays fixed)
        keep_p = fam_keep_prob[fam]
        if role == rcs.STATE_HARD_STAGING:
            # Hard staging probes fail most of the time, matching v11
            kept = False
            rewards = [0.0] * 8
        elif role == rcs.STATE_RETIRED_MASTERED:
            kept = sim_rng.random() < 0.40
            rewards = [1.0] * 7 + [0.0] if kept else [1.0] * 8
        else:
            kept = sim_rng.random() < keep_p
            if kept:
                # Mixed group (3/8 or 4/8) so p_hat stays in healthy frontier band
                k = 3 if sim_rng.random() < 0.5 else 4
                rewards = [1.0] * k + [0.0] * (8 - k)
            else:
                # Evicted zero-variance group (mostly 0/8)
                rewards = [0.0] * 8 if sim_rng.random() < 0.85 else [1.0] * 8

        eng.observe_group(
            uid=uid,
            task_id=tid,
            raw_rewards=rewards,
            global_step=cur_step,
            wall_s=[fam_wall_mean[fam]] * 8,
            expected_n=8,
        )
        if kept:
            ready_uids.add(uid)
            ready_by_fam[fam] += 1
            if fam == "libero_franka":
                max_R_libero = max(max_R_libero, ready_by_fam[fam])
                _, r_max_now, _, _ = eng.compute_backpressure_caps(batch_size, global_step=cur_step)
                max_R_libero_cap_seen = max(max_R_libero_cap_seen, r_max_now["libero_franka"])
                assert ready_by_fam[fam] <= max_R_libero_cap_seen, (
                    f"LIBERO overflowed ready cap at step {cur_step}: "
                    f"R={ready_by_fam[fam]} > cap={max_R_libero_cap_seen}"
                )
        else:
            # DAPO evicted immediately
            eng.release_inflight([uid])
            prompt_steps.pop(uid, None)

    # Warm-start dispatch at step 1
    _refill(cur_step=1, cur_t=now)

    # Run 50 trainer steps
    for step in range(1, 51):
        # Advance until step is ready (with S1 cold-start waiting until all active families meet quota,
        # and subsequent steps consuming as soon as train_step_s has elapsed AND >= batch_size ready)
        step_ready_target_t = now + (0.0 if step == 1 else train_step_s)
        quotas, R_max, _, _ = eng.compute_backpressure_caps(batch_size, global_step=step)

        while True:
            # Drain all completions that occurred up to step_ready_target_t
            while inflight_heap and inflight_heap[0][0] <= step_ready_target_t:
                ev_t, uid, tid, fam, role = heapq.heappop(inflight_heap)
                now = max(now, ev_t)
                _process_completion(ev_t, uid, tid, fam, role, step)
                _refill(cur_step=step, cur_t=now)

            now = max(now, step_ready_target_t)
            # Evict stale if any (should be 0!)
            stale = {
                u
                for u in ready_uids
                if (step - prompt_steps[u] + 1) > max_off_policy_threshold
            }
            assert not stale, f"Step {step}: unexpected stale eviction of {len(stale)} groups!"

            quotas, R_max, _, _ = eng.compute_backpressure_caps(batch_size, global_step=step)
            enough = len(ready_uids) >= batch_size
            if step == 1:
                enough = enough and all(ready_by_fam[f] >= quotas[f] for f in fam_wall_mean)
            else:
                # Mirror bounded soft-wait: at B=32 even 1 group is 3.125 pp, so wait for shortfall >= 1;
                # at B=64 1 group is 1.56 pp <= 2 pp, so wait when shortfall >= 2.
                min_sf = 1 if batch_size <= 32 else 2
                short_fams = [f for f in fam_wall_mean if quotas[f] - ready_by_fam[f] >= min_sf]
                if short_fams and any(inflight_by_fam[f] > 0 for f in short_fams):
                    enough = False

            if enough:
                break

            assert inflight_heap, f"Deadlock at step {step}: ready={dict(ready_by_fam)}, quotas={quotas}"
            ev_t, uid, tid, fam, role = heapq.heappop(inflight_heap)
            now = max(now, ev_t)
            _process_completion(ev_t, uid, tid, fam, role, step)
            _refill(cur_step=step, cur_t=now)

        # Stage B batch selection
        selected, stats = eng.select_batch_uids(
            sampleable_uids=ready_uids,
            prompt_steps=prompt_steps,
            batch_size=batch_size,
            global_step=step,
            max_off_policy_threshold=max_off_policy_threshold,
        )
        assert len(selected) == batch_size
        total_shield_picks += int(stats["staleness_shield_picks"])

        # Remove consumed UIDs
        for uid in selected:
            fam = eng.inflight_uid_meta[uid]["family"]
            ready_uids.remove(uid)
            ready_by_fam[fam] -= 1
            prompt_steps.pop(uid, None)
        eng.release_inflight(selected)

        # Check kept batch family share error vs UniMax target on EVERY step!
        m = eng.metrics()
        for fam in fam_wall_mean:
            actual_share = m[f"curriculum/batch_share/{fam}"]
            target_share = m[f"curriculum/family_target_share/{fam}"]
            err_pp = abs(actual_share - target_share) * 100.0
            max_share_err_pp = max(max_share_err_pp, err_pp)
            assert err_pp <= 2.0 + 1e-6, (
                f"B={batch_size} step={step} fam={fam}: actual={actual_share:.4f} vs target={target_share:.4f} "
                f"(err={err_pp:.2f} pp > 2 pp)"
            )
            # Verify telemetry keys exist
            assert f"curriculum/ready_f/{fam}" in m
            assert f"curriculum/inflight_f/{fam}" in m
            assert f"curriculum/keep_eff_f/{fam}" in m
            assert f"curriculum/backpressure_blocked_f/{fam}" in m

        # Immediately refill after consuming batch
        _refill(cur_step=step, cur_t=now)

    # Final invariant assertions across all 50 steps!
    _, R_max_final, _, _ = eng.compute_backpressure_caps(batch_size, global_step=50)
    assert max_R_libero <= max(R_max_final["libero_franka"], max_R_libero_cap_seen), (
        f"LIBERO overflowed ready cap: max_R={max_R_libero} > max_cap={max(R_max_final['libero_franka'], max_R_libero_cap_seen)}"
    )
    assert total_shield_picks == 0, f"Expected 0 staleness_shield_picks, got {total_shield_picks}"
    assert max_share_err_pp <= 2.0 + 1e-6
    assert zero_dispatch_ticks > 0, "Expected backpressure cap to cleanly emit 0-prompt ticks"

    # Within-family active exposure Gini < 0.05 for every family (over tasks that stayed active)
    for fam, act_tids in initial_active.items():
        stayed_active = [tid for tid in act_tids if eng.tasks[tid].state == rcs.STATE_ACTIVE_FRONTIER]
        counts = [always_active_draws[fam][tid] for tid in stayed_active]
        g = _gini(counts)
        assert g < 0.05, f"B={batch_size} fam={fam}: active Gini={g:.4f} >= 0.05 (min={min(counts)}, max={max(counts)})"


# --------------------------------------------------------------------------- #
# 2. Cooldown-Aware hard_staging & beta_ema Hysteresis Tests
# --------------------------------------------------------------------------- #


def test_hard_staging_zero_cooldown_breaks_with_132_of_141_on_cooldown():
    """Prove 0 cooldown breaks when 132/141 (and 141/141) hard_staging tasks are on cooldown."""
    tasks: dict[str, dict] = {}
    for i in range(40):
        tasks[f"act_{i}"] = _make_task(f"act_{i}", family="robouniverse_franka")
    for i in range(141):
        tasks[f"hard_{i}"] = _make_task(f"hard_{i}", family="robouniverse_agilex")

    cfg = rcs.CurriculumConfig(
        stratification_mode="unimax_1level_epoch",
        hard_probe_backoff_enable=True,
        hard_probe_backoff_base=4,
        hard_probe_backoff_max=24,
        role_active_frontier=0.92,
        role_hard_staging=0.05,
        role_retired_mastered=0.03,
        seed=7,
    )
    eng = rcs.CurriculumEngine(tasks, config=cfg)

    global_step = 70
    for i in range(141):
        ts = eng.tasks[f"hard_{i}"]
        ts.state = rcs.STATE_HARD_STAGING
        # 132 tasks on cooldown (until step 75..94), only 9 tasks ready (until <= 70)
        ts.hard_cooldown_until_step = (global_step + 5 + (i % 20)) if i < 132 else (global_step - 1)

    # Role share must scale with n_hard_ready=9, NOT total n_hard=141!
    rshares = eng._compute_unimax_role_shares(batch_size=64, global_step=global_step)
    expected_cap = 9.0 / (64.0 * 4.0)  # 0.03515625 < 0.05
    assert rshares[rcs.STATE_HARD_STAGING] == pytest.approx(expected_cap)
    assert rshares[rcs.STATE_ACTIVE_FRONTIER] == pytest.approx(1.0 - expected_cap)

    # Dispatch 200 prompts at step 70 (holding all dispatched hard tasks as in-flight so at most 9 ready exist):
    cooldown_breaks = 0
    picked_hard: set[str] = set()
    for batch_idx in range(10):
        plan = eng.plan_dispatch(num_prompts=20, batch_size=64, global_step=global_step)
        for item in plan:
            ts = eng.tasks[item.task_id]
            if item.role == rcs.STATE_HARD_STAGING:
                if ts.hard_cooldown_until_step > global_step:
                    cooldown_breaks += 1
                picked_hard.add(item.task_id)
            eng.register_inflight(
                f"u_{batch_idx}_{item.task_id}_{item.seed_cursor}",
                task_id=item.task_id,
                stratum=item.stratum,
                role=item.role,
                dispatch_step=global_step,
            )
    assert cooldown_breaks == 0, f"Broke cooldown {cooldown_breaks} times!"
    assert picked_hard.issubset({f"hard_{i}" for i in range(132, 141)})

    # Now put ALL 141/141 hard tasks on cooldown -> eff_hard == 0.0, _pick_ring_task returns None!
    for i in range(141):
        eng.tasks[f"hard_{i}"].hard_cooldown_until_step = global_step + 10
    rshares_all_cd = eng._compute_unimax_role_shares(batch_size=64, global_step=global_step)
    assert rshares_all_cd[rcs.STATE_HARD_STAGING] == 0.0
    assert eng._pick_ring_task(rcs.STATE_HARD_STAGING, set(), global_step) is None

    # Even with a single hard task on cooldown, _pick_ring_task must return None (old len(cands) > 1 bug!)
    eng_single = rcs.CurriculumEngine(
        {
            "act_0": _make_task("act_0", family="libero_franka"),
            "hard_only": _make_task("hard_only", family="libero_franka"),
        },
        config=cfg,
    )
    eng_single.tasks["hard_only"].state = rcs.STATE_HARD_STAGING
    eng_single.tasks["hard_only"].hard_cooldown_until_step = 99
    assert eng_single._pick_ring_task(rcs.STATE_HARD_STAGING, set(), global_step=10) is None


def test_v12_promotion_gate_and_beta_ema_hysteresis_exact_math():
    """Verify:
    - 1/8 does NOT promote; 2/8 DOES promote and resets ab_sum to beta_ema_n0 (8.0).
    - Promoted task (p_hat=0.15) re-demotes in EXACTLY 3 straight 0/8 draws.
    - Active task (p_hat=0.50, steady-state ab_sum=20) retires in EXACTLY 3 straight 8/8 draws.
    - Retired task (p_hat=0.90, steady-state ab_sum=20) reactivates immediately on a single 3/8 draw.
    """
    cfg = rcs.CurriculumConfig(
        ema_mode="beta_ema",
        beta_ema_n0=8.0,
        beta_ema_gamma=0.60,
        reset_ab_on_promote=True,
        promote_min_sr=0.25,
        promote_p_hat_floor=0.15,
        demote_consec_zero=3,
        demote_p_hat=0.05,
        retire_p_hat=0.85,
        retire_consec=3,
        reactivate_p_hat=0.75,
        hard_probe_backoff_enable=True,
        hard_probe_backoff_base=4,
        hard_probe_backoff_max=24,
    )
    tasks = {
        "t_hard": _make_task("t_hard", family="robouniverse_agilex"),
        "t_active": _make_task("t_active", family="libero_franka"),
        "t_retired": _make_task("t_retired", family="robolab_franka"),
    }
    eng = rcs.CurriculumEngine(tasks, config=cfg)

    # 1) Hard task with bloated legacy ab_sum (~36)
    th = eng.tasks["t_hard"]
    th.state = rcs.STATE_HARD_STAGING
    th.beta_alpha = 0.36
    th.beta_beta = 35.64
    th.p_hat = 0.01

    # 1/8 fluke MUST NOT promote!
    r1 = eng.observe_group(uid="h_fluke", task_id="t_hard", raw_rewards=[1.0] + [0.0] * 7, global_step=10)
    assert th.state == rcs.STATE_HARD_STAGING
    assert r1["transition"] is None
    assert eng.counters["promotions_total"] == 0
    # Backoff cap check (max 24, not 40)
    for k in range(6):
        eng.observe_group(uid=f"h_miss_{k}", task_id="t_hard", raw_rewards=[0.0] * 8, global_step=20 + k * 30)
    assert th.hard_cooldown_until_step - (20 + 5 * 30) == 24

    # 2/8 MUST promote & reset ab_sum == beta_ema_n0 (8.0) instead of preserving bloated ab_sum!
    r2 = eng.observe_group(uid="h_promo", task_id="t_hard", raw_rewards=[1.0] * 2 + [0.0] * 6, global_step=200)
    assert th.state == rcs.STATE_ACTIVE_FRONTIER
    assert r2["transition"] == f"{rcs.STATE_HARD_STAGING}->{rcs.STATE_ACTIVE_FRONTIER}"
    assert eng.counters["promotions_total"] == 1
    assert (th.beta_alpha + th.beta_beta) == pytest.approx(8.0)
    assert th.p_hat == pytest.approx(0.15)  # floored at promote_p_hat_floor

    # Promoted task at p_hat=0.15 re-demotes in EXACTLY 3 straight 0/8 draws
    for draw_i in (1, 2):
        eng.observe_group(uid=f"h_redem_{draw_i}", task_id="t_hard", raw_rewards=[0.0] * 8, global_step=200 + draw_i)
        assert th.state == rcs.STATE_ACTIVE_FRONTIER, f"Demoted too early on draw {draw_i}"
    r_dem = eng.observe_group(uid="h_redem_3", task_id="t_hard", raw_rewards=[0.0] * 8, global_step=203)
    assert th.state == rcs.STATE_HARD_STAGING
    assert r_dem["transition"] == f"{rcs.STATE_ACTIVE_FRONTIER}->{rcs.STATE_HARD_STAGING}"
    assert th.p_hat <= 0.05

    # 2) Active task at steady-state ab_sum=20.0, p_hat=0.50 retires in EXACTLY 3 straight 8/8 draws!
    ta = eng.tasks["t_active"]
    ta.state = rcs.STATE_ACTIVE_FRONTIER
    ta.beta_alpha = 10.0
    ta.beta_beta = 10.0
    ta.p_hat = 0.50
    for draw_i in (1, 2):
        eng.observe_group(uid=f"a_win_{draw_i}", task_id="t_active", raw_rewards=[1.0] * 8, global_step=10 + draw_i)
        assert ta.state == rcs.STATE_ACTIVE_FRONTIER, f"Retired too early on draw {draw_i}"
    r_ret = eng.observe_group(uid="a_win_3", task_id="t_active", raw_rewards=[1.0] * 8, global_step=13)
    assert ta.p_hat == pytest.approx(1.0 - 0.5 * (0.60**3))  # 0.892 >= 0.85
    assert ta.state == rcs.STATE_RETIRED_MASTERED
    assert r_ret["transition"] == f"{rcs.STATE_ACTIVE_FRONTIER}->{rcs.STATE_RETIRED_MASTERED}"

    # 3) Retired task at steady-state ab_sum=20.0, p_hat=0.90 reactivates IMMEDIATELY on a single 3/8 draw!
    tr = eng.tasks["t_retired"]
    tr.state = rcs.STATE_RETIRED_MASTERED
    tr.beta_alpha = 18.0
    tr.beta_beta = 2.0
    tr.p_hat = 0.90
    r_react = eng.observe_group(
        uid="r_reg",
        task_id="t_retired",
        raw_rewards=[1.0] * 3 + [0.0] * 5,
        global_step=50,
    )
    assert tr.p_hat == pytest.approx(0.60 * 0.90 + 0.40 * 0.375)  # 0.69 < 0.75
    assert tr.state == rcs.STATE_ACTIVE_FRONTIER
    assert r_react["transition"] == f"{rcs.STATE_RETIRED_MASTERED}->{rcs.STATE_ACTIVE_FRONTIER}"


# --------------------------------------------------------------------------- #
# 3. Seed Unwrapping & Eval-Leakage Guard Test
# --------------------------------------------------------------------------- #


def test_seed_unwrapping_and_libero_eval_leakage_guard():
    """Verify:
    - rgbd_realism_seed is strictly monotonic 0..25 for ALL families.
    - Non-LIBERO episode.seed advances monotonically 0..25 (obj_pose_rand).
    - LIBERO episode.seed stays strictly inside train seeds (0..39 for spatial/object/goal/10,
      5..46 for libero_90) and NEVER collides with held-out eval seeds (40..49 / 0..4)!
    """
    assert rcs._HAS_VERL, "Requires verl environment to test CurriculumStreamingDataloaderAsync._build_rlhf_sample"

    # Build a lightweight uninitialized instance with mock _source_rows, _task_row_index, config, curriculum
    dl = object.__new__(rcs.CurriculumStreamingDataloaderAsync)
    dl.config = SimpleNamespace(data={"prompt_key": "prompt"})
    dl.curriculum = SimpleNamespace(cfg=rcs.CurriculumConfig(unwrap_seed_cursor=True))

    source_rows: list[dict] = []
    task_row_index: dict[str, list[tuple[int, int]]] = defaultdict(list)

    # LIBERO spatial/0: train seeds 0..39 (40 rows; eval is 40..49)
    for s in range(40):
        idx = len(source_rows)
        source_rows.append(
            {
                "prompt": [{"role": "user", "content": "libero_spatial/0"}],
                "extra_info": {
                    "episode": {
                        "task": "libero_spatial/0",
                        "seed": s,
                        "options": {"budget": 220, "rgbd_realism": {"prob": 0.85}},
                    }
                },
            }
        )
        task_row_index["libero_spatial/0"].append((0, idx))

    # LIBERO-90: train seeds 5..46 (42 rows; eval is 0..4)
    for s in range(5, 47):
        idx = len(source_rows)
        source_rows.append(
            {
                "prompt": [{"role": "user", "content": "libero_90/5"}],
                "extra_info": {
                    "episode": {
                        "task": "libero_90/5",
                        "seed": s,
                        "options": {"budget": 470, "rgbd_realism": {"prob": 0.85}},
                    }
                },
            }
        )
        task_row_index["libero_90/5"].append((0, idx))

    # Non-LIBERO families (each has a single parquet row with seed=0)
    non_libero_specs = [
        ("000098_sweep", "robouniverse_franka"),
        ("agx8000__ep_01e4", "robouniverse_agilex"),
        ("robolab__pumpkin", "robolab_franka"),
    ]
    for tid, _fam in non_libero_specs:
        idx = len(source_rows)
        source_rows.append(
            {
                "prompt": [{"role": "user", "content": tid}],
                "extra_info": {
                    "episode": {
                        "task": tid,
                        "seed": 0,
                        "options": {"budget": 240, "rgbd_realism": {"prob": 0.85}},
                    }
                },
            }
        )
        task_row_index[tid].append((0, idx))

    dl._source_rows = [source_rows]
    dl._task_row_index = dict(task_row_index)

    # Test seed_cursor = 0..55 (covers 0..25 AND tests wrap-around past 40 & 42!)
    lib_sp_ep_seeds, lib_sp_rgbd_seeds = [], []
    lib_90_ep_seeds, lib_90_rgbd_seeds = [], []
    non_lib_ep_seeds: dict[str, list[int]] = defaultdict(list)
    non_lib_rgbd_seeds: dict[str, list[int]] = defaultdict(list)

    for cursor in range(56):
        item_sp = rcs.DispatchPlanItem(
            task_id="libero_spatial/0",
            stratum="libero_franka:short",
            family="libero_franka",
            horizon_tier="short",
            role=rcs.STATE_ACTIVE_FRONTIER,
            seed_cursor=cursor,
        )
        s_sp = dl._build_rlhf_sample(item_sp)
        ep_sp = s_sp["extra_info"]["episode"]
        lib_sp_ep_seeds.append(ep_sp["seed"])
        lib_sp_rgbd_seeds.append(ep_sp["options"]["rgbd_realism_seed"])

        item_90 = rcs.DispatchPlanItem(
            task_id="libero_90/5",
            stratum="libero_franka:long",
            family="libero_franka",
            horizon_tier="long",
            role=rcs.STATE_ACTIVE_FRONTIER,
            seed_cursor=cursor,
        )
        s_90 = dl._build_rlhf_sample(item_90)
        ep_90 = s_90["extra_info"]["episode"]
        lib_90_ep_seeds.append(ep_90["seed"])
        lib_90_rgbd_seeds.append(ep_90["options"]["rgbd_realism_seed"])

        for tid, fam in non_libero_specs:
            item_nl = rcs.DispatchPlanItem(
                task_id=tid,
                stratum=f"{fam}:medium",
                family=fam,
                horizon_tier="medium",
                role=rcs.STATE_ACTIVE_FRONTIER,
                seed_cursor=cursor,
            )
            s_nl = dl._build_rlhf_sample(item_nl)
            ep_nl = s_nl["extra_info"]["episode"]
            non_lib_ep_seeds[tid].append(ep_nl["seed"])
            non_lib_rgbd_seeds[tid].append(ep_nl["options"]["rgbd_realism_seed"])

    # 1. rgbd_realism_seed strictly monotonic 0..55 (and 0..25) across ALL families
    assert lib_sp_rgbd_seeds[:26] == list(range(26))
    assert lib_90_rgbd_seeds[:26] == list(range(26))
    assert lib_sp_rgbd_seeds == list(range(56))
    assert lib_90_rgbd_seeds == list(range(56))

    # 2. LIBERO episode.seed NEVER leaks into held-out eval seeds (40..49 or 0..4)!
    assert all(0 <= s <= 39 for s in lib_sp_ep_seeds), f"LIBERO spatial leaked: {set(lib_sp_ep_seeds)}"
    assert all(5 <= s <= 46 for s in lib_90_ep_seeds), f"LIBERO-90 leaked: {set(lib_90_ep_seeds)}"
    assert not (set(lib_sp_ep_seeds) & set(range(40, 50)))
    assert not (set(lib_90_ep_seeds) & set(range(0, 5)))

    # 3. Non-LIBERO episode.seed AND rgbd_realism_seed strictly monotonic 0..25 (and 0..55)!
    for tid, _ in non_libero_specs:
        assert non_lib_ep_seeds[tid][:26] == list(range(26))
        assert non_lib_rgbd_seeds[tid][:26] == list(range(26))
        assert non_lib_ep_seeds[tid] == list(range(56))


# --------------------------------------------------------------------------- #
# 4. verl_v12_dev MetricsAggregator & Layer-2 Backpressure Refill Tests
# --------------------------------------------------------------------------- #


def test_verl_v12_metrics_aggregator_curriculum_rules():
    """Verify verl_v12_dev MetricsAggregator:
    - curriculum/batch_share/*, kept_share/*, dispatched_share/* -> weighted_avg
    - curriculum/staleness_shield_picks, stratify_wait_s -> sum
    - point-in-time counters & gauges -> last
    """
    agg = MetricsAggregator()
    # Two mini-batches with 29.5% vs 15.6% LIBERO share (the exact v11 bug scenario!)
    agg.add_step_metrics(
        {
            "curriculum/batch_share/libero_franka": 0.295,
            "curriculum/kept_share/libero_franka": 0.28,
            "curriculum/dispatched_share/libero_franka": 0.20,
            "curriculum/staleness_shield_picks": 13,
            "curriculum/stratify_wait_s": 0.75,
            "curriculum/promotions_total": 190,
            "curriculum/retirements_total": 20,
            "curriculum/n_active_frontier": 347,
            "curriculum/sr_family/libero_franka": 0.44,
            "curriculum/family_target_share/libero_franka": 0.1875,
            "curriculum/overall_p_hat": 0.34,
        },
        sample_count=32,
    )
    agg.add_step_metrics(
        {
            "curriculum/batch_share/libero_franka": 0.155,
            "curriculum/kept_share/libero_franka": 0.18,
            "curriculum/dispatched_share/libero_franka": 0.16,
            "curriculum/staleness_shield_picks": 1,
            "curriculum/stratify_wait_s": 1.25,
            "curriculum/promotions_total": 194,
            "curriculum/retirements_total": 21,
            "curriculum/n_active_frontier": 345,
            "curriculum/sr_family/libero_franka": 0.45,
            "curriculum/family_target_share/libero_franka": 0.1875,
            "curriculum/overall_p_hat": 0.35,
        },
        sample_count=32,
    )
    out = agg.get_aggregated_metrics()
    assert out["curriculum/batch_share/libero_franka"] == pytest.approx(0.225)
    assert out["curriculum/kept_share/libero_franka"] == pytest.approx(0.23)
    assert out["curriculum/dispatched_share/libero_franka"] == pytest.approx(0.18)
    assert out["curriculum/staleness_shield_picks"] == pytest.approx(14.0)
    assert out["curriculum/stratify_wait_s"] == pytest.approx(2.0)
    assert out["curriculum/promotions_total"] == pytest.approx(194.0)
    assert out["curriculum/retirements_total"] == pytest.approx(21.0)
    assert out["curriculum/n_active_frontier"] == pytest.approx(345.0)
    assert out["curriculum/sr_family/libero_franka"] == pytest.approx(0.45)
    assert out["curriculum/family_target_share/libero_franka"] == pytest.approx(0.1875)
    assert out["curriculum/overall_p_hat"] == pytest.approx(0.35)


def test_layer2_refill_to_watermark_returns_zero_without_spinning_when_capped():
    """Verify CurriculumStreamingDataloaderAsync._refill_to_watermark dispatches 0 cleanly
    when all families are at their backpressure cap and never triggers _wakeup."""
    import asyncio

    tasks = {
        f"lib_{i}": _make_task(f"lib_{i}", family="libero_franka", ema_wall_s=324.0) for i in range(20)
    }
    tasks.update(
        {f"ru_{i}": _make_task(f"ru_{i}", family="robouniverse_franka", ema_wall_s=424.0) for i in range(20)}
    )
    cfg = rcs.CurriculumConfig(
        stratification_mode="unimax_1level_epoch",
        per_family_backpressure_enable=True,
    )
    eng = rcs.CurriculumEngine(tasks, config=cfg)

    dl = object.__new__(rcs.CurriculumStreamingDataloaderAsync)
    dl.curriculum = eng
    dl.config = SimpleNamespace(data=SimpleNamespace(train_batch_size=16))
    dl.input_exhausted = False
    dl.global_steps = 5
    dl.default_rollout_n = 8
    dl.watermark_sessions = 16 * 8
    dl.max_outstanding_groups = 32
    dl.filter_groups_metric = "raw_reward"
    dl._wakeup = asyncio.Event()
    dl._dapo_classification_cache = {"train": {}}
    dl.finished_keys = {"train": set()}
    dl.pending_keys = {"train": set()}
    dl.running_keys = {"train": set()}
    dl.failure_keys = {"train": set()}
    dl.finished_session_keys = {"train": set()}
    dl.failure_session_keys = {"train": set()}

    # Populate ready_keys above R_max for BOTH families (q=8 each -> R_max=10 each)
    for fam, prefix in (("libero_franka", "lib"), ("robouniverse_franka", "ru")):
        for i in range(10):
            uid = f"ready_{prefix}_{i}"
            eng.register_inflight(uid, task_id=f"{prefix}_{i}", dispatch_step=5)
            dl.finished_keys["train"].add(uid)

    submitted = []
    dl._submit_batch_to_rollout = lambda b, p: submitted.append((len(b), p)) or len(b)
    dl._next_train_batch_for_families = lambda fams: pytest.fail(f"Should not build batch when capped: {fams}")

    n_disp = dl._refill_to_watermark()
    assert n_disp == 0
    assert submitted == []
    assert not dl._wakeup.is_set()
    m = eng.metrics()
    assert m["curriculum/backpressure_blocked_f/libero_franka"] == 1.0
    assert m["curriculum/backpressure_blocked_f/robouniverse_franka"] == 1.0
    assert m["curriculum/ready_f/libero_franka"] == 10.0


# --------------------------------------------------------------------------- #
# 5. Additional v12 Fixes: should_soft_wait, dispatch_seq FIFO, Throttling,
#    UniMax Target Share Telemetry, and Empty Epoch-Queue Load Fix
# --------------------------------------------------------------------------- #


def test_should_soft_wait_only_aborts_at_threshold_not_threshold_minus_one():
    tasks = {
        "lib_0": _make_task("lib_0", family="libero_franka"),
        "ru_0": _make_task("ru_0", family="robouniverse_franka"),
    }
    cfg = rcs.CurriculumConfig(
        stratification_mode="unimax_1level_epoch",
        max_stratify_wait_s=20.0,
        soft_wait_min_shortfall=2,
        soft_wait_min_completed_frac=5.0 / 8.0,
    )
    eng = rcs.CurriculumEngine(tasks, config=cfg)

    # Batch size 4 -> quotas lib=2, ru=2. Sampleable has 4 lib (span=3) and 0 ru (shortfall=2).
    # Running has 1 ru at 6/8 sessions.
    for i in range(4):
        eng.register_inflight(f"u_lib_{i}", task_id="lib_0", dispatch_step=8)
    eng.register_inflight("u_ru_run", task_id="ru_0", dispatch_step=10)

    # At global_step=10, p_step=8 -> span = 10 - 8 + 1 = 3 == threshold - 1 (for threshold=4).
    # v12 MUST still soft-wait (NOT abort at span=3)!
    assert eng.should_soft_wait(
        sampleable_uids=[f"u_lib_{i}" for i in range(4)],
        running_completed_sessions={"u_ru_run": 6},
        prompt_steps={f"u_lib_{i}": 8 for i in range(4)},
        batch_size=4,
        global_step=10,
        max_off_policy_threshold=4,
        wait_elapsed_s=1.0,
        rollout_n=8,
    ) is True

    # At global_step=11, p_step=8 -> span = 11 - 8 + 1 = 4 >= threshold=4 -> MUST abort soft-wait!
    assert eng.should_soft_wait(
        sampleable_uids=[f"u_lib_{i}" for i in range(4)],
        running_completed_sessions={"u_ru_run": 6},
        prompt_steps={f"u_lib_{i}": 8 for i in range(4)},
        batch_size=4,
        global_step=11,
        max_off_policy_threshold=4,
        wait_elapsed_s=1.0,
        rollout_n=8,
    ) is False


def test_stage_b_dispatch_seq_fifo_tie_breaking():
    """Verify Stage B selects older dispatch_seq first even if UUID string sorts later."""
    tasks = {
        "lib_0": _make_task("lib_0", family="libero_franka"),
        "ru_0": _make_task("ru_0", family="robouniverse_franka"),
    }
    cfg = rcs.CurriculumConfig(stratification_mode="unimax_1level_epoch")
    eng = rcs.CurriculumEngine(tasks, config=cfg)

    # Register "zzz_oldest" FIRST (dispatch_seq=0) and "aaa_newest" SECOND (dispatch_seq=1)
    eng.register_inflight("zzz_oldest", task_id="lib_0", dispatch_step=5)
    eng.register_inflight("aaa_newest", task_id="lib_0", dispatch_step=5)
    eng.register_inflight("ru_uid_0", task_id="ru_0", dispatch_step=5)

    selected, _ = eng.select_batch_uids(
        sampleable_uids=["zzz_oldest", "aaa_newest", "ru_uid_0"],
        prompt_steps={"zzz_oldest": 5, "aaa_newest": 5, "ru_uid_0": 5},
        batch_size=2,  # quotas: lib=1, ru=1
        global_step=5,
    )
    assert "zzz_oldest" in selected
    assert "aaa_newest" not in selected


def test_unimax_epoch_queue_honors_anomaly_throttled_and_logs_actual_target_shares():
    """Verify:
    1. anomaly_status == 'throttled' is honored in _pop_family_epoch_task (~0.25x draw rate).
    2. Under unimax_1level_epoch, explicit positive family_base_shares ARE honored and logged;
       when family_base_shares is empty, UniMax falls back to N_AF**alpha (~27% / ~73%).
    """
    tasks = {f"lib_{i}": _make_task(f"lib_{i}", family="libero_franka") for i in range(10)}
    tasks.update({f"ru_{i}": _make_task(f"ru_{i}", family="robouniverse_franka") for i in range(40)})

    # Explicit positive family_base_shares (90% libero / 10% ru) must be honored, NOT ignored!
    cfg = rcs.CurriculumConfig(
        seed=42,
        stratification_mode="unimax_1level_epoch",
        unimax_alpha=0.70,
        anomaly_throttle_factor=0.25,
        family_base_shares={"libero_franka": 0.90, "robouniverse_franka": 0.10},
    )
    eng = rcs.CurriculumEngine(tasks, config=cfg)
    eng.tasks["lib_0"].anomaly_status = "throttled"

    draws = Counter()
    for _ in range(400):
        t = eng._pop_family_epoch_task("libero_franka", set())
        assert t is not None
        draws[t.task_id] += 1

    clean_mean = sum(draws[f"lib_{i}"] for i in range(1, 10)) / 9.0
    assert draws["lib_0"] < 0.55 * clean_mean, (
        f"Throttled task was not throttled: throttled={draws['lib_0']} vs clean_mean={clean_mean:.1f}"
    )

    # Telemetry check: explicit family_base_shares (0.90 / 0.10) must be honored!
    eng._last_batch_size = 64
    m = eng.metrics()
    assert m["curriculum/family_target_share/libero_franka"] == pytest.approx(58.0 / 64.0, abs=1e-6)
    assert m["curriculum/family_target_share/robouniverse_franka"] == pytest.approx(6.0 / 64.0, abs=1e-6)
    assert (
        m["curriculum/family_target_share/libero_franka"]
        + m["curriculum/family_target_share/robouniverse_franka"]
    ) == pytest.approx(1.0)

    # Fallback check: when family_base_shares is empty, UniMax uses N_AF**alpha (~27% / ~73%)
    cfg_fallback = rcs.CurriculumConfig(
        seed=42,
        stratification_mode="unimax_1level_epoch",
        unimax_alpha=0.70,
        family_base_shares={},
    )
    eng_fb = rcs.CurriculumEngine(tasks, config=cfg_fallback)
    eng_fb._last_batch_size = 64
    m_fb = eng_fb.metrics()
    assert m_fb["curriculum/family_target_share/libero_franka"] < 0.40
    assert m_fb["curriculum/family_target_share/robouniverse_franka"] > 0.60


def test_unimax_honors_family_base_shares_invariant_to_af_count_doubling():
    """Prove exact family_base_shares are honored even when AgileX AF doubles 45 -> 105,
    and gracefully redistributed ONLY when a family has 0 active_frontier tasks.
    """
    target_shares = {
        "libero_franka": 0.25,
        "robolab_franka": 0.1875,
        "robouniverse_franka": 0.28125,
        "robouniverse_agilex": 0.28125,
    }

    def _build_engine(n_agilex_af: int, n_robolab_af: int = 35):
        tasks = {}
        for i in range(61):
            tasks[f"lib_{i}"] = _make_task(f"lib_{i}", family="libero_franka")
        for i in range(n_robolab_af):
            tasks[f"rl_{i}"] = _make_task(f"rl_{i}", family="robolab_franka")
        if n_robolab_af == 0:
            # Keep robolab present in hard_staging so family exists with 0 AF tasks
            tasks["rl_hs_0"] = _make_task("rl_hs_0", family="robolab_franka")
        for i in range(83):
            tasks[f"ruf_{i}"] = _make_task(f"ruf_{i}", family="robouniverse_franka")
        for i in range(n_agilex_af):
            tasks[f"agx_{i}"] = _make_task(f"agx_{i}", family="robouniverse_agilex")
        cfg = rcs.CurriculumConfig(
            seed=1337,
            stratification_mode="unimax_1level_epoch",
            unimax_alpha=0.70,
            unimax_max_repeat_frac=0.25,
            role_active_frontier=1.0,
            role_hard_staging=0.0,
            role_retired_mastered=0.0,
            family_base_shares=dict(target_shares),
        )
        eng = rcs.CurriculumEngine(tasks, config=cfg)
        if n_robolab_af == 0:
            eng.tasks["rl_hs_0"].state = rcs.STATE_HARD_STAGING
        return eng

    # Case 1: N_AF[agilex] = 45
    eng_45 = _build_engine(n_agilex_af=45)
    shares_45 = eng_45._compute_unimax_active_family_shares(active_slots_per_batch=32.0)
    quotas_45 = eng_45._compute_unimax_family_quotas(batch_size=32, global_step=51)
    for fam, expected in target_shares.items():
        assert shares_45[fam] == pytest.approx(expected, abs=1e-12)
    assert quotas_45 == {
        "libero_franka": 8,
        "robolab_franka": 6,
        "robouniverse_franka": 9,
        "robouniverse_agilex": 9,
    }

    # Case 2: N_AF[agilex] more than doubles 45 -> 105 -> shares & quotas stay IDENTICAL!
    eng_105 = _build_engine(n_agilex_af=105)
    shares_105 = eng_105._compute_unimax_active_family_shares(active_slots_per_batch=32.0)
    quotas_105 = eng_105._compute_unimax_family_quotas(batch_size=32, global_step=51)
    for fam, expected in target_shares.items():
        assert shares_105[fam] == pytest.approx(expected, abs=1e-12)
    assert quotas_105 == quotas_45

    # Case 3: Graceful redistribution ONLY when a family has 0 active_frontier tasks
    eng_zero_rl = _build_engine(n_agilex_af=65, n_robolab_af=0)
    shares_zero_rl = eng_zero_rl._compute_unimax_active_family_shares(active_slots_per_batch=32.0)
    assert shares_zero_rl["robolab_franka"] == 0.0
    rem_tot = 0.25 + 0.28125 + 0.28125
    assert shares_zero_rl["libero_franka"] == pytest.approx(0.25 / rem_tot, abs=1e-12)
    assert shares_zero_rl["robouniverse_franka"] == pytest.approx(0.28125 / rem_tot, abs=1e-12)
    assert shares_zero_rl["robouniverse_agilex"] == pytest.approx(0.28125 / rem_tot, abs=1e-12)


def test_load_state_dict_empty_family_epoch_queues_runs_n_seen_cold_start():
    """Verify saved_eq == {} or {fam: []} triggers the n_seen-sorted cold-start initializer."""
    tasks = {f"rl_{i}": _make_task(f"rl_{i}", family="robolab_franka") for i in range(8)}
    cfg = rcs.CurriculumConfig(stratification_mode="unimax_1level_epoch", seed=11)
    eng = rcs.CurriculumEngine(tasks, config=cfg)
    ckpt = eng.to_dict(global_steps=30)
    # Simulate legacy checkpoint with empty dict or empty per-family lists
    ckpt["family_epoch_queues"] = {"robolab_franka": []}
    for i in range(8):
        ckpt["tasks"][f"rl_{i}"]["n_seen"] = 0 if i == 5 else 10

    eng2 = rcs.CurriculumEngine(tasks, config=cfg)
    eng2.load_state_dict(ckpt)
    assert eng2.family_epoch_queues["robolab_franka"][0] == "rl_5"

    ckpt["family_epoch_queues"] = {}
    eng3 = rcs.CurriculumEngine(tasks, config=cfg)
    eng3.load_state_dict(ckpt)
    assert eng3.family_epoch_queues["robolab_franka"][0] == "rl_5"


# --------------------------------------------------------------------------- #
# 6. Adapted v11 Regression Suite (Zero Regressions on v12 Sampler!)
# --------------------------------------------------------------------------- #


def test_v11_regression_plan_dispatch_never_leaks_zero_share_family():
    cfg = rcs.CurriculumConfig(
        family_base_shares={"libero_franka": 0.50, "robouniverse_franka": 0.50, "robodojo_agilex": 0.0},
        max_inflight_short_frac=0.45,
        hard_family_quota_strict=False,
    )
    tasks = [
        _make_task("libero_spatial/0", family="libero_franka", horizon_tier="short"),
        _make_task("000001_pick", family="robouniverse_franka", horizon_tier="long"),
        _make_task("robodojo__long_0", family="robodojo_agilex", horizon_tier="long"),
        _make_task("robodojo__med_0", family="robodojo_agilex", horizon_tier="medium"),
    ]
    eng = rcs.CurriculumEngine(tasks, config=cfg)
    for i in range(4):
        eng.register_inflight(f"u_short_{i}", task_id="libero_spatial/0", stratum="libero_franka:short")
    eng.dispatch_deficit["robouniverse_franka:long"] = -5.0
    eng.dispatch_deficit["libero_franka:short"] = +3.0
    eng.dispatch_deficit["robodojo_agilex:long"] = 0.0
    eng.dispatch_deficit["robodojo_agilex:medium"] = 0.0

    plan = eng.plan_dispatch(num_prompts=8, batch_size=8, global_step=11)
    assert len(plan) == 8
    assert [item for item in plan if item.family == "robodojo_agilex"] == []


def test_v11_regression_load_state_dict_skips_removed_and_preserves_metadata():
    old_tasks = [
        _make_task("robodojo__removed_0", family="robodojo_agilex", horizon_tier="long", budget=600),
        _make_task("taskB", family="robouniverse_agilex", horizon_tier="medium", budget=400, base_wall_limit=600.0, skill_category="old_skill"),
    ]
    old_eng = rcs.CurriculumEngine(
        old_tasks,
        config=rcs.CurriculumConfig(seed=7, family_base_shares={"robouniverse_agilex": 0.8, "robodojo_agilex": 0.2}),
    )
    old_eng.tasks["taskB"].state = rcs.STATE_RETIRED_MASTERED
    old_eng.tasks["taskB"].p_hat = 0.88
    old_eng.tasks["taskB"].n_seen = 24
    old_eng.tasks["taskB"].seed_cursor = 9
    old_eng.dispatch_deficit["robodojo_agilex:long"] = 1.75
    old_eng.assembly_deficit["robodojo_agilex:long"] = 2
    ckpt = old_eng.to_dict(global_steps=10)

    new_tasks = [
        _make_task("taskB", family="robouniverse_agilex", horizon_tier="long", budget=900, base_wall_limit=1200.0, skill_category="new_skill"),
        _make_task("taskC", family="libero_franka", horizon_tier="short", budget=300),
        _make_task("robodojo__kept_0", family="robodojo_agilex", horizon_tier="long", budget=600),
    ]
    new_eng = rcs.CurriculumEngine(
        new_tasks,
        config=rcs.CurriculumConfig(seed=7, family_base_shares={"robouniverse_agilex": 0.6, "libero_franka": 0.4, "robodojo_agilex": 0.0}),
    )
    new_eng.load_state_dict(ckpt)
    assert "robodojo__removed_0" not in new_eng.tasks
    assert new_eng.tasks["taskB"].budget == 900
    assert new_eng.tasks["taskB"].skill_category == "new_skill"
    assert new_eng.tasks["taskB"].state == rcs.STATE_RETIRED_MASTERED
    assert new_eng.tasks["taskB"].seed_cursor == 9
    assert new_eng.dispatch_deficit.get("robodojo_agilex:long", 0.0) == 0.0
    assert new_eng.assembly_deficit.get("robodojo_agilex:long", 0) == 0


def test_v11_regression_select_batch_uids_deficit_and_zero_quota_deprioritization():
    cfg = rcs.CurriculumConfig(
        family_base_shares={"libero_franka": 0.50, "robouniverse_franka": 0.50, "robodojo_agilex": 0.0},
        assembly_deficit_clamp=2,
    )
    tasks = [
        _make_task("lib_0", family="libero_franka", horizon_tier="short"),
        _make_task("ru_0", family="robouniverse_franka", horizon_tier="long"),
        _make_task("dojo_0", family="robodojo_agilex", horizon_tier="long"),
    ]
    eng = rcs.CurriculumEngine(tasks, config=cfg)
    eng.register_inflight("u_lib_1", task_id="lib_0", stratum="libero_franka:short")
    eng.register_inflight("u_lib_2", task_id="lib_0", stratum="libero_franka:short")
    eng.assembly_deficit["robodojo_agilex:long"] = 2
    selected, _ = eng.select_batch_uids(
        sampleable_uids=["u_lib_1", "u_lib_2"],
        prompt_steps={"u_lib_1": 1, "u_lib_2": 1},
        batch_size=4,
        global_step=2,
    )
    assert set(selected) == {"u_lib_1", "u_lib_2"}
    assert eng.assembly_deficit["robouniverse_franka:long"] == 2
    assert eng.assembly_deficit["robodojo_agilex:long"] == 0

    eng.release_inflight(["u_lib_1", "u_lib_2"])
    eng.register_inflight("u_dojo_old", task_id="dojo_0", stratum="robodojo_agilex:long")
    eng.register_inflight("u_lib_a", task_id="lib_0", stratum="libero_franka:short")
    eng.register_inflight("u_lib_b", task_id="lib_0", stratum="libero_franka:short")
    eng.register_inflight("u_lib_c", task_id="lib_0", stratum="libero_franka:short")
    eng.register_inflight("u_ru_a", task_id="ru_0", stratum="robouniverse_franka:long")
    eng.assembly_deficit["robodojo_agilex:long"] = 2
    selected2, _ = eng.select_batch_uids(
        sampleable_uids=["u_dojo_old", "u_lib_a", "u_lib_b", "u_lib_c", "u_ru_a"],
        prompt_steps={"u_dojo_old": 1, "u_lib_a": 5, "u_lib_b": 5, "u_lib_c": 5, "u_ru_a": 5},
        batch_size=4,
        global_step=6,
        max_off_policy_threshold=None,
    )
    assert "u_dojo_old" not in selected2


def test_v11_regression_no_blocking_ray_get_inside_async_def():
    src = Path(inspect.getfile(rcs)).read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.AsyncFunctionDef):
            for child in ast.walk(node):
                if isinstance(child, ast.Attribute) and child.attr == "get":
                    if isinstance(child.value, ast.Name) and child.value.id == "ray":
                        raise AssertionError(f"Found blocking ray.get inside async def {node.name}")


def test_v11_regression_unimax_equity_ring_caps_and_migration():
    tasks = {}
    for i in range(20):
        tasks[f"ru_f_{i}"] = {
            "family": "robouniverse_franka",
            "horizon_tier": "short" if i < 2 else ("medium" if i < 16 else "long"),
            "mean_wall_s": 50.0 + i * 5.0,
            "sr": 0.4,
        }
    for i in range(12):
        tasks[f"rl_{i}"] = {
            "family": "robolab_franka",
            "horizon_tier": "short" if i < 2 else "medium",
            "mean_wall_s": 80.0 + i * 4.0,
            "sr": 0.5,
        }
    for i in range(2):
        tasks[f"ret_{i}"] = {
            "family": "robouniverse_agilex",
            "horizon_tier": "long",
            "mean_wall_s": 120.0,
            "sr": 0.95,
        }
    for i in range(10):
        tasks[f"hard_{i}"] = {
            "family": "robouniverse_agilex",
            "horizon_tier": "long",
            "mean_wall_s": 180.0 + i * 3.0,
            "sr": 0.0,
        }
    cfg = rcs.CurriculumConfig(
        stratification_mode="unimax_1level_epoch",
        unimax_alpha=0.70,
        unimax_max_repeat_frac=0.25,
        ring_min_repeat_steps=4,
        dispatch_longest_first=True,
        role_active_frontier=0.85,
        role_hard_staging=0.10,
        role_retired_mastered=0.05,
        family_base_shares={
            "robouniverse_franka": 0.4,
            "robolab_franka": 0.3,
            "robouniverse_agilex": 0.3,
            "robodojo_agilex": 0.0,
        },
        seed=42,
    )
    eng = rcs.CurriculumEngine(tasks, config=cfg)
    for i in range(2):
        eng.tasks[f"ret_{i}"].state = rcs.STATE_RETIRED_MASTERED
    for i in range(10):
        eng.tasks[f"hard_{i}"].state = rcs.STATE_HARD_STAGING

    draws = Counter()
    for step in range(1, 17):
        plan = eng.plan_dispatch(8, batch_size=8, global_step=step)
        assert len(plan) == 8
        walls = [eng.tasks[p.task_id].ema_wall_s for p in plan]
        assert all(walls[k] >= walls[k + 1] - 1e-9 for k in range(len(walls) - 1))
        for p in plan:
            draws[p.task_id] += 1

    assert max(draws["ret_0"], draws["ret_1"]) <= 5
    rl_short = (draws["rl_0"] + draws["rl_1"]) / 2.0
    rl_med = sum(draws[f"rl_{i}"] for i in range(2, 12)) / 10.0
    assert rl_short <= rl_med + 1.5
    act_draws = [draws[tid] for tid, t in eng.tasks.items() if t.state == rcs.STATE_ACTIVE_FRONTIER]
    assert min(act_draws) >= 2 and max(act_draws) - min(act_draws) <= 3
