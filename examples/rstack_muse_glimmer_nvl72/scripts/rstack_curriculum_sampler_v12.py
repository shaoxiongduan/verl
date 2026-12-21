#!/usr/bin/env python3
"""Multi-Benchmark Online EMA Frontier Curriculum + Stratified Async Sampler for verl V1.

Implements a clean two-layer architecture for scaling Qwen4-35B-A3B RL
(`separate_async + score_centering + TransferQueue + filter_groups`) across
heterogeneous robotics benchmarks (LIBERO + RoboUniverse + RoboLab + RoboDojo):

  Layer 1 — `CurriculumEngine`:
      Pure Python, zero Ray/torch dependency, 100% deterministic & unit-testable.
      - Loads `difficulty_profile.json` (`difficulty_profile/1.0`) + task metadata.
      - Per-task state machine: `active_frontier`, `retired_mastered`,
        `hard_staging`, `quarantined`.
      - Unfiltered per-group EMA solve rate & telemetry tracking.
      - Within-stratum SNR priority weighting with optional asymmetric peak
        (`p_peak = 0.425`) + recency boost + anti-duplication guard.
      - Role allocation (`85%` active_frontier, `8%` near-miss-weighted hard_staging
        probe, `7%` least-recently-tested retired_mastered rehearsal).
      - Hierarchical `(family x horizon_tier)` stratification for arbitrary batch
        size `B` (`24, 32, 36, 48, 64, ...`) with bounded `±30%` adaptive family
        learnability mixing (hard `libero_franka >= 15%` floor) and soft
        skill-category deficit balancing.
      - Two-stage async wave elimination (dispatch deficit + startup long-first
        pre-lead + in-flight short-horizon cap; batch assembly Tier 1 staleness
        shield -> Tier 2 stratified quota -> Tier 3 bounded backfill + soft wait).
      - Anti-hack / broken-task anomaly detector writing `curriculum_anomalies.jsonl`.
      - Calibrated per-task straggler `wall_limit` helper & Kimi K2.5 `Toggle`
        conditional length-budget hook/config.
      - Atomic JSON checkpoint serialization (`to_dict` / `from_dict` / `save_atomic`).

  Layer 2 — `CurriculumStreamingDataloaderAsync(StreamingDataloaderAsync)`:
      Exact `verl` V1 async dataloader subclass enabled purely via Hydra flags
      (`trainer.v1.sampler.custom_sampler.{path, name}` + `sampler_kwargs`) with
      zero edits to `verl` or `rstack`:
      - Fixes P0 Trap #2: re-resolves `filter_groups_metric` from
        `config.algorithm.filter_groups` before `super().__init__` so DAPO
        zero-variance eviction & W&B `raw_mean`/`ev0`/`ev1`/`keep_ratio` remain active.
      - Fixes P0 Trap #3: loads each parquet in `source_parquets` independently via
        `pandas.read_parquet` + native Python dicts (zero Arrow struct concatenation
        across heterogeneous LIBERO + RoboUniverse schemas).
      - Hooks `_dapo_filtered_keys` for ONE batched TransferQueue fetch of
        `["rm_scores", "extra_fields", "num_turns"]` BEFORE eviction, feeding 100%
        unfiltered group outcomes into `CurriculumEngine`.
      - Hooks `save_checkpoint` / `load_checkpoint` for atomic `curriculum_state.json`
        persistence and in-flight UID recovery.
"""

import copy
import json
import logging
import math
import os
import random
import re
import time
import uuid
from collections import Counter, OrderedDict, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Constants & Canonical Taxonomy
# --------------------------------------------------------------------------- #

STATE_ACTIVE_FRONTIER = "active_frontier"
STATE_RETIRED_MASTERED = "retired_mastered"
STATE_HARD_STAGING = "hard_staging"
STATE_QUARANTINED = "quarantined"
ALL_STATES = (
    STATE_ACTIVE_FRONTIER,
    STATE_RETIRED_MASTERED,
    STATE_HARD_STAGING,
    STATE_QUARANTINED,
)

HORIZON_TIERS = ("short", "medium", "long")
HORIZON_DISPATCH_PRELEAD_ORDER = ("long", "medium", "short")

SCHEMA_VERSION_STATE = "curriculum_state/1.0"
SCHEMA_VERSION_PROFILE = "difficulty_profile/1.0"

DEFAULT_FAMILY_ORDER = (
    "libero_franka",
    "robouniverse_franka",
    "robouniverse_agilex",
    "robolab_franka",
    "robodojo_agilex",
)

# Temperature-tempered (tau ~ 0.75) default family shares from Design Doc §3.4:
# At B=24 -> 6 / 6 / 6 / 4 / 2; B=32 -> 8 / 8 / 8 / 5 / 3; B=48 -> 12 / 12 / 12 / 8 / 4.
DEFAULT_FAMILY_BASE_SHARES: dict[str, float] = {
    "libero_franka": 6.0 / 24.0,
    "robouniverse_franka": 6.0 / 24.0,
    "robouniverse_agilex": 6.0 / 24.0,
    "robolab_franka": 4.0 / 24.0,
    "robodojo_agilex": 2.0 / 24.0,
}

# Default per-family horizon splits matching Design Doc §3.4 table:
# libero_franka:       (2/2/2 at B=24, 3/3/2 at B=32, 4/4/4 at B=48)
# robouniverse_franka: (2/3/1 at B=24, 3/3/2 at B=32, 4/5/3 at B=48)
# robouniverse_agilex: (1/2/3 at B=24, 2/3/3 at B=32, 3/4/5 at B=48)
# robolab_franka:      (2/2/0 at B=24, 2/2/1 at B=32, 3/3/2 at B=48)
# robodojo_agilex:     (0/1/1 at B=24, 0/1/2 at B=32, 0/2/2 at B=48)
DEFAULT_FAMILY_HORIZON_SHARES: dict[str, dict[str, float]] = {
    "libero_franka": {"short": 1.0 / 3.0, "medium": 1.0 / 3.0, "long": 1.0 / 3.0},
    "robouniverse_franka": {"short": 2.0 / 6.0, "medium": 3.0 / 6.0, "long": 1.0 / 6.0},
    "robouniverse_agilex": {"short": 1.0 / 6.0, "medium": 2.0 / 6.0, "long": 3.0 / 6.0},
    "robolab_franka": {"short": 0.42, "medium": 0.42, "long": 0.16},
    "robodojo_agilex": {"short": 0.0, "medium": 0.45, "long": 0.55},
    "robotwin_arx5": {"short": 0.0, "medium": 0.45, "long": 0.55},
}

DEFAULT_FAMILY_MIN_FLOORS: dict[str, float] = {
    "libero_franka": 0.15,
}


# --------------------------------------------------------------------------- #
# Pure-Python Helpers (Parquet Metadata, Taxonomy, Apportionment, Math)
# --------------------------------------------------------------------------- #


def to_plain(obj: Any) -> Any:
    """Recursively convert numpy/pandas/OmegaConf containers & scalars to plain Python."""
    if isinstance(obj, dict):
        return {str(k): to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_plain(v) for v in obj]
    # Handle OmegaConf DictConfig / ListConfig cleanly without importing omegaconf
    cls_name = type(obj).__name__
    if cls_name == "DictConfig":
        return {str(k): to_plain(v) for k, v in obj.items()}
    if cls_name == "ListConfig":
        return [to_plain(v) for v in obj]
    if hasattr(obj, "tolist") and not isinstance(obj, (str, bytes)):
        return to_plain(obj.tolist())
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):
        return obj.item()
    return obj


def effective_budget_from_extra(extra: Mapping[str, Any]) -> int | None:
    """Read effective per-episode budget from episode.options.budget or env.args.args.budget."""
    ep = extra.get("episode") or {}
    if isinstance(ep, Mapping):
        ep_opts = ep.get("options")
        if isinstance(ep_opts, Mapping) and ep_opts.get("budget") is not None:
            return int(ep_opts["budget"])
    env = extra.get("env") or {}
    if isinstance(env, Mapping):
        env_args = env.get("args")
        if isinstance(env_args, Mapping):
            inner = env_args.get("args")
            if isinstance(inner, Mapping) and inner.get("budget") is not None:
                return int(inner["budget"])
    return None


def infer_horizon_tier(
    *,
    budget: int | None = None,
    suite: str = "",
    embodiment: str = "",
    mean_wall_s: float | None = None,
) -> str:
    """Classify task horizon tier (short / medium / long) matching Design Doc §3.4."""
    if suite == "libero_10":
        return "long"
    if budget is not None:
        if budget >= 390:
            return "long"
        if "agilex" in (embodiment or "") and budget >= 380:
            return "long"
        if budget <= 280:
            return "short"
        return "medium"
    if mean_wall_s is not None:
        if mean_wall_s < 130.0:
            return "short"
        if mean_wall_s >= 220.0:
            return "long"
    return "medium"


def canonicalize_family(
    *,
    family: str | None = None,
    benchmark: str | None = None,
    embodiment: str | None = None,
    task_id: str = "",
    suite: str = "",
) -> str:
    """Map task/profile family names into the canonical 5-family curriculum taxonomy.

    Importantly, `eval_rstack_difficulty_gauge.py` emits LIBERO sub-suite names
    (e.g. `libero_spatial`, `libero_90`) in `family`; this function consolidates
    all LIBERO suites under `libero_franka` while preserving the sub-suite in
    `skill_category`.
    """
    fam = (family or "").strip().lower()
    bench = (benchmark or "").strip().lower()
    emb = (embodiment or "").strip().lower()

    if fam.startswith("libero") or bench == "libero" or task_id.startswith("libero_") or suite.startswith("libero_"):
        return "libero_franka"
    if fam in DEFAULT_FAMILY_BASE_SHARES:
        return fam
    if bench == "robodojo" or task_id.startswith("robodojo__") or fam.startswith("robodojo"):
        return "robodojo_agilex"
    if bench == "robotwin" or task_id.startswith("robotwin__") or fam.startswith("robotwin"):
        return "robotwin_arx5"
    if bench == "robolab" or task_id.startswith("robolab__") or fam.startswith("robolab"):
        return "robolab_franka"
    if bench == "robouniverse" or fam.startswith("robouniverse") or task_id.startswith("agx") or re.match(r"^\d{6}_", task_id):
        if "agilex" in emb or "agilex" in fam or task_id.startswith("agx"):
            return "robouniverse_agilex"
        return "robouniverse_franka"
    if fam:
        return fam
    if bench and emb:
        emb_short = "agilex" if "agilex" in emb else ("franka" if "franka" in emb else emb)
        return f"{bench}_{emb_short}"
    return suite or "unknown"


def infer_task_metadata(
    task_id: str,
    *,
    suite: str = "",
    budget: int | None = None,
    profile_entry: Mapping[str, Any] | None = None,
    desc_entry: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build normalized metadata dict `(benchmark, embodiment, family, skill_category, horizon_tier, budget)`."""
    prof = dict(profile_entry) if isinstance(profile_entry, Mapping) else {}
    desc = dict(desc_entry) if isinstance(desc_entry, Mapping) else {}

    eff_budget = prof.get("budget")
    if eff_budget is None:
        eff_budget = budget
    if eff_budget is not None:
        eff_budget = int(eff_budget)

    benchmark = str(prof.get("benchmark") or desc.get("benchmark") or "")
    embodiment = str(prof.get("embodiment") or desc.get("robot_profile") or "")
    raw_family = str(prof.get("family") or "")
    skill_category = str(prof.get("skill_category") or desc.get("category") or "")

    if task_id.startswith("libero_") or suite.startswith("libero_") or benchmark == "libero":
        lib_suite = task_id.split("/", 1)[0] if task_id.startswith("libero_") else (suite or raw_family or "libero")
        benchmark = "libero"
        embodiment = embodiment or "franka_panda"
        if not skill_category or skill_category == "unknown":
            skill_category = lib_suite
    elif task_id.startswith("robodojo__") or benchmark == "robodojo":
        benchmark = "robodojo"
        embodiment = embodiment or "agilex_piper_dual"
        if not skill_category:
            skill_category = task_id.split("__", 1)[1] if "__" in task_id else "robodojo"
    elif task_id.startswith("robotwin__") or benchmark == "robotwin":
        benchmark = "robotwin"
        embodiment = embodiment or "arx5_dual"
        if not skill_category:
            skill_category = task_id.split("__", 1)[1] if "__" in task_id else "robotwin"
    elif task_id.startswith("robolab__") or benchmark == "robolab":
        benchmark = "robolab"
        embodiment = embodiment or "franka_panda"
        if not skill_category:
            skill_category = "unknown"
    elif task_id.startswith("agx"):
        benchmark = benchmark or "robouniverse"
        embodiment = embodiment or "agilex_piper_dual"
        if not skill_category:
            skill_category = task_id.split("__", 1)[0] if "__" in task_id else "agx8000"
    elif re.match(r"^\d{6}_", task_id):
        benchmark = benchmark or "robouniverse"
        embodiment = embodiment or "franka_panda"
        if not skill_category:
            skill_category = task_id.split("_", 1)[1]
    else:
        benchmark = benchmark or suite or "unknown"
        embodiment = embodiment or "unknown"
        skill_category = skill_category or "unknown"

    family = canonicalize_family(
        family=raw_family,
        benchmark=benchmark,
        embodiment=embodiment,
        task_id=task_id,
        suite=suite,
    )

    horizon_tier = str(prof.get("horizon_tier") or "")
    if horizon_tier not in HORIZON_TIERS:
        mean_wall = prof.get("mean_wall_s")
        horizon_tier = infer_horizon_tier(
            budget=eff_budget,
            suite=skill_category if benchmark == "libero" else suite,
            embodiment=embodiment,
            mean_wall_s=float(mean_wall) if mean_wall is not None else None,
        )

    return {
        "benchmark": benchmark,
        "embodiment": embodiment,
        "family": family,
        "skill_category": skill_category,
        "horizon_tier": horizon_tier,
        "budget": eff_budget,
    }


def _largest_remainder_apportion(
    weights: Mapping[str, float],
    total: int,
    *,
    min_counts: Mapping[str, int] | None = None,
    tie_order: Sequence[str] | None = None,
) -> dict[str, int]:
    """Deterministic Hamilton / Largest-Remainder integer apportionment summing exactly to `total`."""
    keys = [k for k, w in weights.items() if w > 0 or (min_counts and min_counts.get(k, 0) > 0)]
    if total <= 0 or not keys:
        return {k: 0 for k in weights}

    result = {k: 0 for k in weights}
    mins = {k: max(0, int((min_counts or {}).get(k, 0))) for k in keys}
    min_sum = sum(mins.values())
    if min_sum >= total:
        # Scale down mins proportionally if total is smaller than sum of mins
        order = list(tie_order) if tie_order else sorted(keys)
        remaining = total
        for k in order:
            if k in mins and mins[k] > 0 and remaining > 0:
                take = min(mins[k], remaining)
                result[k] = take
                remaining -= take
        return result

    for k, m in mins.items():
        result[k] = m

    rem_total = total - min_sum
    w_sum = sum(max(0.0, float(weights[k])) for k in keys)
    if w_sum <= 0.0:
        # Equal fallback
        exact = {k: rem_total / len(keys) for k in keys}
    else:
        exact = {k: rem_total * max(0.0, float(weights[k])) / w_sum for k in keys}

    floors = {k: int(math.floor(exact[k])) for k in keys}
    for k, fl in floors.items():
        result[k] += fl

    leftover = total - sum(result.values())
    if leftover > 0:
        order_idx = {k: i for i, k in enumerate(tie_order)} if tie_order else {}
        ranked = sorted(
            keys,
            key=lambda k: (-(exact[k] - floors[k]), order_idx.get(k, 10**6), k),
        )
        for k in ranked[:leftover]:
            result[k] += 1
    return result


def _project_bounded_simplex(
    targets: Mapping[str, float],
    lows: Mapping[str, float],
    highs: Mapping[str, float],
) -> dict[str, float]:
    """Project positive target weights onto {s : lo_i <= s_i <= hi_i, sum(s_i) = 1.0}.

    Uses exact clamped iterative water-filling so every bound is strictly respected
    and sum(s) == 1.0 (within floating-point precision).
    """
    keys = list(targets.keys())
    if not keys:
        return {}
    lo = {k: max(0.0, float(lows.get(k, 0.0))) for k in keys}
    hi = {k: max(lo[k], min(1.0, float(highs.get(k, 1.0)))) for k in keys}

    # Ensure feasibility: sum(lo) <= 1.0 <= sum(hi)
    sum_lo = sum(lo.values())
    if sum_lo > 1.0:
        scale = 1.0 / sum_lo
        lo = {k: v * scale for k, v in lo.items()}
        hi = {k: max(lo[k], hi[k]) for k in keys}
    sum_hi = sum(hi.values())
    if sum_hi < 1.0:
        scale = 1.0 / sum_hi
        hi = {k: min(1.0, v * scale) for k in keys}

    # Normalize initial targets
    t_sum = sum(max(1e-12, float(targets[k])) for k in keys)
    cur = {k: max(1e-12, float(targets[k])) / t_sum for k in keys}

    fixed: dict[str, float] = {}
    free = set(keys)
    for _ in range(len(keys) + 2):
        rem_mass = 1.0 - sum(fixed.values())
        if not free:
            break
        free_sum = sum(cur[k] for k in free)
        if free_sum <= 0.0:
            scaled = {k: rem_mass / len(free) for k in free}
        else:
            scaled = {k: cur[k] * (rem_mass / free_sum) for k in free}

        newly_fixed = False
        for k in list(free):
            if scaled[k] < lo[k] - 1e-12:
                fixed[k] = lo[k]
                free.remove(k)
                newly_fixed = True
            elif scaled[k] > hi[k] + 1e-12:
                fixed[k] = hi[k]
                free.remove(k)
                newly_fixed = True
        if not newly_fixed:
            for k in free:
                fixed[k] = min(hi[k], max(lo[k], scaled[k]))
            break

    # Final numerical polish
    total = sum(fixed.values())
    if total > 0 and abs(total - 1.0) > 1e-9:
        # Adjust the largest non-clamped key (or normalize)
        diff = 1.0 - total
        adjustable = [k for k in keys if lo[k] + 1e-9 < fixed[k] < hi[k] - 1e-9]
        if adjustable:
            k0 = max(adjustable, key=lambda k: fixed[k])
            fixed[k0] = min(hi[k0], max(lo[k0], fixed[k0] + diff))
        else:
            fixed = {k: v / total for k, v in fixed.items()}
    return fixed


def _percentile(values: Sequence[float], pct: float) -> float:
    """Linear-interpolated percentile in [0, 100] without numpy dependency."""
    if not values:
        return 0.0
    xs = sorted(float(v) for v in values)
    if len(xs) == 1:
        return xs[0]
    pos = (max(0.0, min(100.0, pct)) / 100.0) * (len(xs) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return xs[lo]
    frac = pos - lo
    return xs[lo] * (1.0 - frac) + xs[hi] * frac


def _rng_state_to_json(state: tuple[Any, ...]) -> list[Any]:
    """Convert Python `random.Random.getstate()` tuple into JSON-serializable list."""
    version, internal_state, gauss_next = state
    return [int(version), [int(x) for x in internal_state], gauss_next]


def _rng_state_from_json(data: Sequence[Any]) -> tuple[Any, ...]:
    """Restore Python `random.Random.setstate()` tuple from JSON list."""
    return (int(data[0]), tuple(int(x) for x in data[1]), data[2])


def _load_yaml_or_json(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Load a YAML or JSON config file cleanly."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        try:
            import yaml  # type: ignore

            data = yaml.safe_load(text)
        except ImportError:
            data = json.loads(text)
    return dict(data or {})


# --------------------------------------------------------------------------- #
# Layer 1: Configuration & Per-Task State Dataclasses
# --------------------------------------------------------------------------- #


@dataclass
class CurriculumConfig:
    """All knobs for `CurriculumEngine` (Section 3 + P1 Frontier Upgrades)."""

    # Reproducibility
    seed: int = 1337

    # Unfiltered EMA parameters (§3.2 + v10 Beta-EMA + v12 hysteresis fix)
    ema_mode: str = "beta_ema"  # "linear" | "beta_ema"
    alpha_ema: float = 0.25
    n_prior: int = 2
    beta_ema_n0: float = 8.0
    beta_ema_n0_calibrated: float | None = None
    beta_ema_n0_uncalibrated: float | None = None
    beta_ema_gamma: float = 0.60
    reset_ab_on_promote: bool = True
    default_unseen_p_hat: float = 0.25

    # Per-task state machine transitions (§3.3 + v12 anti-thrashing)
    retire_p_hat: float = 0.85
    retire_consec: int = 3
    fast_retire_on_perfect_p_hat: float = 0.0
    reactivate_p_hat: float = 0.75
    demote_consec_zero: int = 3
    demote_p_hat: float = 0.05
    promote_min_sr: float = 0.25
    promote_p_hat_floor: float = 0.15
    broken_error_rate: float = 0.50
    broken_consec_draws: int = 3

    # Role allocation (§3.3 + v10 per-family independent buckets + v12 defaults)
    per_family_role_allocation: bool = False
    role_active_frontier: float = 0.92
    role_hard_staging: float = 0.05
    role_retired_mastered: float = 0.03

    # Hard/0% probe exponential backoff cooldown: min(max, base * 2^m)
    hard_probe_backoff_enable: bool = True
    hard_probe_backoff_base: int = 4
    hard_probe_backoff_max: int = 24

    # SNR priority weighting (§3.3 + P1 asymmetric peak p_peak ~ 0.425 + v10 additive floor)
    snr_formula: str = "max"  # "max" (max(eps, raw)) | "additive" (raw + eps)
    snr_eps: float = 0.04
    snr_gamma: float = 1.0
    snr_alpha1: float = 1.0
    snr_alpha2: float = 1.0
    asymmetric_snr_peak: bool = False
    auto_asymmetric_threshold: float | None = None
    beta_rec: float = 0.50
    h_rec: float = 25.0

    # Hierarchical stratification, P1 bounded adaptive family mixing, & v10 mastered spillover
    stratification_mode: str = "legacy"  # "legacy" (family x role x horizon) | "unimax_1level_epoch"
    unimax_alpha: float = 0.70
    unimax_max_repeat_frac: float = 0.25
    ring_min_repeat_steps: int = 4
    dispatch_longest_first: bool = True
    family_base_shares: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_FAMILY_BASE_SHARES)
    )
    family_horizon_shares: dict[str, dict[str, float]] = field(
        default_factory=lambda: {k: dict(v) for k, v in DEFAULT_FAMILY_HORIZON_SHARES.items()}
    )
    family_min_floors: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_FAMILY_MIN_FLOORS)
    )
    adaptive_family_mixing: bool = True
    adaptive_tilt_max: float = 0.30
    adaptive_ema_tau: float = 0.10
    spillover_enable: bool = False
    spillover_mastered_threshold: float = 0.70
    spillover_rehearsal_floor_mult: float = 0.30
    spillover_max_mult: float = 1.50
    hard_family_quota_strict: bool = False
    step_skill_anticollision: bool = False
    family_skill_max_fracs: dict[str, dict[str, float]] = field(default_factory=dict)
    skill_deficit_boost: float = 0.50

    # Two-stage async wave elimination (§3.4) & v12 Sample Mixer backpressure
    startup_prelead_steps: int = 1
    max_inflight_short_frac: float = 0.45
    max_stratify_wait_s: float = 20.0
    soft_wait_min_shortfall: int = 2
    soft_wait_min_completed_frac: float = 5.0 / 8.0
    assembly_deficit_clamp: int = 2

    # v12 Design A: Per-Family Backpressure-Coupled Dispatch (MiMo-V2.6 Sample Mixer)
    per_family_backpressure_enable: bool = True
    keep_eff_init: float = 0.75
    keep_eff_floor: float = 0.40
    keep_eff_ema_beta: float = 0.05
    backpressure_buf_mult: float = 1.20
    backpressure_ready_mult: float = 1.25
    backpressure_min_headroom: int = 2
    backpressure_wall_scale_min: float = 0.80
    backpressure_wall_scale_max: float = 1.35

    # v12 Seed Unwrapping (monotonic rgbd_realism_seed + non-LIBERO episode.seed)
    unwrap_seed_cursor: bool = True

    # Anti-hack anomaly detector (§3.5)
    anomaly_mode: str = "throttle"  # "throttle" or "quarantine" for soft flags
    anomaly_throttle_factor: float = 0.25
    anomaly_sr_surge_threshold: float = 0.40
    anomaly_surge_window_steps: int = 5
    anomaly_min_groups: int = 2
    anomaly_min_rollouts: int = 16
    anomaly_calls_ratio: float = 0.45
    anomaly_steps_ratio: float = 0.35
    anomaly_out_tok_ratio: float = 0.30
    hard_quarantine_sr: float = 0.75
    hard_quarantine_max_steps: float = 5.0
    hard_quarantine_max_calls: float = 1.0
    anomaly_log_path: str | None = None

    # P1: Calibrated per-task straggler wall_limit helper (Frontier §2.4 & §3.6)
    calibrate_wall_limit: bool = False
    wall_limit_min_s: float = 360.0
    wall_limit_max_s: float = 1200.0
    wall_limit_ema_mult: float = 3.0

    # P1: Kimi K2.5 Toggle conditional alternating length-budget hook (Frontier §1.2.5 & §3.4)
    toggle_enable: bool = False
    toggle_period_steps: int = 10
    toggle_p_hat_threshold: float = 0.60
    toggle_min_passes: int = 8
    toggle_percentile: float = 70.0
    toggle_soft_penalty_floor: float = 0.50
    toggle_passing_buf_maxlen: int = 64

    # Checkpoint / memory bounds
    max_observed_uids: int = 4000
    recent_groups_maxlen: int = 10

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "CurriculumConfig":
        if not data:
            return cls()
        plain = to_plain(dict(data))
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in plain.items() if k in valid_fields and v is not None}
        return cls(**filtered)

    @classmethod
    def from_file(cls, path: str | os.PathLike[str]) -> "CurriculumConfig":
        return cls.from_dict(_load_yaml_or_json(path))


TASK_CATALOG_METADATA_FIELDS: frozenset[str] = frozenset(
    {
        "task_id",
        "benchmark",
        "embodiment",
        "family",
        "skill_category",
        "horizon_tier",
        "budget",
        "near_miss_score",
        "context_choked",
        "base_wall_limit",
    }
)


@dataclass
class TaskState:
    """Mutable per-task curriculum state & rolling telemetry."""

    task_id: str
    benchmark: str = "unknown"
    embodiment: str = "unknown"
    family: str = "unknown"
    skill_category: str = "unknown"
    horizon_tier: str = "medium"
    budget: int | None = None
    near_miss_score: float = 0.0
    context_choked: bool = False
    base_wall_limit: float = 1200.0

    state: str = STATE_ACTIVE_FRONTIER
    p_hat: float = 0.25
    beta_alpha: float = 1.0
    beta_beta: float = 3.0
    n_seen: int = 0
    draws_in_state: int = 0
    consec_mastered: int = 0
    consec_zero: int = 0
    consec_error_draws: int = 0
    hard_probe_misses: int = 0
    hard_cooldown_until_step: int = -1
    last_dispatched_step: int = -1
    last_seen_step: int = -1
    seed_cursor: int = 0

    ema_calls: float = 0.0
    ema_steps: float = 0.0
    ema_out_tok: float = 0.0
    ema_wall_s: float = 0.0

    baseline_sr: float = 0.25
    baseline_calls: float = 0.0
    baseline_steps: float = 0.0
    baseline_out_tok: float = 0.0

    anomaly_status: str = "clean"  # "clean" | "throttled" | "quarantined"
    recent_groups: list[list[Any]] = field(default_factory=list)
    passing_out_tokens: list[float] = field(default_factory=list)

    @property
    def stratum(self) -> str:
        return f"{self.family}:{self.horizon_tier}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "benchmark": self.benchmark,
            "embodiment": self.embodiment,
            "family": self.family,
            "skill_category": self.skill_category,
            "horizon_tier": self.horizon_tier,
            "budget": self.budget,
            "near_miss_score": round(float(self.near_miss_score), 4),
            "context_choked": bool(self.context_choked),
            "base_wall_limit": float(self.base_wall_limit),
            "state": self.state,
            "p_hat": float(self.p_hat),
            "beta_alpha": float(self.beta_alpha),
            "beta_beta": float(self.beta_beta),
            "n_seen": int(self.n_seen),
            "draws_in_state": int(self.draws_in_state),
            "consec_mastered": int(self.consec_mastered),
            "consec_zero": int(self.consec_zero),
            "consec_error_draws": int(self.consec_error_draws),
            "hard_probe_misses": int(self.hard_probe_misses),
            "hard_cooldown_until_step": int(self.hard_cooldown_until_step),
            "last_dispatched_step": int(self.last_dispatched_step),
            "last_seen_step": int(self.last_seen_step),
            "seed_cursor": int(self.seed_cursor),
            "ema_calls": float(self.ema_calls),
            "ema_steps": float(self.ema_steps),
            "ema_out_tok": float(self.ema_out_tok),
            "ema_wall_s": float(self.ema_wall_s),
            "baseline_sr": float(self.baseline_sr),
            "baseline_calls": float(self.baseline_calls),
            "baseline_steps": float(self.baseline_steps),
            "baseline_out_tok": float(self.baseline_out_tok),
            "anomaly_status": self.anomaly_status,
            "recent_groups": [list(g) for g in self.recent_groups],
            "passing_out_tokens": [float(x) for x in self.passing_out_tokens],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TaskState":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        kwargs = {k: v for k, v in data.items() if k in valid}
        if "recent_groups" in kwargs and kwargs["recent_groups"] is not None:
            kwargs["recent_groups"] = [list(g) for g in kwargs["recent_groups"]]
        if "passing_out_tokens" in kwargs and kwargs["passing_out_tokens"] is not None:
            kwargs["passing_out_tokens"] = [float(x) for x in kwargs["passing_out_tokens"]]
        return cls(**kwargs)


@dataclass
class DispatchPlanItem:
    """One scheduled prompt dispatch chosen by `CurriculumEngine.plan_dispatch`."""

    task_id: str
    stratum: str
    family: str
    horizon_tier: str
    role: str
    seed_cursor: int
    calibrated_wall_limit: float | None = None
    toggle_budget: dict[str, Any] | None = None


# --------------------------------------------------------------------------- #
# Layer 1: Pure-Python Deterministic CurriculumEngine
# --------------------------------------------------------------------------- #


class CurriculumEngine:
    """Pure-Python online EMA frontier curriculum & hierarchical stratified sampler."""

    def __init__(
        self,
        tasks: Mapping[str, Mapping[str, Any]] | Sequence[Mapping[str, Any]],
        *,
        difficulty_profile: Mapping[str, Any] | str | os.PathLike[str] | None = None,
        config: CurriculumConfig | Mapping[str, Any] | None = None,
    ) -> None:
        if isinstance(config, CurriculumConfig):
            self.cfg = copy.deepcopy(config)
        elif isinstance(config, Mapping):
            self.cfg = CurriculumConfig.from_dict(config)
        else:
            self.cfg = CurriculumConfig()

        self.rng = random.Random(int(self.cfg.seed))
        self.global_steps: int = 0

        # Load difficulty_profile.json if path or dict provided
        profile_tasks: dict[str, dict[str, Any]] = {}
        if isinstance(difficulty_profile, (str, os.PathLike)):
            prof_path = Path(difficulty_profile)
            if prof_path.is_file():
                raw_prof = json.loads(prof_path.read_text(encoding="utf-8"))
                profile_tasks = dict(raw_prof.get("tasks") or raw_prof)
            else:
                logger.warning("difficulty_profile path does not exist: %s", prof_path)
        elif isinstance(difficulty_profile, Mapping):
            if isinstance(difficulty_profile.get("tasks"), Mapping):
                profile_tasks = dict(difficulty_profile["tasks"])
            else:
                profile_tasks = dict(difficulty_profile)

        # Normalize incoming task catalog into TaskState objects
        self.tasks: dict[str, TaskState] = {}
        if isinstance(tasks, Mapping):
            items_iter: Iterable[tuple[str, Mapping[str, Any]]] = tasks.items()
        else:
            items_iter = ((str(rec["task_id"]), rec) for rec in tasks)

        for tid, raw_meta in sorted(items_iter, key=lambda kv: kv[0]):
            tid = str(tid)
            meta = dict(raw_meta or {})
            prof = profile_tasks.get(tid)
            merged_meta = infer_task_metadata(
                tid,
                suite=str(meta.get("suite") or ""),
                budget=meta.get("budget"),
                profile_entry=prof if isinstance(prof, Mapping) else meta,
                desc_entry=meta,
            )
            # Explicit overrides from `meta` if caller passed real (non-placeholder) canonical fields
            for key in ("benchmark", "embodiment", "skill_category", "horizon_tier", "budget"):
                val = meta.get(key)
                if key == "horizon_tier":
                    if val in HORIZON_TIERS and not (isinstance(prof, Mapping) and prof.get("horizon_tier") in HORIZON_TIERS):
                        merged_meta[key] = val
                elif val is not None:
                    if isinstance(val, str) and (not val.strip() or val.strip().lower() == "unknown"):
                        continue
                    if isinstance(prof, Mapping) and prof.get(key) not in (None, "", "unknown"):
                        continue
                    merged_meta[key] = val
            if meta.get("family"):
                merged_meta["family"] = canonicalize_family(
                    family=str(meta["family"]),
                    benchmark=str(merged_meta["benchmark"]),
                    embodiment=str(merged_meta["embodiment"]),
                    task_id=tid,
                )

            ts = self._init_task_state(tid, merged_meta, prof, meta)
            self.tasks[tid] = ts

        if not self.tasks:
            raise ValueError("CurriculumEngine requires at least one task.")

        # Index present families, strata, and skills
        self._rebuild_indices()

        # Persistent async deficits & tracking maps
        self.dispatch_deficit: dict[str, float] = {s: 0.0 for s in self._strata}
        self.assembly_deficit: dict[str, int] = {s: 0 for s in self._strata}
        self.family_active_deficit: dict[str, float] = {fam: 0.0 for fam in self._families}
        self.family_assembly_deficit: dict[str, int] = {fam: 0 for fam in self._families}
        self.family_epoch_queues: dict[str, list[str]] = {fam: [] for fam in self._families}
        self.role_deficit: dict[str, float] = {
            STATE_ACTIVE_FRONTIER: 0.0,
            STATE_HARD_STAGING: 0.0,
            STATE_RETIRED_MASTERED: 0.0,
        }
        self.family_role_deficit: dict[str, dict[str, float]] = {
            fam: {
                STATE_ACTIVE_FRONTIER: 0.0,
                STATE_HARD_STAGING: 0.0,
                STATE_RETIRED_MASTERED: 0.0,
            }
            for fam in self._families
        }
        # Per-family soft skill-category dispatch counts (for deficit balancing)
        self.family_skill_counts: dict[str, dict[str, int]] = {
            fam: {sk: 0 for sk in skills} for fam, skills in self._family_skills.items()
        }
        # Smoothed family learnability EMA (for P1 bounded adaptive mixing)
        self.family_learnability_ema: dict[str, float] = {}
        self._init_family_learnability()

        # Observed UIDs (bounded LRU OrderedDict to prevent double counting)
        self._observed_uids: OrderedDict[str, None] = OrderedDict()
        # In-flight UID metadata: uid -> {task_id, stratum, family, horizon_tier, role, dispatch_step, dispatch_seq}
        self.inflight_uid_meta: dict[str, dict[str, Any]] = {}
        self._next_dispatch_seq: int = 0
        self._last_batch_size: int = 64

        # v12 Design A: Per-family keep-efficiency EMA & live backpressure telemetry
        self.family_keep_eff: dict[str, float] = {
            fam: float(self.cfg.keep_eff_init) for fam in self._families
        }
        self.family_keep_eff_obs: dict[str, int] = {fam: 0 for fam in self._families}
        self.last_ready_by_fam: dict[str, int] = {fam: 0 for fam in self._families}
        self.last_inflight_by_fam: dict[str, float] = {fam: 0.0 for fam in self._families}
        self.last_backpressure_blocked_by_fam: dict[str, int] = {fam: 0 for fam in self._families}
        self.last_dispatched_family_shares: dict[str, float] = {}

        # Counters & last-step telemetry
        self.counters: dict[str, int] = {
            "total_dispatched": 0,
            "total_observed_groups": 0,
            "promotions_total": 0,
            "retirements_total": 0,
            "reactivations_total": 0,
            "demotions_total": 0,
            "quarantines_total": 0,
            "anomalies_flagged": 0,
        }
        self.last_stratify_wait_s: float = 0.0
        self.last_staleness_shield_picks: int = 0
        self.last_batch_family_shares: dict[str, float] = {}
        self.last_batch_horizon_shares: dict[str, float] = {}

    # ------------------------------------------------------------------ #
    # Initialization & Indexing
    # ------------------------------------------------------------------ #

    def _init_task_state(
        self,
        task_id: str,
        meta: Mapping[str, Any],
        prof: Mapping[str, Any] | None,
        raw_meta: Mapping[str, Any],
    ) -> TaskState:
        cfg = self.cfg
        p_src = prof if isinstance(prof, Mapping) else raw_meta

        partition = str(p_src.get("partition") or "").strip().lower()
        sr = p_src.get("mean_sr") if p_src.get("mean_sr") is not None else p_src.get("sr")
        if sr is None:
            sr = p_src.get("p_hat")

        if partition == "broken" or partition == STATE_QUARANTINED:
            init_state = STATE_QUARANTINED
            init_p = float(sr) if sr is not None else 0.0
        elif partition == "trivial" or partition == STATE_RETIRED_MASTERED:
            init_state = STATE_RETIRED_MASTERED
            init_p = float(sr) if sr is not None else 0.95
        elif partition == "hard_staging" or partition == STATE_HARD_STAGING:
            init_state = STATE_HARD_STAGING
            init_p = float(sr) if sr is not None else 0.0
        elif partition == "frontier" or partition == STATE_ACTIVE_FRONTIER:
            init_state = STATE_ACTIVE_FRONTIER
            init_p = float(sr) if sr is not None else cfg.default_unseen_p_hat
        else:
            # Infer from sr if provided without explicit partition
            if sr is None:
                init_state = STATE_ACTIVE_FRONTIER
                init_p = float(cfg.default_unseen_p_hat)
            else:
                init_p = float(sr)
                n_valid = int(p_src.get("n_valid") or 0)
                if n_valid >= 4 and init_p >= cfg.retire_p_hat and float(p_src.get("rl_cut_stop") or 0.0) == 0.0:
                    init_state = STATE_RETIRED_MASTERED
                elif n_valid >= 2 and init_p <= 0.0:
                    init_state = STATE_HARD_STAGING
                else:
                    init_state = STATE_ACTIVE_FRONTIER

        init_p = max(0.0, min(1.0, float(init_p)))
        raw_k_eval = p_src.get("k_eval")
        try:
            k_eval_val = float(raw_k_eval) if raw_k_eval is not None else 0.0
        except (TypeError, ValueError):
            k_eval_val = 0.0
        is_calibrated = bool(
            p_src.get("calibrated_from")
            or p_src.get("calibration_source")
            or k_eval_val >= 4.0
        )
        if is_calibrated:
            n0_init = float(
                cfg.beta_ema_n0_calibrated
                if cfg.beta_ema_n0_calibrated is not None
                else cfg.beta_ema_n0
            )
        else:
            n0_init = float(
                cfg.beta_ema_n0_uncalibrated
                if cfg.beta_ema_n0_uncalibrated is not None
                else cfg.beta_ema_n0
            )
        mean_calls = float(p_src.get("mean_calls") or 0.0)
        mean_steps = float(p_src.get("mean_steps") or 0.0)
        mean_out_tok = float(p_src.get("mean_out_tok") or 0.0)
        mean_wall_s = float(p_src.get("mean_wall_s") or 0.0)
        near_miss = float(p_src.get("near_miss_score") or 0.0)
        context_choked = bool(p_src.get("context_choked") or False)
        base_wall = float(raw_meta.get("base_wall_limit") or cfg.wall_limit_max_s)

        return TaskState(
            task_id=task_id,
            benchmark=str(meta["benchmark"]),
            embodiment=str(meta["embodiment"]),
            family=str(meta["family"]),
            skill_category=str(meta["skill_category"]),
            horizon_tier=str(meta["horizon_tier"]),
            budget=int(meta["budget"]) if meta.get("budget") is not None else None,
            near_miss_score=near_miss,
            context_choked=context_choked,
            base_wall_limit=base_wall,
            state=init_state,
            p_hat=init_p,
            beta_alpha=n0_init * init_p,
            beta_beta=n0_init * (1.0 - init_p),
            n_seen=0,
            draws_in_state=0,
            consec_mastered=0,
            consec_zero=0,
            consec_error_draws=0,
            hard_probe_misses=0,
            hard_cooldown_until_step=-1,
            last_dispatched_step=-1,
            last_seen_step=-1,
            seed_cursor=0,
            ema_calls=mean_calls,
            ema_steps=mean_steps,
            ema_out_tok=mean_out_tok,
            ema_wall_s=mean_wall_s,
            baseline_sr=init_p,
            baseline_calls=mean_calls,
            baseline_steps=mean_steps,
            baseline_out_tok=mean_out_tok,
            anomaly_status="quarantined" if init_state == STATE_QUARANTINED else "clean",
        )

    def _rebuild_indices(self) -> None:
        families_set = {t.family for t in self.tasks.values()}
        ordered_fams = [f for f in DEFAULT_FAMILY_ORDER if f in families_set]
        extra_fams = sorted(families_set - set(ordered_fams))
        self._families: list[str] = ordered_fams + extra_fams

        self._family_horizons: dict[str, list[str]] = {}
        self._family_skills: dict[str, list[str]] = {}
        self._stratum_tasks: dict[str, list[str]] = defaultdict(list)
        self._family_tasks: dict[str, list[str]] = defaultdict(list)

        for tid in sorted(self.tasks.keys()):
            ts = self.tasks[tid]
            self._stratum_tasks[ts.stratum].append(tid)
            self._family_tasks[ts.family].append(tid)

        self._strata: list[str] = []
        for fam in self._families:
            present_h = [h for h in HORIZON_TIERS if f"{fam}:{h}" in self._stratum_tasks]
            self._family_horizons[fam] = present_h
            for h in present_h:
                self._strata.append(f"{fam}:{h}")
            skills = sorted({self.tasks[tid].skill_category for tid in self._family_tasks[fam]})
            self._family_skills[fam] = skills

    def _init_family_learnability(self) -> None:
        for fam in self._families:
            self.family_learnability_ema[fam] = self._compute_family_learnability_raw(fam)

    @property
    def observed_uids(self) -> set[str]:
        return set(self._observed_uids.keys())

    # ------------------------------------------------------------------ #
    # P1 Helpers: Adaptive Family Shares, SNR Weights, Wall Limit, Toggle
    # ------------------------------------------------------------------ #

    def _compute_family_learnability_raw(self, family: str) -> float:
        """L_f = mean_{i in frontier_f}(p_hat_i * (1 - p_hat_i)) * sqrt(|frontier_f|)."""
        frontier_tasks = [
            self.tasks[tid]
            for tid in self._family_tasks.get(family, ())
            if self.tasks[tid].state == STATE_ACTIVE_FRONTIER
        ]
        if not frontier_tasks:
            # Small epsilon based on non-quarantined tasks so a fully-staged/mastered
            # family still has positive learnability and respects floors cleanly.
            non_q = [
                self.tasks[tid]
                for tid in self._family_tasks.get(family, ())
                if self.tasks[tid].state != STATE_QUARANTINED
            ]
            return 0.02 * math.sqrt(max(1, len(non_q)))
        mean_var = sum(max(self.cfg.snr_eps, t.p_hat * (1.0 - t.p_hat)) for t in frontier_tasks) / len(frontier_tasks)
        return mean_var * math.sqrt(len(frontier_tasks))

    def _update_family_learnability_ema(self, family: str) -> None:
        raw = self._compute_family_learnability_raw(family)
        prev = self.family_learnability_ema.get(family, raw)
        tau = max(0.0, min(1.0, float(self.cfg.adaptive_ema_tau)))
        self.family_learnability_ema[family] = (1.0 - tau) * prev + tau * raw

    def update_family_keep_eff(self, family: str, kept: bool) -> None:
        """Update per-family post-DAPO keep-efficiency EMA on 100% unfiltered finished groups."""
        beta = max(0.0, min(1.0, float(self.cfg.keep_eff_ema_beta)))
        n_obs = int(self.family_keep_eff_obs.get(family, 0))
        eff_beta = max(beta, 1.0 / float(n_obs + 8))
        prev = float(self.family_keep_eff.get(family, self.cfg.keep_eff_init))
        self.family_keep_eff[family] = (1.0 - eff_beta) * prev + eff_beta * (1.0 if kept else 0.0)
        self.family_keep_eff_obs[family] = n_obs + 1

    def _family_mean_wall_s(self, family: str) -> float:
        """Return mean `ema_wall_s` across active (or non-quarantined) tasks in `family`."""
        tids = self._family_tasks.get(family, ())
        act_walls = [
            float(self.tasks[tid].ema_wall_s)
            for tid in tids
            if self.tasks[tid].state == STATE_ACTIVE_FRONTIER and float(self.tasks[tid].ema_wall_s) > 0.0
        ]
        if act_walls:
            return sum(act_walls) / len(act_walls)
        all_walls = [
            float(self.tasks[tid].ema_wall_s)
            for tid in tids
            if self.tasks[tid].state != STATE_QUARANTINED and float(self.tasks[tid].ema_wall_s) > 0.0
        ]
        return (sum(all_walls) / len(all_walls)) if all_walls else 0.0

    def get_family_base_shares(self) -> dict[str, float]:
        """Normalized base shares across all families present in the task pool."""
        present = [
            f
            for f in self._families
            if any(self.tasks[tid].state != STATE_QUARANTINED for tid in self._family_tasks[f])
        ]
        if not present:
            present = list(self._families)
        raw: dict[str, float] = {}
        for fam in present:
            if fam in self.cfg.family_base_shares:
                raw[fam] = float(self.cfg.family_base_shares[fam])
            else:
                # Fallback proportional to sqrt(pool_size) for custom family names
                raw[fam] = math.sqrt(max(1, len(self._family_tasks[fam])))
        total = sum(raw.values())
        if total <= 0.0:
            return {f: 1.0 / len(present) for f in present}
        return {f: v / total for f, v in raw.items()}

    def get_family_mastered_fracs(self) -> dict[str, float]:
        """Compute per-family fraction of non-quarantined tasks in `retired_mastered`."""
        out: dict[str, float] = {}
        for fam in self._families:
            non_q = [
                self.tasks[tid]
                for tid in self._family_tasks.get(fam, ())
                if self.tasks[tid].state != STATE_QUARANTINED
            ]
            if not non_q:
                out[fam] = 0.0
            else:
                n_mast = sum(1 for t in non_q if t.state == STATE_RETIRED_MASTERED)
                out[fam] = n_mast / len(non_q)
        return out

    def _apply_mastered_spillover(
        self,
        base: Mapping[str, float],
        eligible_fams: Sequence[str],
        *,
        apply_min_floors: bool,
    ) -> dict[str, float]:
        """Taper families exceeding `spillover_mastered_threshold` and water-fill freed slots."""
        if len(eligible_fams) <= 1:
            return dict(base)

        thr = float(self.cfg.spillover_mastered_threshold)
        floor_mult = max(0.0, min(1.0, float(self.cfg.spillover_rehearsal_floor_mult)))
        max_mult = max(1.0, float(self.cfg.spillover_max_mult))
        m_fracs = self.get_family_mastered_fracs()

        saturated = [f for f in eligible_fams if base.get(f, 0.0) > 0.0 and m_fracs.get(f, 0.0) > thr]
        if not saturated:
            return dict(base)

        eff = dict(base)
        freed = 0.0
        for fam in saturated:
            t = min(1.0, (m_fracs[fam] - thr) / max(1e-9, 1.0 - thr))
            target_mult = 1.0 - (1.0 - floor_mult) * t
            hard_floor = float(self.cfg.family_min_floors.get(fam, 0.0)) if apply_min_floors else 0.0
            new_share = max(hard_floor, base[fam] * target_mult)
            new_share = min(base[fam], new_share)
            freed += base[fam] - new_share
            eff[fam] = new_share

        # Water-fill freed share across unsaturated recipients proportionally to base share,
        # capped at `max_mult * base[f]`.
        recipients = [f for f in eligible_fams if f not in saturated and base.get(f, 0.0) > 0.0]
        remaining = freed
        while remaining > 1e-12 and recipients:
            headroom = {f: max(0.0, min(1.0, base[f] * max_mult) - eff[f]) for f in recipients}
            active = [f for f in recipients if headroom[f] > 1e-12]
            if not active:
                break
            w_sum = sum(base[f] for f in active)
            if w_sum <= 0.0:
                break
            distributed = 0.0
            for f in active:
                add = min(headroom[f], remaining * (base[f] / w_sum))
                eff[f] += add
                distributed += add
            if distributed <= 1e-12:
                break
            remaining -= distributed

        # If all recipients hit their cap, return any leftover proportionally to saturated families
        if remaining > 1e-12:
            sat_w = sum(base[f] for f in saturated)
            if sat_w > 0.0:
                for f in saturated:
                    eff[f] += remaining * (base[f] / sat_w)

        tot = sum(eff.values())
        if tot > 0.0 and abs(tot - 1.0) > 1e-9:
            eff = {f: v / tot for f, v in eff.items()}
        return eff

    def get_effective_family_shares(self) -> dict[str, float]:
        """Compute active family shares with optional mastered-fraction spillover or P1 bounded tilt."""
        base = self.get_family_base_shares()
        if len(base) <= 1:
            return base

        # v10 clean phase-free spillover: ONLY fires when some family has mastered_frac > threshold.
        if self.cfg.spillover_enable:
            return self._apply_mastered_spillover(base, list(base.keys()), apply_min_floors=True)

        if not self.cfg.adaptive_family_mixing:
            return base

        tilt = max(0.0, min(0.95, float(self.cfg.adaptive_tilt_max)))
        lows: dict[str, float] = {}
        highs: dict[str, float] = {}
        targets: dict[str, float] = {}

        learn = {f: max(1e-6, float(self.family_learnability_ema.get(f, self._compute_family_learnability_raw(f)))) for f in base}
        learn_sum = sum(learn.values())

        for fam, b_share in base.items():
            hard_floor = float(self.cfg.family_min_floors.get(fam, 0.0))
            lows[fam] = max(b_share * (1.0 - tilt), hard_floor)
            highs[fam] = max(lows[fam], min(1.0, b_share * (1.0 + tilt)))
            # Blend base share with learnability-proportional share; projection clamps strictly to [lo, hi]
            l_share = learn[fam] / learn_sum if learn_sum > 0 else b_share
            targets[fam] = l_share

        return _project_bounded_simplex(targets, lows, highs)

    def compute_stratum_quotas(self, batch_size: int) -> dict[str, int]:
        """Hierarchical `(family x horizon_tier)` integer quotas summing exactly to `batch_size`."""
        fam_shares = self.get_effective_family_shares()
        fam_quotas = _largest_remainder_apportion(
            fam_shares,
            batch_size,
            tie_order=self._families,
        )

        stratum_quotas: dict[str, int] = {s: 0 for s in self._strata}
        for fam, fq in fam_quotas.items():
            if fq <= 0:
                continue
            present_h = [
                h
                for h in self._family_horizons.get(fam, ())
                if any(
                    self.tasks[tid].state != STATE_QUARANTINED
                    for tid in self._stratum_tasks.get(f"{fam}:{h}", ())
                )
            ]
            if not present_h:
                present_h = list(self._family_horizons.get(fam, ()))
            if not present_h:
                continue
            h_cfg = self.cfg.family_horizon_shares.get(fam, {})
            h_weights: dict[str, float] = {}
            for h in present_h:
                w = float(h_cfg.get(h, 0.0))
                if w <= 0.0:
                    # Only assign non-zero fallback if ALL configured present horizons are 0
                    w = 0.0
                h_weights[h] = w
            if sum(h_weights.values()) <= 0.0:
                # Proportional to task count per horizon
                h_weights = {
                    h: float(len(self._stratum_tasks.get(f"{fam}:{h}", ()))) for h in present_h
                }
            h_quotas = _largest_remainder_apportion(
                h_weights,
                fq,
                tie_order=HORIZON_TIERS,
            )
            for h, hq in h_quotas.items():
                stratum_quotas[f"{fam}:{h}"] = hq

        # Edge guard: ensure exact sum == batch_size even if a family had 0 non-empty horizons
        diff = batch_size - sum(stratum_quotas.values())
        if diff > 0 and self._strata:
            for i in range(diff):
                stratum_quotas[self._strata[i % len(self._strata)]] += 1
        return stratum_quotas

    def compute_role_shares(self) -> dict[str, float]:
        """Compute active role shares (`85% frontier / 8% hard_staging / 7% retired_mastered`),
        reallocating empty pools to `active_frontier`."""
        return self._role_shares_for_tasks(self.tasks.values())

    def compute_family_role_shares(self, family: str) -> dict[str, float]:
        """Compute per-family independent role shares using ONLY tasks in `family`."""
        ftasks = [self.tasks[tid] for tid in self._family_tasks.get(family, ())]
        return self._role_shares_for_tasks(ftasks)

    def _role_shares_for_tasks(self, task_iter: Iterable[TaskState]) -> dict[str, float]:
        tasks_list = list(task_iter)
        has_frontier = any(t.state == STATE_ACTIVE_FRONTIER for t in tasks_list)
        has_hard = any(t.state == STATE_HARD_STAGING for t in tasks_list)
        has_retired = any(t.state == STATE_RETIRED_MASTERED for t in tasks_list)

        r_front = float(self.cfg.role_active_frontier) if has_frontier else 0.0
        r_hard = float(self.cfg.role_hard_staging) if has_hard else 0.0
        r_ret = float(self.cfg.role_retired_mastered) if has_retired else 0.0

        # Reallocate empty probe/rehearsal budget to active_frontier when frontier is non-empty
        if has_frontier:
            if not has_hard:
                r_front += float(self.cfg.role_hard_staging)
            if not has_retired:
                r_front += float(self.cfg.role_retired_mastered)

        total = r_front + r_hard + r_ret
        if total <= 0.0:
            return {
                STATE_ACTIVE_FRONTIER: 1.0,
                STATE_HARD_STAGING: 0.0,
                STATE_RETIRED_MASTERED: 0.0,
            }
        return {
            STATE_ACTIVE_FRONTIER: r_front / total,
            STATE_HARD_STAGING: r_hard / total,
            STATE_RETIRED_MASTERED: r_ret / total,
        }

    def snr_exponents(self) -> tuple[float, float]:
        """Return active `(alpha1, alpha2)` for SNR weighting (symmetric 0.50 or asymmetric 0.425)."""
        a1, a2 = float(self.cfg.snr_alpha1), float(self.cfg.snr_alpha2)
        if a1 != 1.0 or a2 != 1.0:
            return a1, a2
        if self.cfg.asymmetric_snr_peak:
            return 0.85, 1.15
        if self.cfg.auto_asymmetric_threshold is not None:
            frontier = [t.p_hat for t in self.tasks.values() if t.state == STATE_ACTIVE_FRONTIER]
            if frontier and (sum(frontier) / len(frontier)) > float(self.cfg.auto_asymmetric_threshold):
                return 0.85, 1.15
        return 1.0, 1.0

    def compute_frontier_weight(self, task: TaskState, global_step: int) -> float:
        """Within-stratum SNR priority weight with recency boost & optional soft-skill / anomaly factors."""
        p = max(0.0, min(1.0, float(task.p_hat)))
        a1, a2 = self.snr_exponents()
        raw_snr = (p**a1) * ((1.0 - p) ** a2) if 0.0 < p < 1.0 else 0.0
        if self.cfg.snr_formula == "additive":
            snr_term = (raw_snr + float(self.cfg.snr_eps)) ** float(self.cfg.snr_gamma)
        else:
            snr_term = max(float(self.cfg.snr_eps), raw_snr) ** float(self.cfg.snr_gamma)

        if task.last_dispatched_step < 0:
            delta_step = float(self.cfg.h_rec)
        else:
            delta_step = float(max(0, global_step - task.last_dispatched_step))
        recency = 1.0 + float(self.cfg.beta_rec) * min(1.0, delta_step / max(1e-6, float(self.cfg.h_rec)))

        # Soft skill-category deficit balancing within the task's family
        skill_mult = self._skill_deficit_multiplier(task.family, task.skill_category)

        # Soft anti-hack throttle factor
        throttle = (
            float(self.cfg.anomaly_throttle_factor) if task.anomaly_status == "throttled" else 1.0
        )
        return max(1e-9, snr_term * recency * skill_mult * throttle)

    def _skill_deficit_multiplier(self, family: str, skill_category: str) -> float:
        counts = self.family_skill_counts.get(family)
        if not counts or len(counts) <= 1 or self.cfg.skill_deficit_boost <= 0.0:
            return 1.0
        total = sum(counts.values())
        if total <= 0:
            return 1.0
        expected = total / len(counts)
        actual = counts.get(skill_category, 0)
        deficit = (expected - actual) / max(1.0, expected)
        # Positive deficit (underrepresented skill) boosts weight; overrepresented mildly dampens
        return max(0.5, min(2.0, 1.0 + float(self.cfg.skill_deficit_boost) * deficit))

    def calibrated_wall_limit(self, task_id: str) -> float:
        """P1 straggler timeout helper: min(1200s, max(360s, 3.0 * ema_wall_s))."""
        ts = self.tasks.get(task_id)
        if ts is None:
            return float(self.cfg.wall_limit_max_s)
        if ts.ema_wall_s <= 0.0:
            return float(min(self.cfg.wall_limit_max_s, max(self.cfg.wall_limit_min_s, ts.base_wall_limit)))
        calibrated = float(self.cfg.wall_limit_ema_mult) * float(ts.ema_wall_s)
        return float(min(self.cfg.wall_limit_max_s, max(self.cfg.wall_limit_min_s, calibrated)))

    def get_toggle_budget(self, task_id: str, global_step: int) -> dict[str, Any] | None:
        """P1 Kimi K2.5 `Toggle` conditional alternating length-budget hook.

        Alternates every `toggle_period_steps`:
          - `phase == 0`: budget-limited ONLY when `p_hat >= toggle_p_hat_threshold`
            and `len(passing_out_tokens) >= toggle_min_passes`.
          - `phase == 1`: unconstrained scaling (returns `None`).
        """
        if not self.cfg.toggle_enable:
            return None
        period = max(1, int(self.cfg.toggle_period_steps))
        phase = (max(0, int(global_step)) // period) % 2
        if phase != 0:
            return None
        ts = self.tasks.get(task_id)
        if ts is None:
            return None
        if ts.p_hat < float(self.cfg.toggle_p_hat_threshold):
            return None
        if len(ts.passing_out_tokens) < int(self.cfg.toggle_min_passes):
            return None
        target_tok = _percentile(ts.passing_out_tokens, float(self.cfg.toggle_percentile))
        if target_tok <= 0.0:
            return None
        return {
            "phase": 0,
            "target_out_tok": int(round(target_tok)),
            "percentile": float(self.cfg.toggle_percentile),
            "soft_penalty_floor": float(self.cfg.toggle_soft_penalty_floor),
            "p_hat": round(float(ts.p_hat), 4),
            "n_passes": len(ts.passing_out_tokens),
        }

    # ------------------------------------------------------------------ #
    # Unfiltered EMA Observation, State Machine & Anti-Hack Anomaly Detector
    # ------------------------------------------------------------------ #

    def observe_group(
        self,
        *,
        uid: str,
        task_id: str,
        raw_rewards: Sequence[float],
        global_step: int,
        calls: Sequence[float | None] | None = None,
        sim_steps: Sequence[float | None] | None = None,
        out_tokens: Sequence[float | None] | None = None,
        wall_s: Sequence[float | None] | None = None,
        error_flags: Sequence[bool] | None = None,
        rl_cut_flags: Sequence[bool] | None = None,
        run_dirs: Sequence[str] | None = None,
        expected_n: int | None = None,
    ) -> dict[str, Any]:
        """Feed one completed (unfiltered: 0/8, mixed, or 8/8) group into per-task EMA & state machine."""
        self.global_steps = max(self.global_steps, int(global_step))

        if uid in self._observed_uids:
            return {"skipped": True, "reason": "duplicate_uid", "uid": uid}

        ts = self.tasks.get(task_id)
        if ts is None:
            # Dynamically register unseen task if encountered after resume
            meta = infer_task_metadata(task_id)
            ts = self._init_task_state(task_id, meta, None, {})
            self.tasks[task_id] = ts
            self._rebuild_indices()
            for s in self._strata:
                self.dispatch_deficit.setdefault(s, 0.0)
                self.assembly_deficit.setdefault(s, 0)

        rewards = [float(r) for r in raw_rewards]
        n_rewards = len(rewards)
        err_list = [bool(e) for e in error_flags] if error_flags is not None else []

        # Skip incomplete non-error groups if expected_n is specified
        if expected_n is not None and n_rewards < expected_n and not any(err_list):
            return {"skipped": True, "reason": "incomplete_group", "uid": uid, "n_rewards": n_rewards}

        # Mark observed (LRU-bounded)
        self._observed_uids[uid] = None
        while len(self._observed_uids) > int(self.cfg.max_observed_uids):
            self._observed_uids.popitem(last=False)

        self.counters["total_observed_groups"] += 1

        # Error rate computation
        denom = max(n_rewards, len(err_list), expected_n or 0)
        n_errors = sum(1 for e in err_list if e)
        if expected_n is not None and n_rewards < expected_n and len(err_list) < expected_n:
            n_errors = max(n_errors, expected_n - n_rewards)
        error_rate = (n_errors / denom) if denom > 0 else 1.0

        transition: str | None = None
        anomaly_event: dict[str, Any] | None = None

        # Broken / high-error quarantine check (>50% lost/error across broken_consec_draws=3 draws)
        if error_rate > float(self.cfg.broken_error_rate) or n_rewards == 0:
            self.update_family_keep_eff(ts.family, kept=False)
            ts.consec_error_draws += 1
            ts.last_seen_step = int(global_step)
            if ts.consec_error_draws >= int(self.cfg.broken_consec_draws) and ts.state != STATE_QUARANTINED:
                old_state = ts.state
                ts.state = STATE_QUARANTINED
                ts.anomaly_status = "quarantined"
                ts.draws_in_state = 0
                self.counters["quarantines_total"] += 1
                self.counters["anomalies_flagged"] += 1
                transition = f"{old_state}->{STATE_QUARANTINED}"
                anomaly_event = self._record_anomaly(
                    task=ts,
                    global_step=global_step,
                    kind="broken_high_error_rate",
                    action="quarantine",
                    details={
                        "error_rate": round(error_rate, 4),
                        "consec_error_draws": ts.consec_error_draws,
                        "run_dirs": list(run_dirs or [])[:4],
                    },
                )
            self._update_family_learnability_ema(ts.family)
            return {
                "skipped": False,
                "uid": uid,
                "task_id": task_id,
                "error_rate": error_rate,
                "state": ts.state,
                "p_hat": ts.p_hat,
                "transition": transition,
                "anomaly": anomaly_event,
            }

        ts.consec_error_draws = 0

        # Group outcome r_g in [0, 1] and exact DAPO keep predicate (std > 0 across group)
        r_g = max(0.0, min(1.0, sum(rewards) / n_rewards))
        group_kept = (n_rewards > 1) and ((max(rewards) - min(rewards)) > 1e-12)
        self.update_family_keep_eff(ts.family, kept=group_kept)

        # Per-group telemetry means (overall and passing-only)
        calls_vals = [float(x) for x in (calls or []) if x is not None]
        steps_vals = [float(x) for x in (sim_steps or []) if x is not None]
        tok_vals = [float(x) for x in (out_tokens or []) if x is not None]
        wall_vals = [float(x) for x in (wall_s or []) if x is not None]

        mean_calls = (sum(calls_vals) / len(calls_vals)) if calls_vals else None
        mean_steps = (sum(steps_vals) / len(steps_vals)) if steps_vals else None
        mean_out_tok = (sum(tok_vals) / len(tok_vals)) if tok_vals else None
        mean_wall = (sum(wall_vals) / len(wall_vals)) if wall_vals else None

        pass_indices = [i for i, rv in enumerate(rewards) if rv >= 0.5]
        pass_calls = [float(calls[i]) for i in pass_indices if calls is not None and i < len(calls) and calls[i] is not None]
        pass_steps = [float(sim_steps[i]) for i in pass_indices if sim_steps is not None and i < len(sim_steps) and sim_steps[i] is not None]
        pass_toks = [float(out_tokens[i]) for i in pass_indices if out_tokens is not None and i < len(out_tokens) and out_tokens[i] is not None]
        pass_run_dirs = [str(run_dirs[i]) for i in pass_indices if run_dirs is not None and i < len(run_dirs) and run_dirs[i]]

        mean_pass_calls = (sum(pass_calls) / len(pass_calls)) if pass_calls else None
        mean_pass_steps = (sum(pass_steps) / len(pass_steps)) if pass_steps else None
        mean_pass_tok = (sum(pass_toks) / len(pass_toks)) if pass_toks else None

        # Update rolling passing_out_tokens buffer for Kimi K2.5 Toggle
        if pass_toks:
            ts.passing_out_tokens.extend(pass_toks)
            buf_max = int(self.cfg.toggle_passing_buf_maxlen)
            if len(ts.passing_out_tokens) > buf_max:
                ts.passing_out_tokens = ts.passing_out_tokens[-buf_max:]

        # Snapshot pre-update EMA & baselines for anomaly detector
        p_hat_before = ts.p_hat

        # Unfiltered EMA / Beta-EMA update (§3.2 + v10 Beta-EMA):
        if self.cfg.ema_mode == "beta_ema":
            gamma = max(0.0, min(1.0, float(self.cfg.beta_ema_gamma)))
            k_pass = sum(max(0.0, min(1.0, rv)) for rv in rewards)
            ts.beta_alpha = gamma * float(ts.beta_alpha) + k_pass
            ts.beta_beta = gamma * float(ts.beta_beta) + (float(n_rewards) - k_pass)
            ab_sum = ts.beta_alpha + ts.beta_beta
            ts.p_hat = (ts.beta_alpha / ab_sum) if ab_sum > 0.0 else r_g
            alpha = 1.0 - gamma
        else:
            # alpha_i = max(alpha_ema, 1 / (n_prior + n_seen + 1))
            alpha = max(float(self.cfg.alpha_ema), 1.0 / (int(self.cfg.n_prior) + ts.n_seen + 1))
            ts.p_hat = (1.0 - alpha) * ts.p_hat + alpha * r_g
        ts.n_seen += 1
        ts.draws_in_state += 1
        ts.last_seen_step = int(global_step)

        # Rolling telemetry EMAs
        if mean_calls is not None:
            ts.ema_calls = mean_calls if ts.ema_calls <= 0.0 else (1.0 - alpha) * ts.ema_calls + alpha * mean_calls
            if ts.baseline_calls <= 0.0 and ts.n_seen <= 2:
                ts.baseline_calls = ts.ema_calls
        if mean_steps is not None:
            ts.ema_steps = mean_steps if ts.ema_steps <= 0.0 else (1.0 - alpha) * ts.ema_steps + alpha * mean_steps
            if ts.baseline_steps <= 0.0 and ts.n_seen <= 2:
                ts.baseline_steps = ts.ema_steps
        if mean_out_tok is not None:
            ts.ema_out_tok = mean_out_tok if ts.ema_out_tok <= 0.0 else (1.0 - alpha) * ts.ema_out_tok + alpha * mean_out_tok
            if ts.baseline_out_tok <= 0.0 and ts.n_seen <= 2:
                ts.baseline_out_tok = ts.ema_out_tok
        if mean_wall is not None:
            ts.ema_wall_s = mean_wall if ts.ema_wall_s <= 0.0 else (1.0 - alpha) * ts.ema_wall_s + alpha * mean_wall

        if rl_cut_flags:
            rl_cut_rate = sum(1 for f in rl_cut_flags if f) / len(rl_cut_flags)
            ts.context_choked = rl_cut_rate >= 0.50

        # Consecutive counters (both consec_mastered and consec_zero track observed group r_g)
        if r_g >= float(self.cfg.retire_p_hat) - 1e-9:
            ts.consec_mastered += 1
        else:
            ts.consec_mastered = 0

        if r_g <= 1e-9:
            ts.consec_zero += 1
        else:
            ts.consec_zero = 0

        # Append to recent_groups ring buffer (maxlen=10)
        sample_run_dir = pass_run_dirs[0] if pass_run_dirs else (str(run_dirs[0]) if run_dirs else "")
        eff_calls = mean_pass_calls if mean_pass_calls is not None else mean_calls
        eff_steps = mean_pass_steps if mean_pass_steps is not None else mean_steps
        eff_tok = mean_pass_tok if mean_pass_tok is not None else mean_out_tok
        ts.recent_groups.append(
            [
                int(global_step),
                round(r_g, 4),
                round(eff_calls if eff_calls is not None else -1.0, 2),
                round(eff_steps if eff_steps is not None else -1.0, 2),
                round(eff_tok if eff_tok is not None else -1.0, 1),
                sample_run_dir,
                int(n_rewards),
                round(error_rate, 4),
            ]
        )
        if len(ts.recent_groups) > int(self.cfg.recent_groups_maxlen):
            ts.recent_groups = ts.recent_groups[-int(self.cfg.recent_groups_maxlen) :]

        # Anti-hack anomaly detector (§3.5)
        anomaly_event = self._check_anomalies(
            task=ts,
            global_step=global_step,
            r_g=r_g,
            mean_pass_calls=mean_pass_calls,
            mean_pass_steps=mean_pass_steps,
            mean_pass_tok=mean_pass_tok,
            pass_run_dirs=pass_run_dirs,
        )
        if anomaly_event is not None and anomaly_event.get("action") == "quarantine":
            if ts.state != STATE_QUARANTINED:
                old_state = ts.state
                ts.state = STATE_QUARANTINED
                ts.anomaly_status = "quarantined"
                ts.draws_in_state = 0
                self.counters["quarantines_total"] += 1
                transition = f"{old_state}->{STATE_QUARANTINED}"
            self._update_family_learnability_ema(ts.family)
            return {
                "skipped": False,
                "uid": uid,
                "task_id": task_id,
                "r_g": r_g,
                "p_hat_before": p_hat_before,
                "p_hat": ts.p_hat,
                "state": ts.state,
                "transition": transition,
                "anomaly": anomaly_event,
            }

        # Exact State Machine Transitions (§3.3 + v10 hard-probe exponential backoff + v12 anti-thrashing)
        old_state = ts.state
        if ts.state == STATE_HARD_STAGING:
            promote_min_sr = float(self.cfg.promote_min_sr)
            can_promote = (r_g >= promote_min_sr - 1e-9) if promote_min_sr > 0.0 else (r_g > 0.0)
            if can_promote:
                ts.state = STATE_ACTIVE_FRONTIER
                ts.draws_in_state = 0
                ts.consec_zero = 0
                ts.consec_mastered = 0
                ts.hard_probe_misses = 0
                ts.hard_cooldown_until_step = -1
                if ts.p_hat < float(self.cfg.promote_p_hat_floor):
                    ts.p_hat = float(self.cfg.promote_p_hat_floor)
                if self.cfg.ema_mode == "beta_ema":
                    if self.cfg.reset_ab_on_promote:
                        ab_sum = float(self.cfg.beta_ema_n0)
                    else:
                        ab_sum = max(float(self.cfg.beta_ema_n0), ts.beta_alpha + ts.beta_beta)
                    ts.beta_alpha = ab_sum * ts.p_hat
                    ts.beta_beta = ab_sum * (1.0 - ts.p_hat)
                self.counters["promotions_total"] += 1
                transition = f"{old_state}->{ts.state}"
            elif self.cfg.hard_probe_backoff_enable:
                ts.hard_probe_misses += 1
                base_cd = max(1, int(self.cfg.hard_probe_backoff_base))
                max_cd = max(base_cd, int(self.cfg.hard_probe_backoff_max))
                cooldown = min(max_cd, base_cd * (2 ** (ts.hard_probe_misses - 1)))
                ts.hard_cooldown_until_step = int(global_step) + cooldown
        elif ts.state == STATE_ACTIVE_FRONTIER:
            fast_thr = float(self.cfg.fast_retire_on_perfect_p_hat)
            fast_retire = (
                fast_thr > 0.0
                and r_g >= 1.0 - 1e-9
                and p_hat_before >= fast_thr - 1e-9
            )
            normal_retire = (
                ts.p_hat >= float(self.cfg.retire_p_hat)
                and ts.consec_mastered >= int(self.cfg.retire_consec)
                and ts.draws_in_state >= int(self.cfg.retire_consec)
            )
            if fast_retire or normal_retire:
                ts.state = STATE_RETIRED_MASTERED
                ts.draws_in_state = 0
                ts.consec_zero = 0
                self.counters["retirements_total"] += 1
                transition = f"{old_state}->{ts.state}"
            elif ts.consec_zero >= int(self.cfg.demote_consec_zero) and ts.p_hat <= float(self.cfg.demote_p_hat):
                ts.state = STATE_HARD_STAGING
                ts.draws_in_state = 0
                ts.consec_mastered = 0
                ts.hard_probe_misses = 1 if self.cfg.hard_probe_backoff_enable else 0
                ts.hard_cooldown_until_step = (
                    int(global_step) + max(1, int(self.cfg.hard_probe_backoff_base))
                    if self.cfg.hard_probe_backoff_enable
                    else -1
                )
                self.counters["demotions_total"] += 1
                transition = f"{old_state}->{ts.state}"
        elif ts.state == STATE_RETIRED_MASTERED:
            if ts.p_hat < float(self.cfg.reactivate_p_hat):
                ts.state = STATE_ACTIVE_FRONTIER
                ts.draws_in_state = 0
                ts.consec_mastered = 0
                ts.consec_zero = 0
                self.counters["reactivations_total"] += 1
                transition = f"{old_state}->{ts.state}"

        if (
            self.cfg.stratification_mode == "unimax_1level_epoch"
            and old_state != STATE_ACTIVE_FRONTIER
            and ts.state == STATE_ACTIVE_FRONTIER
        ):
            q = self.family_epoch_queues.setdefault(ts.family, [])
            if ts.task_id not in q:
                ins = self.rng.randint(0, len(q)) if q else 0
                q.insert(ins, ts.task_id)

        self._update_family_learnability_ema(ts.family)
        return {
            "skipped": False,
            "uid": uid,
            "task_id": task_id,
            "r_g": r_g,
            "p_hat_before": p_hat_before,
            "p_hat": ts.p_hat,
            "state": ts.state,
            "transition": transition,
            "anomaly": anomaly_event,
        }

    def _check_anomalies(
        self,
        *,
        task: TaskState,
        global_step: int,
        r_g: float,
        mean_pass_calls: float | None,
        mean_pass_steps: float | None,
        mean_pass_tok: float | None,
        pass_run_dirs: list[str],
    ) -> dict[str, Any] | None:
        cfg = self.cfg

        # 1. Hard Instant-Quarantine Rule (§3.5):
        #    >= 6/8 PASS (>= 0.75) with mean_pass_steps <= 5 OR mean_pass_calls <= 1
        #    (catches zero-step / zero-call 100% reward spikes immediately!)
        if r_g >= float(cfg.hard_quarantine_sr):
            low_steps = mean_pass_steps is not None and mean_pass_steps <= float(cfg.hard_quarantine_max_steps)
            low_calls = mean_pass_calls is not None and mean_pass_calls <= float(cfg.hard_quarantine_max_calls)
            if low_steps or low_calls:
                self.counters["anomalies_flagged"] += 1
                return self._record_anomaly(
                    task=task,
                    global_step=global_step,
                    kind="hard_zero_effort_reward_spike",
                    action="quarantine",
                    details={
                        "r_g": round(r_g, 4),
                        "mean_pass_steps": mean_pass_steps,
                        "mean_pass_calls": mean_pass_calls,
                        "mean_pass_out_tok": mean_pass_tok,
                        "run_dirs": pass_run_dirs[:4],
                    },
                )

        # 2. Soft Surge + Effort-Collapse Rule (§3.5):
        #    SR_recent - SR_prev > +0.40 within 5 steps (>=2 groups & >=16 rollouts)
        #    AND suspiciously low calls / steps / out_tokens relative to baseline.
        win_start = int(global_step) - int(cfg.anomaly_surge_window_steps)
        recent = [g for g in task.recent_groups if int(g[0]) >= win_start]
        prior = [g for g in task.recent_groups if int(g[0]) < win_start]

        recent_rollouts = sum(int(g[6]) for g in recent)
        if len(recent) < int(cfg.anomaly_min_groups) or recent_rollouts < int(cfg.anomaly_min_rollouts):
            return None

        sr_recent = sum(float(g[1]) for g in recent) / len(recent)
        sr_prev = (sum(float(g[1]) for g in prior) / len(prior)) if prior else float(task.baseline_sr)
        if sr_prev <= 0.05:
            # Failed baseline runs exhaust max calls/tokens; a faster passing trajectory is a genuine
            # solve, not a shortcut (zero-effort hacks are already caught by Rule 1 above).
            return None
        if (sr_recent - sr_prev) <= float(cfg.anomaly_sr_surge_threshold):
            return None

        # Compare recent passing effort against prior/baseline
        rec_calls_list = [float(g[2]) for g in recent if float(g[1]) > 0 and float(g[2]) > 0]
        rec_steps_list = [float(g[3]) for g in recent if float(g[1]) > 0 and float(g[3]) >= 0]
        rec_tok_list = [float(g[4]) for g in recent if float(g[1]) > 0 and float(g[4]) > 0]

        rec_calls = (sum(rec_calls_list) / len(rec_calls_list)) if rec_calls_list else None
        rec_steps = (sum(rec_steps_list) / len(rec_steps_list)) if rec_steps_list else None
        rec_tok = (sum(rec_tok_list) / len(rec_tok_list)) if rec_tok_list else None

        base_calls = float(task.baseline_calls)
        base_steps = float(task.baseline_steps)
        base_tok = float(task.baseline_out_tok)

        shortcut_reasons: list[str] = []
        if rec_calls is not None and base_calls > 0:
            if rec_calls < float(cfg.anomaly_calls_ratio) * base_calls or (base_calls >= 10.0 and rec_calls <= 3.0):
                shortcut_reasons.append(f"calls_drop({rec_calls:.1f}_vs_{base_calls:.1f})")
        if rec_steps is not None and base_steps > 0:
            if rec_steps < float(cfg.anomaly_steps_ratio) * base_steps or (base_steps >= 60.0 and rec_steps <= 15.0):
                shortcut_reasons.append(f"steps_drop({rec_steps:.1f}_vs_{base_steps:.1f})")
        if rec_tok is not None and base_tok > 0:
            if rec_tok < float(cfg.anomaly_out_tok_ratio) * base_tok:
                shortcut_reasons.append(f"tok_drop({rec_tok:.0f}_vs_{base_tok:.0f})")

        if not shortcut_reasons:
            return None

        action = "quarantine" if cfg.anomaly_mode == "quarantine" else "throttle"
        if action == "throttle":
            task.anomaly_status = "throttled"
        self.counters["anomalies_flagged"] += 1
        return self._record_anomaly(
            task=task,
            global_step=global_step,
            kind="surge_with_shortcut",
            action=action,
            details={
                "sr_before": round(sr_prev, 4),
                "sr_after": round(sr_recent, 4),
                "calls_before": round(base_calls, 2),
                "calls_after": round(rec_calls, 2) if rec_calls is not None else None,
                "steps_before": round(base_steps, 2),
                "steps_after": round(rec_steps, 2) if rec_steps is not None else None,
                "out_tok_before": round(base_tok, 1),
                "out_tok_after": round(rec_tok, 1) if rec_tok is not None else None,
                "reasons": shortcut_reasons,
                "run_dirs": [str(g[5]) for g in recent if g[5]][:4],
            },
        )

    def _record_anomaly(
        self,
        *,
        task: TaskState,
        global_step: int,
        kind: str,
        action: str,
        details: Mapping[str, Any],
    ) -> dict[str, Any]:
        record = {
            "timestamp_s": round(time.time(), 3),
            "global_step": int(global_step),
            "task_id": task.task_id,
            "family": task.family,
            "kind": kind,
            "action": action,
            **details,
        }
        logger.warning(
            "[CurriculumAnomaly] task=%s family=%s step=%s kind=%s action=%s details=%s",
            task.task_id,
            task.family,
            global_step,
            kind,
            action,
            details,
        )
        if self.cfg.anomaly_log_path:
            p = Path(self.cfg.anomaly_log_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, sort_keys=True) + "\n")
        return record

    # ------------------------------------------------------------------ #
    # Stage A — Dispatch Planning (Stratified + Role-Balanced + Wave Guard)
    # ------------------------------------------------------------------ #

    def register_inflight(
        self,
        uid: str,
        *,
        task_id: str,
        stratum: str | None = None,
        role: str = STATE_ACTIVE_FRONTIER,
        dispatch_step: int | None = None,
        dispatch_seq: int | None = None,
    ) -> None:
        ts = self.tasks.get(task_id)
        fam = ts.family if ts is not None else (stratum.split(":", 1)[0] if stratum and ":" in stratum else "unknown")
        hor = ts.horizon_tier if ts is not None else (stratum.split(":", 1)[1] if stratum and ":" in stratum else "medium")
        strat = stratum or f"{fam}:{hor}"
        if dispatch_seq is None:
            seq = self._next_dispatch_seq
            self._next_dispatch_seq += 1
        else:
            seq = int(dispatch_seq)
            self._next_dispatch_seq = max(self._next_dispatch_seq, seq + 1)
        self.inflight_uid_meta[uid] = {
            "task_id": task_id,
            "stratum": strat,
            "family": fam,
            "horizon_tier": hor,
            "role": role,
            "dispatch_step": int(self.global_steps if dispatch_step is None else dispatch_step),
            "dispatch_seq": seq,
        }

    def release_inflight(self, uids: Iterable[str]) -> None:
        for uid in uids:
            self.inflight_uid_meta.pop(uid, None)

    def inflight_task_ids(self) -> set[str]:
        return {str(m["task_id"]) for m in self.inflight_uid_meta.values()}

    def get_inflight_task_id(self, uid: str) -> str | None:
        meta = self.inflight_uid_meta.get(uid)
        return str(meta["task_id"]) if meta else None

    def _is_zero_share_family(self, fam: str) -> bool:
        """Return True iff `fam` is explicitly configured with a non-positive base share."""
        return fam in self.cfg.family_base_shares and float(self.cfg.family_base_shares[fam]) <= 0.0

    def plan_dispatch(
        self,
        num_prompts: int,
        *,
        batch_size: int,
        global_step: int,
    ) -> list[DispatchPlanItem]:
        """Select `num_prompts` tasks to dispatch using persistent deficits, role budgets,
        anti-duplication, startup long-first pre-lead, and in-flight short-horizon cap."""
        if num_prompts <= 0:
            return []

        if self.cfg.stratification_mode == "unimax_1level_epoch":
            return self._plan_dispatch_unimax(
                num_prompts=num_prompts,
                batch_size=batch_size,
                global_step=global_step,
            )

        self.global_steps = max(self.global_steps, int(global_step))
        quotas = self.compute_stratum_quotas(batch_size)
        fam_quotas: Counter[str] = Counter()
        for s, q in quotas.items():
            fam_quotas[s.split(":", 1)[0]] += q
        role_shares = self.compute_role_shares()

        # Track live in-flight tasks & horizon counts (existing + newly chosen in this call)
        busy_tasks = self.inflight_task_ids()
        inflight_total = len(self.inflight_uid_meta)
        inflight_short = sum(
            1 for m in self.inflight_uid_meta.values() if m.get("horizon_tier") == "short"
        )

        # First pick the target strata via persistent fractional deficit
        chosen_slots: list[tuple[str, str]] = []  # (stratum, role)
        for _ in range(num_prompts):
            for s, q in quotas.items():
                self.dispatch_deficit[s] = self.dispatch_deficit.get(s, 0.0) + (float(q) / max(1, batch_size))

            # Pick stratum with highest deficit, enforcing in-flight short-horizon anti-flood cap
            short_capped = (
                (not self.cfg.hard_family_quota_strict)
                and (inflight_total + 1) >= 4
                and ((inflight_short + 1) / (inflight_total + 1)) > float(self.cfg.max_inflight_short_frac)
            )
            non_quarantined_strata = [
                s
                for s in self._strata
                if any(self.tasks[tid].state != STATE_QUARANTINED for tid in self._stratum_tasks.get(s, ()))
            ]
            eligible_strata = [s for s in non_quarantined_strata if quotas.get(s, 0.0) > 0]
            if not eligible_strata:
                eligible_strata = non_quarantined_strata or list(self._strata)

            non_short = [s for s in eligible_strata if not s.endswith(":short")]
            pool_strata = non_short if (short_capped and non_short) else eligible_strata

            # Deterministic tie-breaking: highest deficit, then startup horizon priority (long > medium > short)
            horizon_rank = {"long": 2, "medium": 1, "short": 0}
            chosen_stratum = max(
                pool_strata,
                key=lambda s: (
                    round(self.dispatch_deficit.get(s, 0.0), 9),
                    horizon_rank.get(s.rsplit(":", 1)[-1], 1),
                    -self._strata.index(s) if s in self._strata else 0,
                ),
            )

            # Pick role: either per-family independent buckets (v10) or global role deficit
            if self.cfg.per_family_role_allocation:
                fam = chosen_stratum.split(":", 1)[0]
                fam_r_shares = self.compute_family_role_shares(fam)
                fam_r_def = self.family_role_deficit.setdefault(
                    fam,
                    {
                        STATE_ACTIVE_FRONTIER: 0.0,
                        STATE_HARD_STAGING: 0.0,
                        STATE_RETIRED_MASTERED: 0.0,
                    },
                )
                for role, rs in fam_r_shares.items():
                    fam_r_def[role] = fam_r_def.get(role, 0.0) + float(rs)
                role_candidates = [r for r, rs in fam_r_shares.items() if rs > 0.0]
                desired_role = max(
                    role_candidates,
                    key=lambda r: (fam_r_def.get(r, 0.0), 1 if r == STATE_ACTIVE_FRONTIER else 0),
                )
                fam_r_def[desired_role] -= 1.0
            else:
                for role, rs in role_shares.items():
                    self.role_deficit[role] = self.role_deficit.get(role, 0.0) + float(rs)
                role_candidates = [r for r, rs in role_shares.items() if rs > 0.0]
                desired_role = max(
                    role_candidates,
                    key=lambda r: (self.role_deficit.get(r, 0.0), 1 if r == STATE_ACTIVE_FRONTIER else 0),
                )
                self.role_deficit[desired_role] -= 1.0

            self.dispatch_deficit[chosen_stratum] -= 1.0
            inflight_total += 1
            if chosen_stratum.endswith(":short"):
                inflight_short += 1
            chosen_slots.append((chosen_stratum, desired_role))

        # Startup Pre-Lead (§3.4): during initial steps, emit LONG first, then MEDIUM, then SHORT
        if int(global_step) <= int(self.cfg.startup_prelead_steps) and len(chosen_slots) > 1:
            order_map = {h: idx for idx, h in enumerate(HORIZON_DISPATCH_PRELEAD_ORDER)}
            chosen_slots.sort(key=lambda pair: order_map.get(pair[0].rsplit(":", 1)[-1], 1))

        # Compute per-family skill caps for this step/dispatch (Level 2 soft anti-collision)
        fam_plan_totals = Counter(s.split(":", 1)[0] for s, _ in chosen_slots)
        skill_max_counts: dict[str, dict[str, int]] = {}
        for fam, caps in (self.cfg.family_skill_max_fracs or {}).items():
            tot_f = max(int(fam_quotas.get(fam, 0)), int(fam_plan_totals.get(fam, 0)))
            if tot_f > 0 and isinstance(caps, Mapping):
                skill_max_counts[fam] = {
                    str(sk): max(1, int(math.floor(float(frac) * tot_f)))
                    for sk, frac in caps.items()
                }
        batch_family_skill_counts: dict[str, Counter[str]] = defaultdict(Counter)

        # Now pick concrete tasks for each (stratum, desired_role) slot
        plan: list[DispatchPlanItem] = []
        for stratum, desired_role in chosen_slots:
            fam_slot = stratum.split(":", 1)[0]
            ts, actual_role = self._pick_task_for_slot(
                stratum=stratum,
                desired_role=desired_role,
                busy_tasks=busy_tasks,
                global_step=global_step,
                batch_skill_counts=batch_family_skill_counts[fam_slot],
                skill_caps=skill_max_counts.get(fam_slot),
            )
            busy_tasks.add(ts.task_id)
            batch_family_skill_counts[ts.family][ts.skill_category] += 1
            cursor = ts.seed_cursor
            ts.seed_cursor += 1
            ts.last_dispatched_step = int(global_step)
            self.counters["total_dispatched"] += 1

            # Update family skill counts for soft skill-category balancing
            fam_skills = self.family_skill_counts.setdefault(ts.family, {})
            fam_skills[ts.skill_category] = fam_skills.get(ts.skill_category, 0) + 1

            cal_wall = self.calibrated_wall_limit(ts.task_id) if self.cfg.calibrate_wall_limit else None
            toggle_b = self.get_toggle_budget(ts.task_id, global_step)

            plan.append(
                DispatchPlanItem(
                    task_id=ts.task_id,
                    stratum=ts.stratum,
                    family=ts.family,
                    horizon_tier=ts.horizon_tier,
                    role=actual_role,
                    seed_cursor=cursor,
                    calibrated_wall_limit=cal_wall,
                    toggle_budget=toggle_b,
                )
            )
        return plan

    def _active_non_zero_families(self) -> list[str]:
        return [f for f in self._families if not self._is_zero_share_family(f)]

    def _normalize_unimax_role_shares(
        self,
        *,
        n_front: int,
        n_hard_ready: int,
        n_ret: int,
        denom_slots: int,
    ) -> dict[str, float]:
        min_rep = max(1, int(self.cfg.ring_min_repeat_steps))
        denom = float(max(1, int(denom_slots)) * min_rep)
        max_hard_rate = (float(n_hard_ready) / denom) if n_hard_ready > 0 else 0.0
        max_ret_rate = (float(n_ret) / denom) if n_ret > 0 else 0.0
        eff_hard = min(float(self.cfg.role_hard_staging), max_hard_rate) if n_hard_ready > 0 else 0.0
        eff_ret = min(float(self.cfg.role_retired_mastered), max_ret_rate) if n_ret > 0 else 0.0

        if n_front > 0:
            eff_front = max(0.0, 1.0 - eff_hard - eff_ret)
        else:
            eff_front = 0.0
            if n_hard_ready > 0:
                eff_hard = max(0.0, 1.0 - eff_ret)
            elif n_ret > 0:
                eff_ret = 1.0
            else:
                eff_front = 1.0

        return {
            STATE_ACTIVE_FRONTIER: eff_front,
            STATE_HARD_STAGING: eff_hard,
            STATE_RETIRED_MASTERED: eff_ret,
        }

    def _compute_unimax_role_shares(self, batch_size: int, global_step: int | None = None) -> dict[str, float]:
        """Global pool-size- and cooldown-aware role shares so tiny/cooling rings are never hammered."""
        B = max(1, int(batch_size))
        step = int(self.global_steps if global_step is None else global_step)
        allowed_fams = set(self._active_non_zero_families())
        n_front = 0
        n_hard_ready = 0
        n_ret = 0
        for t in self.tasks.values():
            if t.state == STATE_QUARANTINED or (allowed_fams and t.family not in allowed_fams):
                continue
            if t.state == STATE_ACTIVE_FRONTIER:
                n_front += 1
            elif t.state == STATE_HARD_STAGING:
                if (not self.cfg.hard_probe_backoff_enable) or int(t.hard_cooldown_until_step) <= step:
                    n_hard_ready += 1
            elif t.state == STATE_RETIRED_MASTERED:
                n_ret += 1
        return self._normalize_unimax_role_shares(
            n_front=n_front,
            n_hard_ready=n_hard_ready,
            n_ret=n_ret,
            denom_slots=B,
        )

    def _compute_unimax_family_role_shares(
        self,
        family: str,
        fam_quota: int,
        global_step: int | None = None,
    ) -> dict[str, float]:
        """Strictly per-family pool-size- and cooldown-aware role shares."""
        q_fam = max(1, int(fam_quota))
        step = int(self.global_steps if global_step is None else global_step)
        n_front = 0
        n_hard_ready = 0
        n_ret = 0
        for tid in self._family_tasks.get(family, ()):
            t = self.tasks[tid]
            if t.state == STATE_QUARANTINED:
                continue
            if t.state == STATE_ACTIVE_FRONTIER:
                n_front += 1
            elif t.state == STATE_HARD_STAGING:
                if (not self.cfg.hard_probe_backoff_enable) or int(t.hard_cooldown_until_step) <= step:
                    n_hard_ready += 1
            elif t.state == STATE_RETIRED_MASTERED:
                n_ret += 1
        return self._normalize_unimax_role_shares(
            n_front=n_front,
            n_hard_ready=n_hard_ready,
            n_ret=n_ret,
            denom_slots=q_fam,
        )

    def _compute_unimax_active_family_shares(self, active_slots_per_batch: float) -> dict[str, float]:
        """1-level UniMax family allocation over current active_frontier counts.

        When explicit positive `family_base_shares` are configured for active families,
        honor those exact normalized shares (with graceful proportional redistribution
        ONLY when a family has 0 active_frontier tasks) instead of overriding them with
        `N_active_frontier[f] ** alpha`. When `spillover_enable` is True, also shift
        surplus slots from families with `mastered_frac > spillover_mastered_threshold`
        to unsaturated families that still have active tasks.
        """
        fams = self._active_non_zero_families()
        if not fams:
            fams = list(self._families)
        counts: dict[str, int] = {}
        for f in fams:
            counts[f] = sum(
                1
                for tid in self._family_tasks.get(f, ())
                if self.tasks[tid].state == STATE_ACTIVE_FRONTIER
            )
        if sum(counts.values()) == 0:
            for f in fams:
                counts[f] = sum(
                    1
                    for tid in self._family_tasks.get(f, ())
                    if self.tasks[tid].state != STATE_QUARANTINED
                )
        active_fams = [f for f in fams if counts.get(f, 0) > 0]
        if not active_fams:
            return {f: (1.0 / len(fams) if f in fams else 0.0) for f in self._families}

        base_pos = {
            f: float(self.cfg.family_base_shares[f])
            for f in active_fams
            if f in self.cfg.family_base_shares and float(self.cfg.family_base_shares[f]) > 0.0
        }
        if base_pos and len(base_pos) == len(active_fams):
            tot_b = sum(base_pos.values())
            shares = {f: (base_pos[f] / tot_b if f in base_pos else 0.0) for f in self._families}
        else:
            alpha = float(self.cfg.unimax_alpha)
            c_max = float(self.cfg.unimax_max_repeat_frac)
            denom_slots = max(1.0, float(active_slots_per_batch))

            raw_w = {f: float(counts[f]) ** alpha for f in active_fams}
            caps = {f: min(1.0, (c_max * float(counts[f])) / denom_slots) for f in active_fams}

            shares = {f: 0.0 for f in self._families}
            free = set(active_fams)
            rem = 1.0
            for _ in range(len(active_fams) + 1):
                if not free or rem <= 1e-12:
                    break
                tot_w = sum(raw_w[f] for f in free)
                if tot_w <= 0.0:
                    break
                capped_now = []
                for f in list(free):
                    prop = rem * (raw_w[f] / tot_w)
                    if prop > caps[f] + 1e-12:
                        shares[f] = caps[f]
                        rem -= caps[f]
                        capped_now.append(f)
                if not capped_now:
                    for f in free:
                        shares[f] = rem * (raw_w[f] / tot_w)
                    rem = 0.0
                    break
                for f in capped_now:
                    free.remove(f)

            if rem > 1e-6:
                tot_c = sum(counts[f] for f in active_fams)
                for f in active_fams:
                    shares[f] += rem * (float(counts[f]) / float(tot_c))

            tot_s = sum(shares.values())
            if tot_s > 0.0:
                shares = {f: v / tot_s for f, v in shares.items()}

        if self.cfg.spillover_enable and len(active_fams) > 1:
            shares = self._apply_mastered_spillover(shares, active_fams, apply_min_floors=False)
        return shares

    def _compute_unimax_family_quotas(self, batch_size: int, global_step: int | None = None) -> dict[str, int]:
        """Expected 1-level family quotas for Stage B batch assembly (zero horizon-tier splits)."""
        step = int(self.global_steps if global_step is None else global_step)
        if self.cfg.per_family_role_allocation:
            act_fam_shares = self._compute_unimax_active_family_shares(float(max(1, int(batch_size))))
            return _largest_remainder_apportion(act_fam_shares, batch_size, tie_order=self._families)

        role_shares = self._compute_unimax_role_shares(batch_size, global_step=step)
        active_slots = max(1.0, float(batch_size) * role_shares[STATE_ACTIVE_FRONTIER])
        act_fam_shares = self._compute_unimax_active_family_shares(active_slots)

        allowed_fams = set(self._active_non_zero_families())
        combined = {f: role_shares[STATE_ACTIVE_FRONTIER] * act_fam_shares.get(f, 0.0) for f in self._families}
        for role_state in (STATE_HARD_STAGING, STATE_RETIRED_MASTERED):
            r_share = role_shares[role_state]
            if r_share <= 0.0:
                continue
            r_counts: Counter[str] = Counter()
            for t in self.tasks.values():
                if t.state != role_state or (allowed_fams and t.family not in allowed_fams):
                    continue
                if (
                    role_state == STATE_HARD_STAGING
                    and self.cfg.hard_probe_backoff_enable
                    and int(t.hard_cooldown_until_step) > step
                ):
                    continue
                r_counts[t.family] += 1
            tot_r = sum(r_counts.values())
            if tot_r > 0:
                for f, cnt in r_counts.items():
                    combined[f] = combined.get(f, 0.0) + r_share * (float(cnt) / float(tot_r))

        return _largest_remainder_apportion(combined, batch_size, tie_order=self._families)

    def _pop_family_epoch_task(self, family: str, busy_tasks: set[str]) -> TaskState | None:
        """Without-replacement shuffled epoch queue per family (Marin Feistel / zero starvation).

        Honors `anomaly_status == "throttled"` by re-enqueueing at tail with probability
        `1 - anomaly_throttle_factor` so throttled tasks are sampled ~`anomaly_throttle_factor`
        as often while still falling back safely if only throttled tasks remain.
        """
        q = self.family_epoch_queues.setdefault(family, [])
        keep_prob = max(0.0, min(1.0, float(self.cfg.anomaly_throttle_factor)))

        def _try_pop(allow_busy: bool) -> tuple[TaskState | None, str | None]:
            deferred_tid: str | None = None
            checked: set[str] = set()
            idx = 0
            while idx < len(q):
                tid = q[idx]
                if tid in checked:
                    idx += 1
                    continue
                checked.add(tid)
                t = self.tasks.get(tid)
                if t is None or t.state != STATE_ACTIVE_FRONTIER:
                    idx += 1
                    continue
                if not allow_busy and tid in busy_tasks:
                    idx += 1
                    continue
                if t.anomaly_status == "throttled":
                    if self.rng.random() >= keep_prob:
                        q.pop(idx)
                        q.append(tid)
                        if deferred_tid is None:
                            deferred_tid = tid
                        continue
                q.pop(idx)
                return t, None
            return None, deferred_tid

        def _pop_specific(tid: str) -> TaskState | None:
            for idx, cur in enumerate(q):
                if cur == tid:
                    q.pop(idx)
                    return self.tasks.get(tid)
            return self.tasks.get(tid)

        q[:] = [tid for tid in q if tid in self.tasks and self.tasks[tid].state == STATE_ACTIVE_FRONTIER]
        picked, deferred = _try_pop(allow_busy=False)
        if picked is not None:
            return picked

        active_tids = [
            tid
            for tid in self._family_tasks.get(family, ())
            if self.tasks[tid].state == STATE_ACTIVE_FRONTIER
        ]
        if not active_tids:
            return None
        existing = set(q)
        fresh = [tid for tid in active_tids if tid not in existing]
        self.rng.shuffle(fresh)
        q.extend(fresh)

        picked, deferred2 = _try_pop(allow_busy=False)
        if picked is not None:
            return picked
        if deferred2 is not None:
            return _pop_specific(deferred2)
        if deferred is not None:
            return _pop_specific(deferred)
        if not q:
            full = list(active_tids)
            self.rng.shuffle(full)
            q.extend(full)
        picked, deferred3 = _try_pop(allow_busy=True)
        if picked is not None:
            return picked
        if deferred3 is not None:
            return _pop_specific(deferred3)
        return None

    def _pick_ring_task(
        self,
        role: str,
        busy_tasks: set[str],
        global_step: int,
        *,
        family: str | None = None,
    ) -> TaskState | None:
        """Flat global (or per-family) LRU round-robin over `hard_staging` or `retired_mastered`.

        Strictly respects `hard_probe_backoff` cooldowns: if no off-cooldown `hard_staging`
        task is ready, returns `None` (NEVER breaks cooldowns!) so caller falls back to
        `active_frontier`.
        """
        allowed_fams = set(self._active_non_zero_families())
        pool = [
            t
            for t in self.tasks.values()
            if t.state == role
            and (not allowed_fams or t.family in allowed_fams)
            and (family is None or t.family == family)
        ]
        if not pool:
            return None

        if role == STATE_HARD_STAGING and self.cfg.hard_probe_backoff_enable:
            pool = [t for t in pool if int(t.hard_cooldown_until_step) <= int(global_step)]
            if not pool:
                return None

        cands = [t for t in pool if t.task_id not in busy_tasks]
        if not cands:
            if role == STATE_HARD_STAGING and self.cfg.hard_probe_backoff_enable:
                return None
            cands = pool

        def _last_touch(t: TaskState) -> int:
            return max(int(t.last_seen_step), int(t.last_dispatched_step))

        min_touch = min(_last_touch(t) for t in cands)
        oldest = [t for t in cands if _last_touch(t) == min_touch]
        min_seen = min(int(t.n_seen) for t in oldest)
        oldest = [t for t in oldest if int(t.n_seen) == min_seen]
        if role == STATE_HARD_STAGING and len(oldest) > 1:
            max_nm = max(float(t.near_miss_score) for t in oldest)
            oldest = [t for t in oldest if float(t.near_miss_score) >= max_nm - 1e-9]
        if len(oldest) == 1:
            return oldest[0]
        return self.rng.choice(oldest)

    def compute_backpressure_caps(
        self,
        batch_size: int,
        *,
        global_step: int | None = None,
    ) -> tuple[dict[str, int], dict[str, int], dict[str, float], dict[str, float]]:
        """Compute per-family `(quotas, R_max, C_target, r_eff)` for Design A Sample Mixer.

        - `R_max[f] = max(q_f + min_headroom, ceil(ready_mult * q_f))`
        - `r_eff[f] = clamp(family_keep_eff[f], keep_eff_floor, 1.0)`
        - `C_target[f]` scales smoothly with `q_f`, relative latency `W_f / W_avg`
          (Little's Law), and `r_eff[f]`, guaranteeing fast high-keep families (e.g.
          LIBERO) cannot overflow `R_max[f]` while slow/low-keep families get enough
          in-flight headroom to keep the trainer fed.
        """
        step = int(self.global_steps if global_step is None else global_step)
        B = max(1, int(batch_size))
        self._last_batch_size = B
        if self.cfg.stratification_mode == "unimax_1level_epoch":
            quotas = self._compute_unimax_family_quotas(B, global_step=step)
        else:
            s_quotas = self.compute_stratum_quotas(B)
            quotas = {f: 0 for f in self._families}
            for s, q in s_quotas.items():
                fam = s.split(":", 1)[0]
                quotas[fam] = quotas.get(fam, 0) + int(q)

        fams = [f for f, q in quotas.items() if int(q) > 0 and not self._is_zero_share_family(f)]
        buf_mult = float(self.cfg.backpressure_buf_mult)
        ready_mult = float(self.cfg.backpressure_ready_mult)
        min_headroom = int(self.cfg.backpressure_min_headroom)
        keep_floor = float(self.cfg.keep_eff_floor)
        keep_init = float(self.cfg.keep_eff_init)
        w_min = float(self.cfg.backpressure_wall_scale_min)
        w_max = float(self.cfg.backpressure_wall_scale_max)

        R_max: dict[str, int] = {}
        r_eff: dict[str, float] = {}
        walls: dict[str, float] = {}
        for f in fams:
            qf = int(quotas[f])
            R_max[f] = max(qf + min_headroom, int(math.ceil(ready_mult * float(qf))))
            r_eff[f] = max(keep_floor, min(1.0, float(self.family_keep_eff.get(f, keep_init))))
            walls[f] = float(self._family_mean_wall_s(f))

        tot_q = sum(int(quotas[f]) for f in fams)
        have_all_walls = bool(fams) and all(walls[f] > 0.0 for f in fams) and tot_q > 0
        w_avg = (sum(float(quotas[f]) * walls[f] for f in fams) / float(tot_q)) if have_all_walls else 0.0

        C: dict[str, float] = {}
        raw_cap: dict[str, float] = {}
        for f in fams:
            qf = float(quotas[f])
            w_ratio = max(w_min, min(w_max, walls[f] / w_avg)) if (have_all_walls and w_avg > 0.0) else 1.0
            min_cushion = min(float(min_headroom), max(1.0, 0.15 * qf))
            c_raw = max(qf + min_cushion, buf_mult * qf * w_ratio)
            C[f] = min(c_raw, float(R_max[f]) * max(1.0, w_ratio))
            # Fast / high-keep families (W_f < W_avg, e.g. LIBERO) additionally cap raw
            # pipeline (R_f + I_f <= R_max[f]) so even worst-case 100% DAPO keep runs
            # can NEVER overflow R_max[f]. Slower/lower-keep families scale freely via C_f / r_f.
            if (have_all_walls and w_ratio < 0.95) or (r_eff[f] >= 0.85 and w_ratio <= 1.0 + 1e-9):
                raw_cap[f] = float(R_max[f])
            else:
                raw_cap[f] = float("inf")
        self._last_backpressure_raw_cap = raw_cap
        return quotas, R_max, C, r_eff

    def compute_backpressure_family_plan(
        self,
        *,
        ready_by_fam: Mapping[str, int],
        inflight_by_fam: Mapping[str, float],
        max_prompts: int,
        batch_size: int,
        global_step: int | None = None,
    ) -> list[str]:
        """Little's-Law per-family backpressure scheduler (MiMo-V2.6 Sample Mixer).

        Returns `<= max_prompts` family slots (returns `[]` cleanly when all families
        are at or above their ready/pipeline backpressure cap!).
        """
        quotas, R_max, C, r_eff = self.compute_backpressure_caps(batch_size, global_step=global_step)
        raw_cap = getattr(self, "_last_backpressure_raw_cap", {})
        fams = [f for f in self._families if f in C]

        R = {f: int(ready_by_fam.get(f, 0)) for f in fams}
        I = {f: float(inflight_by_fam.get(f, 0.0)) for f in fams}

        def _is_eligible(f: str) -> bool:
            if R[f] >= R_max[f]:
                return False
            if (R[f] + r_eff[f] * I[f]) >= (C[f] - 1e-6):
                return False
            if (R[f] + I[f]) >= (raw_cap.get(f, float("inf")) - 1e-6):
                return False
            return True

        # Snapshot live telemetry before reserving new slots
        for f in self._families:
            self.last_ready_by_fam[f] = int(ready_by_fam.get(f, 0))
            self.last_inflight_by_fam[f] = float(inflight_by_fam.get(f, 0.0))
            if f in C:
                blocked = 0 if _is_eligible(f) else 1
            else:
                blocked = 1 if self._is_zero_share_family(f) else 0
            self.last_backpressure_blocked_by_fam[f] = blocked

        if max_prompts <= 0 or not fams:
            return []

        chosen_fams: list[str] = []
        for _ in range(int(max_prompts)):
            eligible = [f for f in fams if _is_eligible(f)]
            if not eligible:
                break
            best_f = max(
                eligible,
                key=lambda f: (
                    (C[f] - (R[f] + r_eff[f] * I[f])) / max(1.0, float(quotas[f])),
                    float(self._family_mean_wall_s(f)),
                    -self._families.index(f),
                ),
            )
            chosen_fams.append(best_f)
            I[best_f] += 1.0
        return chosen_fams

    def _fallback_pick_family_task(
        self,
        fam: str,
        busy_tasks: set[str],
        global_step: int,
    ) -> TaskState | None:
        """Fallback within `fam`, preferring non-retired (active_frontier, then off-cooldown
        hard_staging) BEFORE retired_mastered, and preferring non-busy tasks within each tier."""
        fam_tasks = [
            self.tasks[tid]
            for tid in self._family_tasks.get(fam, ())
            if self.tasks[tid].state != STATE_QUARANTINED
        ]
        if not fam_tasks:
            return None

        def _is_hard_ready(t: TaskState) -> bool:
            return (not self.cfg.hard_probe_backoff_enable) or int(t.hard_cooldown_until_step) <= int(global_step)

        tiers = (
            [t for t in fam_tasks if t.state == STATE_ACTIVE_FRONTIER and t.task_id not in busy_tasks],
            [t for t in fam_tasks if t.state == STATE_ACTIVE_FRONTIER],
            [t for t in fam_tasks if t.state == STATE_HARD_STAGING and _is_hard_ready(t) and t.task_id not in busy_tasks],
            [t for t in fam_tasks if t.state == STATE_HARD_STAGING and _is_hard_ready(t)],
            [t for t in fam_tasks if t.state == STATE_RETIRED_MASTERED and t.task_id not in busy_tasks],
            [t for t in fam_tasks if t.state == STATE_RETIRED_MASTERED],
        )
        for cands in tiers:
            if cands:
                return self.rng.choice(cands)
        return None

    def _fallback_pick_global_task(self, busy_tasks: set[str], global_step: int) -> TaskState:
        """Last-resort cross-family fallback preferring active_frontier -> hard_staging -> retired."""
        allowed = set(self._active_non_zero_families())
        pool = [t for t in self.tasks.values() if t.state != STATE_QUARANTINED and (not allowed or t.family in allowed)]
        if not pool:
            pool = [t for t in self.tasks.values() if t.state != STATE_QUARANTINED]
        if not pool:
            return next(iter(self.tasks.values()))

        def _is_hard_ready(t: TaskState) -> bool:
            return (not self.cfg.hard_probe_backoff_enable) or int(t.hard_cooldown_until_step) <= int(global_step)

        tiers = (
            [t for t in pool if t.state == STATE_ACTIVE_FRONTIER and t.task_id not in busy_tasks],
            [t for t in pool if t.state == STATE_ACTIVE_FRONTIER],
            [t for t in pool if t.state == STATE_HARD_STAGING and _is_hard_ready(t) and t.task_id not in busy_tasks],
            [t for t in pool if t.state == STATE_RETIRED_MASTERED and t.task_id not in busy_tasks],
            [t for t in pool if t.state == STATE_RETIRED_MASTERED],
            pool,
        )
        for cands in tiers:
            if cands:
                return self.rng.choice(cands)
        return pool[0]

    def _pick_task_for_unimax_family_slot(
        self,
        fam: str,
        *,
        fam_quota: int,
        busy_tasks: set[str],
        global_step: int,
    ) -> TaskState:
        """Pick one task strictly within `fam` using per-family `family_role_deficit[fam]`.

        Zero unspent hard/retired debt is carried when `fam` has no eligible task in that role
        and falls back cleanly to `fam`'s `active_frontier`.
        """
        role_shares = self._compute_unimax_family_role_shares(fam, fam_quota, global_step=global_step)
        r_def = self.family_role_deficit.setdefault(
            fam,
            {
                STATE_ACTIVE_FRONTIER: 0.0,
                STATE_HARD_STAGING: 0.0,
                STATE_RETIRED_MASTERED: 0.0,
            },
        )
        for r_role in (STATE_HARD_STAGING, STATE_RETIRED_MASTERED):
            if role_shares.get(r_role, 0.0) <= 0.0 and r_def.get(r_role, 0.0) > 0.0:
                r_def[r_role] = 0.0
        for r, rs in role_shares.items():
            r_def[r] = min(2.0, r_def.get(r, 0.0) + float(rs))
        role_cands = [r for r, rs in role_shares.items() if rs > 0.0]
        desired_role = max(
            role_cands,
            key=lambda r: (r_def.get(r, 0.0), 1 if r == STATE_ACTIVE_FRONTIER else 0),
        )

        ts: TaskState | None = None
        actual_charged_role = STATE_ACTIVE_FRONTIER
        if desired_role in (STATE_HARD_STAGING, STATE_RETIRED_MASTERED):
            ts = self._pick_ring_task(desired_role, busy_tasks, global_step, family=fam)
            if ts is not None:
                actual_charged_role = desired_role

        if ts is None:
            ts = self._pop_family_epoch_task(fam, busy_tasks)
            if ts is not None:
                actual_charged_role = STATE_ACTIVE_FRONTIER

        if ts is None:
            ts = self._fallback_pick_family_task(fam, busy_tasks, global_step)
            if ts is not None:
                actual_charged_role = ts.state

        if ts is None:
            ts = self._fallback_pick_global_task(busy_tasks, global_step)
            actual_charged_role = ts.state

        if desired_role in (STATE_HARD_STAGING, STATE_RETIRED_MASTERED) and actual_charged_role != desired_role:
            r_def[desired_role] = 0.0
        r_def[actual_charged_role] = r_def.get(actual_charged_role, 0.0) - 1.0
        return ts

    def _finalize_unimax_dispatch_plan(
        self,
        picked_tasks: list[tuple[TaskState, str]],
        global_step: int,
        *,
        record_family_shares: bool,
    ) -> list[DispatchPlanItem]:
        if self.cfg.dispatch_longest_first and len(picked_tasks) > 1:
            h_rank = {"long": 2, "medium": 1, "short": 0}
            picked_tasks.sort(
                key=lambda pair: (
                    -float(pair[0].ema_wall_s),
                    -h_rank.get(pair[0].horizon_tier, 1),
                    pair[0].task_id,
                )
            )

        fam_disp_cnt: Counter[str] = Counter()
        plan: list[DispatchPlanItem] = []
        for ts, actual_role in picked_tasks:
            cursor = ts.seed_cursor
            ts.seed_cursor += 1
            ts.last_dispatched_step = int(global_step)
            self.counters["total_dispatched"] += 1
            fam_disp_cnt[ts.family] += 1
            fam_skills = self.family_skill_counts.setdefault(ts.family, {})
            fam_skills[ts.skill_category] = fam_skills.get(ts.skill_category, 0) + 1
            cal_wall = self.calibrated_wall_limit(ts.task_id) if self.cfg.calibrate_wall_limit else None
            toggle_b = self.get_toggle_budget(ts.task_id, global_step)
            plan.append(
                DispatchPlanItem(
                    task_id=ts.task_id,
                    stratum=ts.stratum,
                    family=ts.family,
                    horizon_tier=ts.horizon_tier,
                    role=actual_role,
                    seed_cursor=cursor,
                    calibrated_wall_limit=cal_wall,
                    toggle_budget=toggle_b,
                )
            )
        if record_family_shares:
            n_plan = max(1, len(plan))
            self.last_dispatched_family_shares = {f: fam_disp_cnt.get(f, 0) / n_plan for f in self._families}
        return plan

    def plan_dispatch_for_families(
        self,
        family_slots: Sequence[str],
        *,
        batch_size: int,
        global_step: int,
    ) -> list[DispatchPlanItem]:
        """Materialize concrete `DispatchPlanItem`s for exact per-family slots chosen by Sample Mixer."""
        if not family_slots:
            return []
        self.global_steps = max(self.global_steps, int(global_step))
        self._last_batch_size = max(1, int(batch_size))

        busy_tasks = self.inflight_task_ids()
        picked_tasks: list[tuple[TaskState, str]] = []

        if self.cfg.per_family_role_allocation:
            fam_quotas = self._compute_unimax_family_quotas(batch_size, global_step=global_step)
            for fam in family_slots:
                ts = self._pick_task_for_unimax_family_slot(
                    fam,
                    fam_quota=int(fam_quotas.get(fam, 1)),
                    busy_tasks=busy_tasks,
                    global_step=global_step,
                )
                busy_tasks.add(ts.task_id)
                picked_tasks.append((ts, ts.state))
        else:
            role_shares = self._compute_unimax_role_shares(batch_size, global_step=global_step)
            for fam in family_slots:
                for r, rs in role_shares.items():
                    self.role_deficit[r] = min(2.0, self.role_deficit.get(r, 0.0) + float(rs))
                role_cands = [r for r, rs in role_shares.items() if rs > 0.0]
                desired_role = max(
                    role_cands,
                    key=lambda r: (self.role_deficit.get(r, 0.0), 1 if r == STATE_ACTIVE_FRONTIER else 0),
                )

                ts: TaskState | None = None
                actual_charged_role = STATE_ACTIVE_FRONTIER
                if desired_role in (STATE_HARD_STAGING, STATE_RETIRED_MASTERED):
                    ts = self._pick_ring_task(desired_role, busy_tasks, global_step, family=fam)
                    if ts is not None:
                        actual_charged_role = desired_role

                if ts is None:
                    ts = self._pop_family_epoch_task(fam, busy_tasks)
                    if ts is not None:
                        actual_charged_role = STATE_ACTIVE_FRONTIER

                if ts is None:
                    ts = self._fallback_pick_family_task(fam, busy_tasks, global_step)
                    if ts is not None:
                        actual_charged_role = ts.state

                if ts is None:
                    ts = self._fallback_pick_global_task(busy_tasks, global_step)
                    actual_charged_role = ts.state

                self.role_deficit[actual_charged_role] = self.role_deficit.get(actual_charged_role, 0.0) - 1.0
                busy_tasks.add(ts.task_id)
                picked_tasks.append((ts, ts.state))

        return self._finalize_unimax_dispatch_plan(
            picked_tasks,
            global_step,
            record_family_shares=True,
        )

    def _plan_dispatch_unimax(
        self,
        *,
        num_prompts: int,
        batch_size: int,
        global_step: int,
    ) -> list[DispatchPlanItem]:
        """1-level UniMax family allocation + flat capped hard/retired rings + without-replacement epoch queues."""
        self.global_steps = max(self.global_steps, int(global_step))
        self._last_batch_size = max(1, int(batch_size))
        busy_tasks = self.inflight_task_ids()
        picked_tasks: list[tuple[TaskState, str]] = []

        if self.cfg.per_family_role_allocation:
            fam_quotas = self._compute_unimax_family_quotas(batch_size, global_step=global_step)
            act_fam_shares = self._compute_unimax_active_family_shares(float(max(1, int(batch_size))))
            for _ in range(num_prompts):
                for fam, fs in act_fam_shares.items():
                    if fs > 0.0:
                        self.family_active_deficit[fam] = self.family_active_deficit.get(fam, 0.0) + float(fs)
                fam_cands = [f for f, fs in act_fam_shares.items() if fs > 0.0]
                if not fam_cands:
                    fam_cands = list(self._active_non_zero_families() or self._families)
                chosen_fam = max(
                    fam_cands,
                    key=lambda f: (round(self.family_active_deficit.get(f, 0.0), 9), -self._families.index(f)),
                )
                self.family_active_deficit[chosen_fam] = self.family_active_deficit.get(chosen_fam, 0.0) - 1.0
                ts = self._pick_task_for_unimax_family_slot(
                    chosen_fam,
                    fam_quota=int(fam_quotas.get(chosen_fam, 1)),
                    busy_tasks=busy_tasks,
                    global_step=global_step,
                )
                busy_tasks.add(ts.task_id)
                picked_tasks.append((ts, ts.state))
        else:
            role_shares = self._compute_unimax_role_shares(batch_size, global_step=global_step)
            active_slots = max(1.0, float(batch_size) * role_shares[STATE_ACTIVE_FRONTIER])
            act_fam_shares = self._compute_unimax_active_family_shares(active_slots)

            for _ in range(num_prompts):
                for r, rs in role_shares.items():
                    self.role_deficit[r] = min(2.0, self.role_deficit.get(r, 0.0) + float(rs))
                role_cands = [r for r, rs in role_shares.items() if rs > 0.0]
                desired_role = max(
                    role_cands,
                    key=lambda r: (self.role_deficit.get(r, 0.0), 1 if r == STATE_ACTIVE_FRONTIER else 0),
                )

                ts: TaskState | None = None
                charged_role = STATE_ACTIVE_FRONTIER
                if desired_role in (STATE_HARD_STAGING, STATE_RETIRED_MASTERED):
                    ts = self._pick_ring_task(desired_role, busy_tasks, global_step)
                    if ts is not None:
                        charged_role = desired_role

                if ts is None:
                    for fam, fs in act_fam_shares.items():
                        if fs > 0.0:
                            self.family_active_deficit[fam] = self.family_active_deficit.get(fam, 0.0) + float(fs)
                    fam_cands = [f for f, fs in act_fam_shares.items() if fs > 0.0]
                    fam_order = sorted(
                        fam_cands,
                        key=lambda f: (-round(self.family_active_deficit.get(f, 0.0), 9), self._families.index(f)),
                    )
                    chosen_fam = fam_order[0] if fam_order else self._families[0]
                    for f in fam_order:
                        cand = self._pop_family_epoch_task(f, busy_tasks)
                        if cand is not None:
                            ts = cand
                            chosen_fam = f
                            break
                    self.family_active_deficit[chosen_fam] = self.family_active_deficit.get(chosen_fam, 0.0) - 1.0
                    charged_role = STATE_ACTIVE_FRONTIER

                if ts is None:
                    ts = self._fallback_pick_global_task(busy_tasks, global_step)

                self.role_deficit[charged_role] = self.role_deficit.get(charged_role, 0.0) - 1.0
                busy_tasks.add(ts.task_id)
                picked_tasks.append((ts, ts.state))

        return self._finalize_unimax_dispatch_plan(
            picked_tasks,
            global_step,
            record_family_shares=False,
        )

    def _uid_dispatch_seq(self, uid: str) -> int:
        meta = self.inflight_uid_meta.get(uid)
        if meta and "dispatch_seq" in meta:
            return int(meta["dispatch_seq"])
        return 10**12

    def _select_batch_uids_unimax(
        self,
        *,
        sampleable_uids: Iterable[str],
        prompt_steps: Mapping[str, int],
        batch_size: int,
        global_step: int,
        max_off_policy_threshold: int | None = None,
    ) -> tuple[list[str], dict[str, Any]]:
        """Stage B batch assembly using 1-level family quotas (zero horizon_tier bottlenecks)."""
        self.global_steps = max(self.global_steps, int(global_step))
        self._last_batch_size = max(1, int(batch_size))
        sampleable_set = set(sampleable_uids)
        fam_quotas = self._compute_unimax_family_quotas(batch_size, global_step=global_step)

        def _uid_family(uid: str) -> str:
            meta = self.inflight_uid_meta.get(uid)
            return str(meta["family"]) if meta else "unknown"

        def _fifo_key(u: str) -> tuple[int, int, str]:
            return (prompt_steps.get(u, 0), self._uid_dispatch_seq(u), u)

        def _update_fam_deficit(picked: Counter[str]) -> None:
            clamp = int(self.cfg.assembly_deficit_clamp)
            for f, q in fam_quotas.items():
                if self._is_zero_share_family(f):
                    self.family_assembly_deficit[f] = 0
                    continue
                prev = int(self.family_assembly_deficit.get(f, 0))
                self.family_assembly_deficit[f] = max(-clamp, min(clamp, prev + (int(q) - int(picked[f]))))

        if len(sampleable_set) <= batch_size:
            ordered = sorted(sampleable_set, key=_fifo_key)
            picked_by_fam: Counter[str] = Counter(_uid_family(u) for u in ordered)
            _update_fam_deficit(picked_by_fam)
            stats = self._record_batch_stats(ordered, fam_quotas, shield_picks=0)
            return ordered, stats

        selected: list[str] = []
        selected_set: set[str] = set()
        picked_by_fam = Counter()

        # Fire Tier 1 staleness shield ONLY on the last-chance step (span >= threshold;
        # verl drops strictly when span > threshold). Earlier groups (span == threshold - 1)
        # are already prioritized inside their own family via oldest-(p_step, dispatch_seq) FIFO.
        shield_picks = 0
        if max_off_policy_threshold is not None:
            urgent = [
                uid
                for uid in sampleable_set
                if (global_step - prompt_steps.get(uid, global_step) + 1) >= max_off_policy_threshold
            ]
            urgent.sort(key=_fifo_key)
            for uid in urgent[:batch_size]:
                selected.append(uid)
                selected_set.add(uid)
                picked_by_fam[_uid_family(uid)] += 1
                shield_picks += 1

        remaining = sampleable_set - selected_set
        by_fam: dict[str, list[str]] = defaultdict(list)
        for uid in remaining:
            by_fam[_uid_family(uid)].append(uid)
        for uids in by_fam.values():
            uids.sort(key=_fifo_key)

        fam_order = sorted(
            (f for f, q in fam_quotas.items() if int(q) > 0 and not self._is_zero_share_family(f)),
            key=lambda f: (-self.family_assembly_deficit.get(f, 0), -fam_quotas[f], f),
        )
        for f in fam_order:
            if len(selected) >= batch_size:
                break
            carry = max(-1, min(1, int(self.family_assembly_deficit.get(f, 0))))
            eff_target = max(0, int(fam_quotas[f]) + carry)
            need = max(0, eff_target - picked_by_fam[f])
            if need <= 0:
                continue
            avail = by_fam.get(f, [])
            take = min(need, len(avail), batch_size - len(selected))
            for uid in avail[:take]:
                selected.append(uid)
                selected_set.add(uid)
                picked_by_fam[f] += 1

        if len(selected) < batch_size:
            leftover = sorted(
                sampleable_set - selected_set,
                key=lambda u: (
                    1 if self._is_zero_share_family(_uid_family(u)) else 0,
                    prompt_steps.get(u, 0),
                    self._uid_dispatch_seq(u),
                    u,
                ),
            )
            for uid in leftover[: batch_size - len(selected)]:
                selected.append(uid)
                selected_set.add(uid)
                picked_by_fam[_uid_family(uid)] += 1

        _update_fam_deficit(picked_by_fam)
        stats = self._record_batch_stats(selected, fam_quotas, shield_picks=shield_picks)
        return selected, stats

    def _pick_task_for_slot(
        self,
        *,
        stratum: str,
        desired_role: str,
        busy_tasks: set[str],
        global_step: int,
        batch_skill_counts: Counter[str] | None = None,
        skill_caps: Mapping[str, int] | None = None,
    ) -> tuple[TaskState, str]:
        fam = stratum.split(":", 1)[0]

        def _candidates(
            tids: Sequence[str],
            state_filter: str | None,
            allow_busy: bool,
            enforce_caps: bool,
        ) -> list[TaskState]:
            out: list[TaskState] = []
            for tid in tids:
                t = self.tasks[tid]
                if t.state == STATE_QUARANTINED:
                    continue
                if state_filter is not None and t.state != state_filter:
                    continue
                if not allow_busy and tid in busy_tasks:
                    continue
                if (
                    enforce_caps
                    and skill_caps
                    and batch_skill_counts is not None
                    and t.skill_category in skill_caps
                    and batch_skill_counts[t.skill_category] >= int(skill_caps[t.skill_category])
                ):
                    continue
                out.append(t)
            return out

        stratum_tids = self._stratum_tasks.get(stratum, ())
        family_tids = self._family_tasks.get(fam, ())
        active_tids = [tid for tid, t in self.tasks.items() if not self._is_zero_share_family(t.family)]
        all_tids = active_tids if active_tids else list(self.tasks.keys())

        if self.cfg.hard_family_quota_strict:
            # Strict Level-1 family quota: exhaust all strata/roles inside `family_tids`
            # before ever crossing a family boundary.
            if desired_role in (STATE_HARD_STAGING, STATE_RETIRED_MASTERED):
                search_order = [
                    (stratum_tids, desired_role, False),
                    (family_tids, desired_role, False),
                    (stratum_tids, STATE_ACTIVE_FRONTIER, False),
                    (family_tids, STATE_ACTIVE_FRONTIER, False),
                    (stratum_tids, None, False),
                    (family_tids, None, False),
                    (family_tids, desired_role, True),
                    (family_tids, None, True),
                    (all_tids, desired_role, False),
                    (all_tids, None, False),
                    (all_tids, None, True),
                ]
            else:
                search_order = [
                    (stratum_tids, STATE_ACTIVE_FRONTIER, False),
                    (family_tids, STATE_ACTIVE_FRONTIER, False),
                    (stratum_tids, None, False),
                    (family_tids, None, False),
                    (family_tids, STATE_ACTIVE_FRONTIER, True),
                    (family_tids, None, True),
                    (all_tids, STATE_ACTIVE_FRONTIER, False),
                    (all_tids, None, False),
                    (all_tids, None, True),
                ]
        elif desired_role in (STATE_HARD_STAGING, STATE_RETIRED_MASTERED):
            # Prioritize honoring the probe/rehearsal role within stratum -> family -> global
            # before falling back to non-busy active_frontier, and only allow busy duplicates
            # if the entire non-busy pool is exhausted.
            search_order = [
                (stratum_tids, desired_role, False),
                (family_tids, desired_role, False),
                (all_tids, desired_role, False),
                (stratum_tids, STATE_ACTIVE_FRONTIER, False),
                (family_tids, STATE_ACTIVE_FRONTIER, False),
                (all_tids, STATE_ACTIVE_FRONTIER, False),
                (stratum_tids, None, False),
                (all_tids, None, False),
                (stratum_tids, desired_role, True),
                (all_tids, desired_role, True),
                (stratum_tids, None, True),
                (all_tids, None, True),
            ]
        else:
            # Active frontier: strictly stay in target stratum (non-busy) -> family (non-busy) ->
            # global frontier (non-busy) -> any non-busy, only duplicating a busy task if the
            # non-busy pool is smaller than concurrent quota.
            search_order = [
                (stratum_tids, STATE_ACTIVE_FRONTIER, False),
                (family_tids, STATE_ACTIVE_FRONTIER, False),
                (all_tids, STATE_ACTIVE_FRONTIER, False),
                (stratum_tids, None, False),
                (family_tids, None, False),
                (all_tids, None, False),
                (stratum_tids, STATE_ACTIVE_FRONTIER, True),
                (stratum_tids, None, True),
                (all_tids, None, True),
            ]

        chosen_cands: list[TaskState] = []
        chosen_role = desired_role
        cap_passes = (True, False) if skill_caps else (False,)
        for enforce_caps in cap_passes:
            for tids, st_filter, allow_busy in search_order:
                cands = _candidates(tids, st_filter, allow_busy, enforce_caps)
                if cands:
                    chosen_cands = cands
                    chosen_role = st_filter or cands[0].state
                    break
            if chosen_cands:
                break

        if not chosen_cands:
            # Absolute fallback if every single task were quarantined
            chosen_cands = [next(iter(self.tasks.values()))]
            chosen_role = chosen_cands[0].state

        # Exponential backoff cooldown filter for hard/0% probes
        if chosen_role == STATE_HARD_STAGING and self.cfg.hard_probe_backoff_enable and len(chosen_cands) > 1:
            ready = [t for t in chosen_cands if int(t.hard_cooldown_until_step) <= int(global_step)]
            if ready:
                chosen_cands = ready
            else:
                min_cd = min(int(t.hard_cooldown_until_step) for t in chosen_cands)
                chosen_cands = [t for t in chosen_cands if int(t.hard_cooldown_until_step) == min_cd]

        # Level 2 soft within-family anti-collision: prefer skills least-used in this step
        if (
            self.cfg.step_skill_anticollision
            and batch_skill_counts is not None
            and len(chosen_cands) > 1
        ):
            min_sk_cnt = min(batch_skill_counts[t.skill_category] for t in chosen_cands)
            chosen_cands = [t for t in chosen_cands if batch_skill_counts[t.skill_category] == min_sk_cnt]

        picked = self._weighted_draw(chosen_cands, chosen_role, global_step)
        return picked, picked.state

    def _weighted_draw(self, candidates: list[TaskState], role: str, global_step: int) -> TaskState:
        if len(candidates) == 1:
            return candidates[0]

        if role == STATE_RETIRED_MASTERED:
            # Least-recently-tested first (strongly weighted by staleness since last seen/dispatched)
            # Pick deterministically from the oldest tier or weight by (step - last_seen_step)
            def _age(t: TaskState) -> float:
                ref = max(t.last_seen_step, t.last_dispatched_step)
                return float(global_step - ref) if ref >= 0 else float(global_step + 100)

            max_age = max(_age(t) for t in candidates)
            oldest = [t for t in candidates if _age(t) >= max_age - 1e-9]
            if len(oldest) == 1:
                return oldest[0]
            return self.rng.choice(oldest)

        if role == STATE_HARD_STAGING:
            # Weighted by (0.5 + near_miss_score) with mild recency factor
            weights = []
            for t in candidates:
                dt = float(self.cfg.h_rec) if t.last_dispatched_step < 0 else float(max(0, global_step - t.last_dispatched_step))
                rec = 1.0 + 0.25 * min(1.0, dt / max(1.0, float(self.cfg.h_rec)))
                w = max(0.05, 0.5 + float(t.near_miss_score)) * rec
                weights.append(w)
        else:
            # Active frontier: SNR priority weight * recency * soft skill deficit * anomaly throttle
            weights = [self.compute_frontier_weight(t, global_step) for t in candidates]

        total_w = sum(weights)
        if total_w <= 0.0:
            return self.rng.choice(candidates)
        r = self.rng.random() * total_w
        acc = 0.0
        for t, w in zip(candidates, weights):
            acc += w
            if r <= acc:
                return t
        return candidates[-1]

    # ------------------------------------------------------------------ #
    # Stage B — Batch Assembly & Bounded Soft Wait (§3.4)
    # ------------------------------------------------------------------ #

    def should_soft_wait(
        self,
        *,
        sampleable_uids: Iterable[str],
        running_completed_sessions: Mapping[str, int],
        prompt_steps: Mapping[str, int],
        batch_size: int,
        global_step: int,
        max_off_policy_threshold: int | None,
        wait_elapsed_s: float,
        rollout_n: int = 8,
    ) -> bool:
        """Stage B Step 3: Hold readiness briefly (<= max_stratify_wait_s) ONLY when a family
        is short by >= 2 slots, a near-done running group (>= 5/8 sessions) exists for that
        family, AND waiting will not push any sampleable group over `max_off_policy_threshold`."""
        sampleable = list(sampleable_uids)
        if len(sampleable) < batch_size:
            return False
        if wait_elapsed_s >= float(self.cfg.max_stratify_wait_s) or self.cfg.max_stratify_wait_s <= 0.0:
            return False

        # Never wait if any sampleable group is at/above the off-policy eviction cliff
        if max_off_policy_threshold is not None:
            for uid in sampleable:
                p_step = prompt_steps.get(uid)
                if p_step is not None and (global_step - p_step + 1) >= max_off_policy_threshold:
                    return False

        # Count available sampleable groups per family vs target family quota
        if self.cfg.stratification_mode == "unimax_1level_epoch":
            fam_quota = self._compute_unimax_family_quotas(batch_size, global_step=global_step)
        else:
            stratum_quotas = self.compute_stratum_quotas(batch_size)
            fam_quota = defaultdict(int)
            for s, q in stratum_quotas.items():
                fam_quota[s.split(":", 1)[0]] += q

        avail_by_fam: dict[str, int] = defaultdict(int)
        for uid in sampleable:
            meta = self.inflight_uid_meta.get(uid)
            if meta:
                avail_by_fam[meta["family"]] += 1

        short_fams = {
            fam
            for fam, q in fam_quota.items()
            if (q - avail_by_fam.get(fam, 0)) >= int(self.cfg.soft_wait_min_shortfall)
        }
        if not short_fams:
            return False

        min_done = max(1, int(math.ceil(float(self.cfg.soft_wait_min_completed_frac) * max(1, rollout_n))))
        for uid, done_cnt in running_completed_sessions.items():
            if done_cnt < min_done:
                continue
            meta = self.inflight_uid_meta.get(uid)
            if meta and meta["family"] in short_fams:
                return True
        return False

    def select_batch_uids(
        self,
        *,
        sampleable_uids: Iterable[str],
        prompt_steps: Mapping[str, int],
        batch_size: int,
        global_step: int,
        max_off_policy_threshold: int | None = None,
    ) -> tuple[list[str], dict[str, Any]]:
        """Stage B batch assembly:
        Tier 1 (Staleness-Urgency Shield) -> Tier 2 (Stratified Quota Fill) ->
        Tier 3 (Oldest-First Backfill + Deficit Carryover).
        """
        if self.cfg.stratification_mode == "unimax_1level_epoch":
            return self._select_batch_uids_unimax(
                sampleable_uids=sampleable_uids,
                prompt_steps=prompt_steps,
                batch_size=batch_size,
                global_step=global_step,
                max_off_policy_threshold=max_off_policy_threshold,
            )

        self.global_steps = max(self.global_steps, int(global_step))
        sampleable_set = set(sampleable_uids)
        quotas = self.compute_stratum_quotas(batch_size)

        def _uid_stratum(uid: str) -> str:
            meta = self.inflight_uid_meta.get(uid)
            return str(meta["stratum"]) if meta else "unknown:medium"

        def _update_assembly_deficit(picked: Counter[str]) -> None:
            clamp = int(self.cfg.assembly_deficit_clamp)
            for s, q in quotas.items():
                fam = s.split(":", 1)[0]
                if self._is_zero_share_family(fam):
                    self.assembly_deficit[s] = 0
                    continue
                prev = int(self.assembly_deficit.get(s, 0))
                updated = prev + (int(q) - int(picked[s]))
                self.assembly_deficit[s] = max(-clamp, min(clamp, updated))

        def _fifo_key(u: str) -> tuple[int, int, str]:
            return (prompt_steps.get(u, 0), self._uid_dispatch_seq(u), u)

        if len(sampleable_set) <= batch_size:
            ordered = sorted(sampleable_set, key=_fifo_key)
            picked_by_stratum: Counter[str] = Counter(_uid_stratum(u) for u in ordered)
            _update_assembly_deficit(picked_by_stratum)
            stats = self._record_batch_stats(ordered, quotas, shield_picks=0)
            return ordered, stats

        selected: list[str] = []
        selected_set: set[str] = set()
        picked_by_stratum = Counter()

        # Tier 1 — Staleness-Urgency Shield (zero slow-tier drops!)
        # Fire Tier 1 staleness shield ONLY on the last-chance step (span >= threshold;
        # verl drops strictly when span > threshold). Earlier groups (span == threshold - 1)
        # are already prioritized inside their own family via oldest-(p_step, dispatch_seq) FIFO.
        shield_picks = 0
        if max_off_policy_threshold is not None:
            urgent = [
                uid
                for uid in sampleable_set
                if (global_step - prompt_steps.get(uid, global_step) + 1) >= max_off_policy_threshold
            ]
            urgent.sort(key=_fifo_key)
            for uid in urgent[:batch_size]:
                selected.append(uid)
                selected_set.add(uid)
                picked_by_stratum[_uid_stratum(uid)] += 1
                shield_picks += 1

        # Tier 2 — Stratified Quota Fill (with bounded [-1, +1] carryover adjustment)
        remaining = sampleable_set - selected_set
        by_stratum: dict[str, list[str]] = defaultdict(list)
        for uid in remaining:
            by_stratum[_uid_stratum(uid)].append(uid)
        for uids in by_stratum.values():
            uids.sort(key=_fifo_key)

        # Order positive-quota strata by largest carryover deficit first so compensated strata fill before cap;
        # zero-quota strata are never filled in Tier 2.
        stratum_order = sorted(
            (s for s, q in quotas.items() if int(q) > 0 and not self._is_zero_share_family(s.split(":", 1)[0])),
            key=lambda s: (-self.assembly_deficit.get(s, 0), -quotas[s], s),
        )
        for s in stratum_order:
            if len(selected) >= batch_size:
                break
            carry = max(-1, min(1, int(self.assembly_deficit.get(s, 0))))
            eff_target = max(0, int(quotas[s]) + carry)
            need = max(0, eff_target - picked_by_stratum[s])
            if need <= 0:
                continue
            avail = by_stratum.get(s, [])
            take = min(need, len(avail), batch_size - len(selected))
            for uid in avail[:take]:
                selected.append(uid)
                selected_set.add(uid)
                picked_by_stratum[s] += 1

        # Tier 3 — Bounded Backfill (oldest-first, deprioritizing stale zero-quota strata)
        if len(selected) < batch_size:
            def _tier3_sort_key(u: str) -> tuple[int, int, int, str]:
                s = _uid_stratum(u)
                fam = s.split(":", 1)[0]
                is_zero_quota = 1 if (quotas.get(s, 0) <= 0 or self._is_zero_share_family(fam)) else 0
                return (is_zero_quota, prompt_steps.get(u, 0), self._uid_dispatch_seq(u), u)

            leftover = sorted(sampleable_set - selected_set, key=_tier3_sort_key)
            for uid in leftover[: batch_size - len(selected)]:
                selected.append(uid)
                selected_set.add(uid)
                picked_by_stratum[_uid_stratum(uid)] += 1

        # Update persistent assembly_deficit clamped to [-clamp, +clamp]
        _update_assembly_deficit(picked_by_stratum)

        stats = self._record_batch_stats(selected, quotas, shield_picks=shield_picks)
        return selected, stats

    def _record_batch_stats(
        self,
        selected_uids: Sequence[str],
        quotas: Mapping[str, int],
        *,
        shield_picks: int,
    ) -> dict[str, Any]:
        n = max(1, len(selected_uids))
        fam_cnt: Counter[str] = Counter()
        hor_cnt: Counter[str] = Counter()
        for uid in selected_uids:
            meta = self.inflight_uid_meta.get(uid)
            if meta:
                fam_cnt[meta["family"]] += 1
                hor_cnt[meta["horizon_tier"]] += 1
        self.last_staleness_shield_picks = int(shield_picks)
        self.last_batch_family_shares = {f: fam_cnt.get(f, 0) / n for f in self._families}
        self.last_batch_horizon_shares = {h: hor_cnt.get(h, 0) / n for h in HORIZON_TIERS}
        return {
            "staleness_shield_picks": shield_picks,
            "family_counts": dict(fam_cnt),
            "horizon_counts": dict(hor_cnt),
            "quotas": dict(quotas),
        }

    # ------------------------------------------------------------------ #
    # W&B Telemetry Metrics (§5)
    # ------------------------------------------------------------------ #

    def get_logged_target_family_shares(self, batch_size: int | None = None) -> dict[str, float]:
        """Return actual active family target shares for telemetry (`curriculum/family_target_share/*`).

        Under `unimax_1level_epoch`, returns the normalized UniMax quotas (honoring `family_base_shares`).
        """
        if self.cfg.stratification_mode == "unimax_1level_epoch":
            bs = max(1, int(batch_size if batch_size is not None else self._last_batch_size))
            quotas = self._compute_unimax_family_quotas(bs, global_step=self.global_steps)
            tot = sum(int(v) for v in quotas.values())
            if tot > 0:
                return {f: float(quotas.get(f, 0)) / float(tot) for f in self._families}
        return self.get_effective_family_shares()

    def metrics(self) -> dict[str, float]:
        """Return flat float dictionary of W&B observability metrics."""
        state_counts = Counter(t.state for t in self.tasks.values())
        all_non_q = [t for t in self.tasks.values() if t.state != STATE_QUARANTINED]
        frontier = [t for t in self.tasks.values() if t.state == STATE_ACTIVE_FRONTIER]
        mean_all = sum(t.p_hat for t in all_non_q) / len(all_non_q) if all_non_q else 0.0
        seen_non_q = [t for t in all_non_q if t.n_seen > 0]
        matched_lift_all = (
            sum(t.p_hat - t.baseline_sr for t in seen_non_q) / len(seen_non_q)
            if seen_non_q
            else 0.0
        )
        recent_cut = max(0, int(self.global_steps) - 3)
        recent_lifts = [
            float(g[1]) - t.baseline_sr
            for t in seen_non_q
            for g in t.recent_groups
            if int(g[0]) >= recent_cut
        ]
        matched_lift_recent = (
            sum(recent_lifts) / len(recent_lifts) if recent_lifts else 0.0
        )

        out: dict[str, float] = {
            "curriculum/n_active_frontier": float(state_counts[STATE_ACTIVE_FRONTIER]),
            "curriculum/n_hard_staging": float(state_counts[STATE_HARD_STAGING]),
            "curriculum/n_retired_mastered": float(state_counts[STATE_RETIRED_MASTERED]),
            "curriculum/n_quarantined": float(state_counts[STATE_QUARANTINED]),
            "curriculum/mean_p_hat_frontier": (
                sum(t.p_hat for t in frontier) / len(frontier) if frontier else 0.0
            ),
            "curriculum/mean_p_hat_all": mean_all,
            "curriculum/overall_p_hat": mean_all,
            "curriculum/matched_lift_vs_s0": matched_lift_all,
            "curriculum/matched_lift_recent_vs_s0": matched_lift_recent,
            "curriculum/frontier_coverage": (
                sum(1 for t in frontier if t.n_seen > 0) / len(frontier) if frontier else 0.0
            ),
            "curriculum/promotions_total": float(self.counters["promotions_total"]),
            "curriculum/retirements_total": float(self.counters["retirements_total"]),
            "curriculum/reactivations_total": float(self.counters["reactivations_total"]),
            "curriculum/demotions_total": float(self.counters["demotions_total"]),
            "curriculum/quarantines_total": float(self.counters["quarantines_total"]),
            "curriculum/anomalies_flagged": float(self.counters["anomalies_flagged"]),
            "curriculum/total_observed_groups": float(self.counters["total_observed_groups"]),
            "curriculum/stratify_wait_s": float(self.last_stratify_wait_s),
            "curriculum/staleness_shield_picks": float(self.last_staleness_shield_picks),
        }

        # Per-family unfiltered EMA SR, mastered_frac, actual target shares & backpressure gauges
        eff_shares = self.get_logged_target_family_shares()
        mastered_fracs = self.get_family_mastered_fracs()
        for fam in self._families:
            ftasks = [
                self.tasks[tid]
                for tid in self._family_tasks.get(fam, ())
                if self.tasks[tid].state != STATE_QUARANTINED
            ]
            out[f"curriculum/sr_family/{fam}"] = (
                sum(t.p_hat for t in ftasks) / len(ftasks) if ftasks else 0.0
            )
            fseen = [t for t in ftasks if t.n_seen > 0]
            out[f"curriculum/matched_lift_family/{fam}"] = (
                sum(t.p_hat - t.baseline_sr for t in fseen) / len(fseen) if fseen else 0.0
            )
            frecent = [
                float(g[1]) - t.baseline_sr
                for t in fseen
                for g in t.recent_groups
                if int(g[0]) >= recent_cut
            ]
            out[f"curriculum/matched_lift_recent_family/{fam}"] = (
                sum(frecent) / len(frecent) if frecent else 0.0
            )
            out[f"curriculum/family_target_share/{fam}"] = float(eff_shares.get(fam, 0.0))
            out[f"curriculum/mastered_frac/{fam}"] = float(mastered_fracs.get(fam, 0.0))
            out[f"curriculum/ready_f/{fam}"] = float(self.last_ready_by_fam.get(fam, 0))
            out[f"curriculum/inflight_f/{fam}"] = float(self.last_inflight_by_fam.get(fam, 0.0))
            out[f"curriculum/keep_eff_f/{fam}"] = float(
                self.family_keep_eff.get(fam, self.cfg.keep_eff_init)
            )
            out[f"curriculum/backpressure_blocked_f/{fam}"] = float(
                self.last_backpressure_blocked_by_fam.get(fam, 0)
            )

        for fam, share in self.last_batch_family_shares.items():
            out[f"curriculum/batch_share/{fam}"] = float(share)
        for hor, share in self.last_batch_horizon_shares.items():
            out[f"curriculum/batch_share/{hor}"] = float(share)
        for fam, share in self.last_dispatched_family_shares.items():
            out[f"curriculum/dispatched_share/{fam}"] = float(share)

        if self.cfg.toggle_enable:
            period = max(1, int(self.cfg.toggle_period_steps))
            out["curriculum/toggle_phase"] = float((max(0, self.global_steps) // period) % 2)

        return out

    # ------------------------------------------------------------------ #
    # Atomic JSON Checkpoint Serialization (§3.6)
    # ------------------------------------------------------------------ #

    def to_dict(self, global_steps: int | None = None) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION_STATE,
            "global_steps": int(self.global_steps if global_steps is None else global_steps),
            "config": asdict(self.cfg),
            "rng_state": _rng_state_to_json(self.rng.getstate()),
            "dispatch_deficit": {k: float(v) for k, v in self.dispatch_deficit.items()},
            "assembly_deficit": {k: int(v) for k, v in self.assembly_deficit.items()},
            "family_active_deficit": {k: float(v) for k, v in self.family_active_deficit.items()},
            "family_assembly_deficit": {k: int(v) for k, v in self.family_assembly_deficit.items()},
            "family_epoch_queues": {k: list(v) for k, v in self.family_epoch_queues.items()},
            "role_deficit": {k: float(v) for k, v in self.role_deficit.items()},
            "family_role_deficit": {
                fam: {r: float(v) for r, v in rdef.items()}
                for fam, rdef in self.family_role_deficit.items()
            },
            "family_skill_counts": {
                fam: {sk: int(c) for sk, c in counts.items()}
                for fam, counts in self.family_skill_counts.items()
            },
            "family_learnability_ema": {k: float(v) for k, v in self.family_learnability_ema.items()},
            "family_keep_eff": {k: float(v) for k, v in self.family_keep_eff.items()},
            "family_keep_eff_obs": {k: int(v) for k, v in self.family_keep_eff_obs.items()},
            "next_dispatch_seq": int(self._next_dispatch_seq),
            "observed_uids": list(self._observed_uids.keys()),
            "inflight_uid_meta": {
                uid: dict(meta) for uid, meta in self.inflight_uid_meta.items()
            },
            "tasks": {tid: ts.to_dict() for tid, ts in sorted(self.tasks.items())},
            "counters": {k: int(v) for k, v in self.counters.items()},
            "last_stratify_wait_s": float(self.last_stratify_wait_s),
            "last_staleness_shield_picks": int(self.last_staleness_shield_picks),
        }

    def load_state_dict(self, data: Mapping[str, Any]) -> None:
        """Restore exact state into this `CurriculumEngine` instance (bit-exact RNG + EMA + deficits)."""
        ver = data.get("schema_version")
        if ver and ver != SCHEMA_VERSION_STATE:
            logger.warning("Loading curriculum state with schema_version=%s (expected %s)", ver, SCHEMA_VERSION_STATE)

        self.global_steps = int(data.get("global_steps", self.global_steps))
        if data.get("rng_state") is not None:
            self.rng.setstate(_rng_state_from_json(data["rng_state"]))

        saved_tasks = data.get("tasks") or {}
        skipped_missing = 0
        for tid, raw_ts in saved_tasks.items():
            if tid not in self.tasks:
                skipped_missing += 1
                continue
            saved_ts = TaskState.from_dict(raw_ts)
            cur_ts = self.tasks[tid]
            for f_name in TaskState.__dataclass_fields__:
                if f_name in TASK_CATALOG_METADATA_FIELDS:
                    continue
                val = getattr(saved_ts, f_name)
                if f_name == "recent_groups":
                    val = [list(g) for g in val]
                elif f_name == "passing_out_tokens":
                    val = [float(x) for x in val]
                setattr(cur_ts, f_name, val)
        if skipped_missing:
            logger.info(
                "load_state_dict: skipped %d saved task(s) absent from current dataset catalog.",
                skipped_missing,
            )
        self._rebuild_indices()

        def _is_zero_or_missing_stratum(stratum: str) -> bool:
            if stratum not in self._strata:
                return True
            fam = stratum.split(":", 1)[0]
            return self._is_zero_share_family(fam)

        self.dispatch_deficit = {s: 0.0 for s in self._strata}
        for s, v in (data.get("dispatch_deficit") or {}).items():
            if _is_zero_or_missing_stratum(s):
                if s in self.dispatch_deficit:
                    self.dispatch_deficit[s] = 0.0
                continue
            self.dispatch_deficit[s] = float(v)

        self.assembly_deficit = {s: 0 for s in self._strata}
        for s, v in (data.get("assembly_deficit") or {}).items():
            if _is_zero_or_missing_stratum(s):
                if s in self.assembly_deficit:
                    self.assembly_deficit[s] = 0
                continue
            self.assembly_deficit[s] = int(v)

        for r, v in (data.get("role_deficit") or {}).items():
            self.role_deficit[r] = float(v)

        self.family_role_deficit = {
            fam: {
                STATE_ACTIVE_FRONTIER: 0.0,
                STATE_HARD_STAGING: 0.0,
                STATE_RETIRED_MASTERED: 0.0,
            }
            for fam in self._families
        }
        saved_fam_role = data.get("family_role_deficit") or {}
        for fam, rdef in saved_fam_role.items():
            if fam not in self.family_role_deficit:
                continue
            if self._is_zero_share_family(fam):
                continue
            for r, v in (rdef or {}).items():
                self.family_role_deficit[fam][r] = float(v)

        saved_skills = data.get("family_skill_counts") or {}
        for fam, counts in saved_skills.items():
            self.family_skill_counts.setdefault(fam, {})
            for sk, c in counts.items():
                self.family_skill_counts[fam][sk] = int(c)

        saved_learn = data.get("family_learnability_ema") or {}
        for fam, val in saved_learn.items():
            self.family_learnability_ema[fam] = float(val)

        self.family_keep_eff = {fam: float(self.cfg.keep_eff_init) for fam in self._families}
        for fam, val in (data.get("family_keep_eff") or {}).items():
            if fam in self.family_keep_eff:
                self.family_keep_eff[fam] = float(val)

        self.family_keep_eff_obs = {fam: 0 for fam in self._families}
        for fam, val in (data.get("family_keep_eff_obs") or {}).items():
            if fam in self.family_keep_eff_obs:
                self.family_keep_eff_obs[fam] = int(val)

        self._next_dispatch_seq = int(data.get("next_dispatch_seq", self._next_dispatch_seq))

        self._observed_uids.clear()
        for uid in data.get("observed_uids") or []:
            self._observed_uids[str(uid)] = None
        while len(self._observed_uids) > int(self.cfg.max_observed_uids):
            self._observed_uids.popitem(last=False)

        self.inflight_uid_meta = {
            str(uid): dict(meta) for uid, meta in (data.get("inflight_uid_meta") or {}).items()
        }

        for k, v in (data.get("counters") or {}).items():
            self.counters[k] = int(v)

        self.last_stratify_wait_s = float(data.get("last_stratify_wait_s", 0.0))
        self.last_staleness_shield_picks = int(data.get("last_staleness_shield_picks", 0))

        self.family_active_deficit = {fam: 0.0 for fam in self._families}
        for fam, val in (data.get("family_active_deficit") or {}).items():
            if fam in self.family_active_deficit:
                self.family_active_deficit[fam] = float(val)
        self.family_assembly_deficit = {fam: 0 for fam in self._families}
        for fam, val in (data.get("family_assembly_deficit") or {}).items():
            if fam in self.family_assembly_deficit:
                self.family_assembly_deficit[fam] = int(val)

        saved_eq = data.get("family_epoch_queues")
        self.family_epoch_queues = {fam: [] for fam in self._families}
        if isinstance(saved_eq, Mapping) and any(saved_eq.values()):
            for fam, q in saved_eq.items():
                if fam in self.family_epoch_queues and isinstance(q, list):
                    self.family_epoch_queues[fam] = [str(tid) for tid in q if str(tid) in self.tasks]
        elif self.cfg.stratification_mode == "unimax_1level_epoch":
            for fam in self._families:
                act = [
                    tid
                    for tid in self._family_tasks.get(fam, ())
                    if self.tasks[tid].state == STATE_ACTIVE_FRONTIER
                ]
                act.sort(key=lambda tid: (int(self.tasks[tid].n_seen), self.rng.random()))
                self.family_epoch_queues[fam] = act

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CurriculumEngine":
        """Reconstruct a complete `CurriculumEngine` directly from serialized dict."""
        cfg = CurriculumConfig.from_dict(data.get("config"))
        tasks_map = data.get("tasks") or {}
        engine = cls(tasks_map, config=cfg)
        engine.load_state_dict(data)
        return engine

    def save_atomic(self, path: str | os.PathLike[str], global_steps: int | None = None) -> Path:
        """Atomically persist `curriculum_state.json` via temp file + fsync + os.replace."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f"{target.name}.tmp.{os.getpid()}")
        payload = json.dumps(self.to_dict(global_steps=global_steps), indent=2, sort_keys=True)
        with tmp.open("w", encoding="utf-8") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
        return target

    @classmethod
    def load_atomic(cls, path: str | os.PathLike[str]) -> "CurriculumEngine":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)


# --------------------------------------------------------------------------- #
# Heterogeneous Multi-Parquet Loader (Fixes P0 Trap #3 — Zero Arrow Concat!)
# --------------------------------------------------------------------------- #


def sanitize_rstack_extra_info(extra: dict[str, Any]) -> dict[str, Any]:
    """Prune Arrow union-struct `None` keys from heterogeneous LIBERO + RoboUniverse rows.

    When LIBERO and RoboUniverse rows are stored in a unified parquet, PyArrow forms the
    union of `extra_info.env.args.args` keys and fills absent backend-specific kwargs with
    `None`. Both `envs.libero.backend:make` and `rstack_env.backend:Backend.__init__` reject
    unknown keyword arguments, so stripping `None` values from `env.args.args`, `episode.options`,
    and `fleet.vars` guarantees 100% clean kwargs for every backend! Also pops `length_shaping`
    when `None` so validation rows remain strictly binary.
    """
    if not isinstance(extra, dict):
        return {}
    env = extra.get("env")
    if isinstance(env, dict):
        env_args = env.get("args")
        if isinstance(env_args, dict):
            inner = env_args.get("args")
            if isinstance(inner, dict):
                env_args["args"] = {k: v for k, v in inner.items() if v is not None}
    ep = extra.get("episode")
    if isinstance(ep, dict):
        opts = ep.get("options")
        if isinstance(opts, dict):
            ep["options"] = {k: v for k, v in opts.items() if v is not None}
    fleet = extra.get("fleet")
    if isinstance(fleet, dict):
        fvars = fleet.get("vars")
        if isinstance(fvars, dict):
            fleet["vars"] = {str(k): str(v) for k, v in fvars.items() if v is not None}
    if "length_shaping" in extra and extra["length_shaping"] is None:
        extra.pop("length_shaping", None)
    return extra


def load_heterogeneous_parquets(
    parquet_paths: Sequence[str | os.PathLike[str]],
    *,
    task_descriptions_path: str | os.PathLike[str] | None = None,
) -> tuple[list[list[dict[str, Any]]], dict[str, list[tuple[int, int]]], dict[str, dict[str, Any]]]:
    """Load N heterogeneous rstack parquets independently via pandas + native Python dicts.

    Avoids `datasets.concatenate_datasets` Arrow struct alignment crashes and `None`-key
    pollution between LIBERO (`extra_info.env.args.args = {libero, config, ...}`) and
    RoboUniverse-MuJoCo (`{tasks_root, external_tasks_root, mujoco_envs_root, ...}`).

    Returns:
        source_rows: list of per-file plain-Python row lists
        task_row_index: mapping `task_id -> [(source_idx, row_idx), ...]`
        task_catalog: mapping `task_id -> inferred metadata dict`
    """
    import pandas as pd

    desc_tasks: dict[str, dict[str, Any]] = {}
    if task_descriptions_path:
        dp = Path(task_descriptions_path)
        if dp.is_file():
            raw_desc = json.loads(dp.read_text(encoding="utf-8"))
            desc_tasks = dict(raw_desc.get("tasks") or raw_desc)

    source_rows: list[list[dict[str, Any]]] = []
    task_row_index: dict[str, list[tuple[int, int]]] = defaultdict(list)
    task_catalog: dict[str, dict[str, Any]] = {}

    for src_idx, path in enumerate(parquet_paths):
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Source parquet not found: {p}")
        df = pd.read_parquet(p)
        file_rows: list[dict[str, Any]] = []
        for row_idx, rec in enumerate(df.to_dict(orient="records")):
            plain_row = to_plain(rec)
            extra = plain_row.get("extra_info")
            if not isinstance(extra, dict):
                extra = {}
            else:
                extra = sanitize_rstack_extra_info(extra)
            plain_row["extra_info"] = extra

            ep = extra.get("episode") if isinstance(extra.get("episode"), dict) else {}
            task_id = str(ep.get("task") or "")
            if not task_id:
                prompt = plain_row.get("prompt")
                if isinstance(prompt, list) and prompt and isinstance(prompt[0], dict):
                    task_id = str(prompt[0].get("content") or "")
            if not task_id:
                task_id = f"src{src_idx}_row{row_idx}"

            ds = str(plain_row.get("data_source") or "")
            suite = ds.split("/", 1)[1] if ds.startswith("rstack/") else ds
            budget = effective_budget_from_extra(extra)
            wall_limit = ep.get("wall_limit")

            file_rows.append(plain_row)
            task_row_index[task_id].append((src_idx, row_idx))

            if task_id not in task_catalog:
                meta = infer_task_metadata(
                    task_id,
                    suite=suite,
                    budget=budget,
                    desc_entry=desc_tasks.get(task_id),
                )
                meta["suite"] = suite
                if wall_limit is not None:
                    meta["base_wall_limit"] = float(wall_limit)
                task_catalog[task_id] = meta

        source_rows.append(file_rows)

    return source_rows, dict(task_row_index), task_catalog


def _resolve_filter_groups_metric_from_config(config: Any) -> str | None:
    """Mirror `PPOTrainer._resolve_filter_groups_metric` (trainer_base.py:150-175).

    Fixes P0 Trap #2: `trainer_base.py:134` sets `filter_groups_metric = None` whenever
    `custom_sampler` is configured. Calling this inside `CurriculumStreamingDataloaderAsync.__init__`
    restores DAPO zero-variance eviction & W&B `raw_mean`/`ev0`/`ev1`/`keep_ratio` with zero
    `verl` core edits.
    """
    alg = getattr(config, "algorithm", None)
    if alg is None:
        return None
    filter_groups = alg.get("filter_groups", None) if hasattr(alg, "get") else getattr(alg, "filter_groups", None)
    if filter_groups is None:
        return None
    enabled = bool(
        filter_groups.get("enable", False) if hasattr(filter_groups, "get") else getattr(filter_groups, "enable", False)
    )
    if not enabled:
        return None
    metric = filter_groups.get("metric", None) if hasattr(filter_groups, "get") else getattr(filter_groups, "metric", None)
    if not metric:
        raise ValueError("algorithm.filter_groups.metric must be set when group filtering is enabled")

    # Validate streaming reward path (identical assertion to trainer_base.py:161-167)
    reward_cfg = getattr(config, "reward", None)
    reward_model = getattr(reward_cfg, "reward_model", None) if reward_cfg is not None else None
    if reward_model is not None:
        rm_enable = bool(
            reward_model.get("enable", False) if hasattr(reward_model, "get") else getattr(reward_model, "enable", False)
        )
        rm_pool = bool(
            reward_model.get("enable_resource_pool", False)
            if hasattr(reward_model, "get")
            else getattr(reward_model, "enable_resource_pool", False)
        )
        assert (not rm_enable) or rm_pool, (
            "algorithm.filter_groups requires the reward metric at sampling time: use rule-based reward or "
            "reward.reward_model.enable_resource_pool=True."
        )
    return str(metric)


def _normalize_path_list(val: Any) -> list[str]:
    """Normalize a string, JSON-encoded list string, list, or OmegaConf ListConfig into list[str]."""
    if val is None:
        return []
    plain = to_plain(val)
    if isinstance(plain, str):
        s = plain.strip()
        if s.startswith("[") and s.endswith("]"):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    return [str(x) for x in parsed if str(x).strip()]
            except json.JSONDecodeError:
                pass
        if "," in s and not os.path.exists(s):
            return [part.strip() for part in s.split(",") if part.strip()]
        return [s] if s else []
    if isinstance(plain, (list, tuple)):
        return [str(x) for x in plain if str(x).strip()]
    return [str(plain)]


# --------------------------------------------------------------------------- #
# Layer 2: `verl` V1 `CurriculumStreamingDataloaderAsync`
# --------------------------------------------------------------------------- #

try:
    import numpy as np
    import torch
    from torch.utils.data import Dataset as _TorchDataset
    import transfer_queue as tq
    from verl.trainer.ppo.v1 import tq_schema
    from verl.trainer.ppo.v1.streaming_dataloader import (
        FILTER_GROUPS_REWARD_METRIC,
        StreamingDataloaderAsync,
        resolve_gen_batch_size,
    )
    from verl.trainer.utils.skip import SkipManager
    from verl.utils.dataset.rl_dataset import collate_fn
    from verl.utils.tensor import tensordict_utils as tu

    _HAS_VERL = True
except ImportError:  # pragma: no cover - pure-Python environments without verl
    _HAS_VERL = False
    _TorchDataset = object  # type: ignore[misc,assignment]


if _HAS_VERL:

    class HeterogeneousParquetRLHFDataset(_TorchDataset):
        """Drop-in `RLHFDataset` replacement (`data.custom_cls`) for heterogeneous rstack parquets.

        Loads one or multiple parquet files via `pandas.read_parquet` + plain Python dicts +
        `sanitize_rstack_extra_info`, completely avoiding:
          1. `datasets.concatenate_datasets` Arrow struct mismatch crashes across LIBERO + RU;
          2. Arrow union-struct `None`-key pollution into `envs.libero.backend:make(**args)` /
             `rstack_env.backend:make(**args)`.
        """

        def __init__(
            self,
            data_files: str | list[str],
            tokenizer: Any,
            config: Any,
            processor: Any = None,
            max_samples: int = -1,
        ) -> None:
            del tokenizer, processor
            import pandas as pd

            self.data_files = _normalize_path_list(data_files)
            self.config = config
            self.prompt_key = (
                config.get("prompt_key", "prompt")
                if hasattr(config, "get")
                else getattr(config, "prompt_key", "prompt")
            )
            self.max_samples = int(max_samples) if max_samples is not None else -1

            rows: list[dict[str, Any]] = []
            for path in self.data_files:
                p = Path(path)
                if not p.is_file():
                    raise FileNotFoundError(f"Dataset parquet not found: {p}")
                df = pd.read_parquet(p)
                for rec in df.to_dict(orient="records"):
                    row = to_plain(rec)
                    row["extra_info"] = sanitize_rstack_extra_info(row.get("extra_info") or {})
                    rows.append(row)

            if self.max_samples > 0 and self.max_samples < len(rows):
                shuffle = bool(config.get("shuffle", False)) if hasattr(config, "get") else False
                seed = config.get("seed", None) if hasattr(config, "get") else None
                if shuffle:
                    rng = np.random.default_rng(seed)
                    idx = rng.choice(len(rows), size=self.max_samples, replace=False)
                    rows = [rows[int(i)] for i in idx]
                else:
                    rows = rows[: self.max_samples]

            self.rows = rows

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, item: int) -> dict[str, Any]:
            row_dict = copy.deepcopy(self.rows[item])
            raw_prompt = row_dict.get(self.prompt_key)
            if raw_prompt is None:
                ep = (row_dict.get("extra_info") or {}).get("episode") or {}
                raw_prompt = [{"role": "user", "content": str(ep.get("task") or f"row_{item}")}]
            row_dict["raw_prompt"] = copy.deepcopy(raw_prompt)
            row_dict["dummy_tensor"] = torch.tensor([0], dtype=torch.uint8)
            extra = row_dict.get("extra_info")
            if not isinstance(extra, dict):
                extra = {}
                row_dict["extra_info"] = extra
            row_dict["index"] = extra.get("index", item)
            row_dict["tools_kwargs"] = extra.get("tools_kwargs", {})
            row_dict["interaction_kwargs"] = extra.get("interaction_kwargs", {})
            return row_dict


class _CurriculumDataLoaderStub:
    """Minimal stateful dataloader adapter so `StreamingDataloaderAsync`'s `data.pt`
    save/load hooks succeed cleanly alongside `curriculum_state.json`."""

    def __init__(self, owner: Any) -> None:
        self._owner = owner

    def state_dict(self) -> dict[str, Any]:
        return {
            "curriculum_sampler": True,
            "global_steps": int(getattr(self._owner, "global_steps", 0)),
            "total_dispatched": int(self._owner.curriculum.counters.get("total_dispatched", 0)),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        # Full state is restored from `curriculum_state.json`; keep stub idempotent.
        del state


if _HAS_VERL:

    class CurriculumStreamingDataloaderAsync(StreamingDataloaderAsync):
        """`verl` V1 async dataloader integrating `CurriculumEngine` with zero `verl` core edits.

        Instantiated via Hydra:
            +trainer.v1.sampler.custom_sampler.path=/path/to/rstack_curriculum_sampler.py
            +trainer.v1.sampler.custom_sampler.name=CurriculumStreamingDataloaderAsync
            +trainer.v1.sampler.sampler_kwargs.difficulty_profile=/path/to/difficulty_profile.json
            +trainer.v1.sampler.sampler_kwargs.source_parquets='[".../libero.parquet",".../ru.parquet"]'
        """

        def __init__(
            self,
            *,
            config,
            tokenizer,
            processor,
            llm_client=None,
            teacher_client=None,
            reward_loop_worker_handles=None,
            filter_groups_metric: str | None = None,
        ):
            # P0 Trap #2 Fix: `trainer_base.py:134` passes `filter_groups_metric=None` whenever
            # `custom_sampler` is set. Re-resolve directly from `config.algorithm.filter_groups`.
            resolved_metric = (
                filter_groups_metric
                if filter_groups_metric is not None
                else _resolve_filter_groups_metric_from_config(config)
            )
            if filter_groups_metric is None and resolved_metric is not None:
                logger.info(
                    "[CurriculumStreamingDataloaderAsync] Restored filter_groups_metric=%r "
                    "(bypassing trainer_base.py:134 custom_sampler suppression).",
                    resolved_metric,
                )

            # Capture sampler_kwargs early because `super().__init__` invokes
            # `_build_train_dataloader` BEFORE `_init_replay_state` assigns `self.sampler_kwargs`.
            sampler_cfg = config.trainer.v1.sampler
            raw_sk = sampler_cfg.get("sampler_kwargs", None) if hasattr(sampler_cfg, "get") else getattr(sampler_cfg, "sampler_kwargs", None)
            self._sampler_kwargs_dict: dict[str, Any] = to_plain(raw_sk) if raw_sk is not None else {}
            self._stratify_wait_start: float | None = None

            super().__init__(
                config=config,
                tokenizer=tokenizer,
                processor=processor,
                llm_client=llm_client,
                teacher_client=teacher_client,
                reward_loop_worker_handles=reward_loop_worker_handles,
                filter_groups_metric=resolved_metric,
            )

        # ------------------------------------------------------------------ #
        # P0 Trap #3 Fix: Independent Multi-Parquet Loading (Zero Arrow Concat)
        # ------------------------------------------------------------------ #

        def _build_train_dataloader(self, tokenizer, processor) -> None:
            del tokenizer, processor
            config = self.config
            sk = getattr(self, "_sampler_kwargs_dict", None) or {}

            source_parquets = _normalize_path_list(sk.get("source_parquets"))
            if not source_parquets:
                source_parquets = _normalize_path_list(config.data.train_files)
            if not source_parquets:
                raise ValueError(
                    "CurriculumStreamingDataloaderAsync requires source parquets via "
                    "sampler_kwargs.source_parquets or data.train_files."
                )

            task_desc_path = sk.get("task_descriptions")
            self._source_rows, self._task_row_index, task_catalog = load_heterogeneous_parquets(
                source_parquets,
                task_descriptions_path=task_desc_path,
            )

            # Build CurriculumConfig from optional file + inline sampler_kwargs overrides
            cfg_dict: dict[str, Any] = {}
            cfg_path = sk.get("curriculum_config")
            if cfg_path:
                cfg_dict.update(_load_yaml_or_json(cfg_path))
            # Allow direct Hydra overrides under sampler_kwargs (e.g. anomaly_mode, adaptive_family_mixing, etc.)
            valid_cfg_keys = set(CurriculumConfig.__dataclass_fields__.keys())
            for k, v in sk.items():
                if k in valid_cfg_keys and v is not None:
                    cfg_dict[k] = v
            if "seed" not in cfg_dict and config.data.get("seed", None) is not None:
                cfg_dict["seed"] = int(config.data.seed)
            if "anomaly_log_path" not in cfg_dict:
                default_dir = config.trainer.get("default_local_dir", None)
                if default_dir:
                    cfg_dict["anomaly_log_path"] = os.path.join(str(default_dir), "curriculum_anomalies.jsonl")

            curriculum_cfg = CurriculumConfig.from_dict(cfg_dict)
            self.curriculum = CurriculumEngine(
                tasks=task_catalog,
                difficulty_profile=sk.get("difficulty_profile"),
                config=curriculum_cfg,
            )
            self.curriculum._last_batch_size = int(config.data.train_batch_size)

            self.gen_batch_size = resolve_gen_batch_size(config)
            self.train_dataset_size = sum(len(rows) for rows in self._source_rows)
            self.steps_per_epoch = max(1, self.train_dataset_size // int(config.data.train_batch_size))
            self.train_dataloader = _CurriculumDataLoaderStub(self)
            self.train_dataloader_it = None

            logger.info(
                "[CurriculumStreamingDataloaderAsync] Loaded %d source parquets (%d rows, %d tasks, "
                "states: frontier=%d hard=%d retired=%d quarantined=%d).",
                len(source_parquets),
                self.train_dataset_size,
                len(self.curriculum.tasks),
                int(self.curriculum.metrics()["curriculum/n_active_frontier"]),
                int(self.curriculum.metrics()["curriculum/n_hard_staging"]),
                int(self.curriculum.metrics()["curriculum/n_retired_mastered"]),
                int(self.curriculum.metrics()["curriculum/n_quarantined"]),
            )

        # ------------------------------------------------------------------ #
        # Stage A Dispatch Hook: `_next_train_batch`
        # ------------------------------------------------------------------ #

        def _build_rlhf_sample(self, item: DispatchPlanItem) -> dict[str, Any]:
            pool = self._task_row_index[item.task_id]
            src_idx, row_idx = pool[item.seed_cursor % len(pool)]
            base_row = self._source_rows[src_idx][row_idx]
            row_dict = copy.deepcopy(base_row)

            # Match `RLHFDataset.__getitem__` contract (`rl_dataset.py:386-411`)
            prompt_key = self.config.data.get("prompt_key", "prompt")
            raw_prompt = row_dict.get(prompt_key)
            if raw_prompt is None:
                raw_prompt = [{"role": "user", "content": item.task_id}]
            row_dict["raw_prompt"] = copy.deepcopy(raw_prompt)
            row_dict["dummy_tensor"] = torch.tensor([0], dtype=torch.uint8)

            extra = row_dict.get("extra_info")
            if not isinstance(extra, dict):
                extra = {}
                row_dict["extra_info"] = extra

            # v12: Unwrap rgbd_realism_seed monotonically from seed_cursor (all families)
            # and unwrap episode.seed monotonically for non-LIBERO families (obj_pose_rand),
            # while keeping LIBERO episode.seed strictly from the train parquet pool!
            if getattr(self.curriculum.cfg, "unwrap_seed_cursor", True):
                ep = extra.get("episode")
                if not isinstance(ep, dict):
                    ep = {}
                    extra["episode"] = ep
                opts = ep.get("options")
                if not isinstance(opts, dict):
                    opts = {}
                    ep["options"] = opts
                opts["rgbd_realism_seed"] = int(item.seed_cursor)

                is_libero = (
                    item.family == "libero_franka"
                    or item.family.startswith("libero")
                    or item.task_id.startswith("libero_")
                )
                if not is_libero:
                    ep["seed"] = int(item.seed_cursor)

            # Optional P1 calibrated per-task straggler wall_limit
            if item.calibrated_wall_limit is not None:
                ep = extra.get("episode")
                if isinstance(ep, dict):
                    ep["wall_limit"] = float(item.calibrated_wall_limit)

            # Optional P1 Kimi K2.5 Toggle conditional length-budget metadata hook
            if item.toggle_budget is not None:
                extra["toggle_length_budget"] = dict(item.toggle_budget)

            row_dict["index"] = extra.get("index", row_idx)
            row_dict["tools_kwargs"] = extra.get("tools_kwargs", {})
            row_dict["interaction_kwargs"] = extra.get("interaction_kwargs", {})
            return row_dict

        def _build_batch_from_plan(self, plan: Sequence[DispatchPlanItem]):
            if not plan:
                return None
            samples: list[dict[str, Any]] = []
            uids: list[str] = []
            for item in plan:
                sample = self._build_rlhf_sample(item)
                uid = str(uuid.uuid4())
                samples.append(sample)
                uids.append(uid)
                self.curriculum.register_inflight(
                    uid,
                    task_id=item.task_id,
                    stratum=item.stratum,
                    role=item.role,
                    dispatch_step=int(self.global_steps),
                )

            # Normalize top-level keys across heterogeneous parquets before collate_fn
            all_keys = set().union(*(s.keys() for s in samples))
            for s in samples:
                for k in all_keys:
                    if k not in s:
                        s[k] = None

            batch_dict = collate_fn(samples)
            batch_dict["uid"] = np.array(uids, dtype=object)
            batch = tu.get_tensordict(batch_dict)
            tu.assign_non_tensor_data(batch, "global_steps", self.global_steps)
            return batch

        def _next_train_batch(self, num_prompts: int):
            if num_prompts <= 0 or num_prompts % self.gen_batch_size != 0:
                raise ValueError(
                    f"num_prompts ({num_prompts}) must be a positive multiple of "
                    f"gen_batch_size ({self.gen_batch_size})"
                )

            plan = self.curriculum.plan_dispatch(
                num_prompts=num_prompts,
                batch_size=int(self.config.data.train_batch_size),
                global_step=int(self.global_steps),
            )
            return self._build_batch_from_plan(plan)

        def _next_train_batch_for_families(self, family_slots: Sequence[str]):
            if not family_slots:
                return None
            plan = self.curriculum.plan_dispatch_for_families(
                family_slots,
                batch_size=int(self.config.data.train_batch_size),
                global_step=int(self.global_steps),
            )
            return self._build_batch_from_plan(plan)

        def _live_family_inventory(self) -> tuple[Counter[str], dict[str, float]]:
            """Compute exact live `(ready_post_dapo, effective_inflight)` counts per family from TQ snapshot."""
            dapo_cache = self._dapo_classification_cache["train"]
            ready_by_fam: Counter[str] = Counter()
            for uid in self.finished_keys["train"]:
                if self.filter_groups_metric is not None and dapo_cache.get(uid) is not None:
                    continue
                meta = self.curriculum.inflight_uid_meta.get(uid)
                if meta:
                    ready_by_fam[meta["family"]] += 1

            terminal_sessions = self.finished_session_keys["train"] | self.failure_session_keys["train"]
            done_by_uid = Counter(tq_schema.uid_of(k) for k in terminal_sessions)
            n = max(1, int(getattr(self, "default_rollout_n", 8)))
            inflight_by_fam: dict[str, float] = defaultdict(float)
            for uid in self.pending_keys["train"] | self.running_keys["train"]:
                meta = self.curriculum.inflight_uid_meta.get(uid)
                if meta:
                    rem_frac = max(0.0, float(n - done_by_uid[uid])) / float(n)
                    inflight_by_fam[meta["family"]] += rem_frac
            return ready_by_fam, inflight_by_fam

        def _refill_to_watermark(self) -> int:
            """v12 Design A: Per-Family Backpressure-Coupled Dispatch (MiMo-V2.6 Sample Mixer).

            Dispatches family `f` ONLY when `R_f < R_f_max` AND `R_f + r_f * I_f < C_f`,
            while respecting global `watermark_sessions` and `max_outstanding_groups`.
            When all families are at or above their backpressure cap, dispatches `0` prompts
            cleanly without setting `_wakeup` (zero busy-wait spin).
            """
            if not getattr(self.curriculum.cfg, "per_family_backpressure_enable", False):
                return super()._refill_to_watermark()
            if self.input_exhausted:
                return 0
            skip = SkipManager.skip_instances.get("rollout_tq")
            if skip is not None and skip.is_enabled() and skip.is_async_replay_step(self.global_steps):
                return 0

            free_slots = max(0, self.watermark_sessions - self.unfinished_session_count("train", self.default_rollout_n))
            max_prompts = free_slots // self.default_rollout_n
            if self.max_outstanding_groups is not None:
                max_prompts = min(
                    max_prompts,
                    max(0, self.max_outstanding_groups - self.outstanding_group_count("train")),
                )

            ready_by_fam, inflight_by_fam = self._live_family_inventory()
            fam_slots = self.curriculum.compute_backpressure_family_plan(
                ready_by_fam=ready_by_fam,
                inflight_by_fam=inflight_by_fam,
                max_prompts=max_prompts,
                batch_size=int(self.config.data.train_batch_size),
                global_step=int(self.global_steps),
            )
            if not fam_slots:
                return 0
            batch = self._next_train_batch_for_families(fam_slots)
            if batch is None or len(batch) == 0:
                return 0
            return self._submit_batch_to_rollout(batch, "train")

        # ------------------------------------------------------------------ #
        # Unfiltered Pre-Eviction Curriculum Observation (`_dapo_filtered_keys`)
        # ------------------------------------------------------------------ #

        def _extract_trajectory_fields_batched(
            self, partition_id: str, traj_keys: list[str]
        ) -> tuple[list[Any], list[Any], list[Any]]:
            """Perform ONE single batched TransferQueue fetch for `["rm_scores", "extra_fields", "num_turns"]`."""
            if not traj_keys:
                return [], [], []
            try:
                td = tq.kv_batch_get(
                    keys=traj_keys,
                    partition_id=partition_id,
                    select_fields=["rm_scores", "extra_fields", "num_turns"],
                )
            except Exception:
                # Defensive fallback if a minimal TQ mock lacks `num_turns`
                td = tq.kv_batch_get(
                    keys=traj_keys,
                    partition_id=partition_id,
                    select_fields=["rm_scores", "extra_fields"],
                )

            rm_scores = list(td["rm_scores"]) if "rm_scores" in td else [None] * len(traj_keys)
            extra_fields = list(td["extra_fields"]) if "extra_fields" in td else [{}] * len(traj_keys)
            num_turns = list(td["num_turns"]) if "num_turns" in td else [None] * len(traj_keys)
            return rm_scores, extra_fields, num_turns

        @staticmethod
        def _unwrap_extra(val: Any) -> dict[str, Any]:
            raw = getattr(val, "data", val)
            return raw if isinstance(raw, dict) else {}

        @staticmethod
        def _unwrap_scalar(val: Any) -> float | None:
            if val is None:
                return None
            raw = getattr(val, "data", val)
            if isinstance(raw, torch.Tensor):
                return float(raw.sum().item()) if raw.numel() > 1 else float(raw.item())
            try:
                return float(raw)
            except (TypeError, ValueError):
                return None

        def _dapo_filtered_keys(self, partition_id: str) -> tuple[set[str], Counter]:
            """Observe 100% unfiltered newly finished groups BEFORE DAPO/stale eviction,
            and classify zero-variance groups for standard DAPO filtering."""
            if partition_id == "val":
                return set(), Counter()

            finished_uids = self.finished_keys[partition_id]
            cache = self._dapo_classification_cache[partition_id]
            for uid in cache.keys() - finished_uids:
                del cache[uid]

            dapo_enabled = self.filter_groups_metric is not None
            new_dapo_uids = (finished_uids - cache.keys()) if dapo_enabled else set()
            unobserved_uids = finished_uids - self.curriculum.observed_uids
            fetch_uids = new_dapo_uids | unobserved_uids

            traj_keys = [k for k in self.partitions[partition_id] if tq_schema.uid_of(k) in fetch_uids]
            use_reward = self.filter_groups_metric == FILTER_GROUPS_REWARD_METRIC

            dapo_metrics_by_uid: dict[str, list[float]] = defaultdict(list)
            raw_rewards_by_uid: dict[str, list[float]] = defaultdict(list)
            calls_by_uid: dict[str, list[float | None]] = defaultdict(list)
            steps_by_uid: dict[str, list[float | None]] = defaultdict(list)
            toks_by_uid: dict[str, list[float | None]] = defaultdict(list)
            walls_by_uid: dict[str, list[float | None]] = defaultdict(list)
            errors_by_uid: dict[str, list[bool]] = defaultdict(list)
            rl_cuts_by_uid: dict[str, list[bool]] = defaultdict(list)
            run_dirs_by_uid: dict[str, list[str]] = defaultdict(list)

            missing_uids = (new_dapo_uids - {tq_schema.uid_of(k) for k in traj_keys}) if dapo_enabled else set()

            if traj_keys:
                rm_list, extra_list, turns_list = self._extract_trajectory_fields_batched(partition_id, traj_keys)
                for key, rm_val, extra_val, turns_val in zip(
                    traj_keys, rm_list, extra_list, turns_list, strict=True
                ):
                    uid = tq_schema.uid_of(key)
                    extra = self._unwrap_extra(extra_val)
                    reward_info = extra.get("reward_extra_info")
                    if not isinstance(reward_info, dict):
                        reward_info = {}
                    rm_scalar = self._unwrap_scalar(rm_val)

                    # 1. DAPO metric extraction (exact match to streaming_dataloader.py:625-634)
                    if dapo_enabled and uid in new_dapo_uids:
                        if use_reward:
                            if rm_scalar is None:
                                missing_uids.add(uid)
                            else:
                                dapo_metrics_by_uid[uid].append(rm_scalar)
                        else:
                            if self.filter_groups_metric not in reward_info:
                                missing_uids.add(uid)
                            else:
                                dapo_metrics_by_uid[uid].append(float(reward_info[self.filter_groups_metric]))

                    # 2. Unfiltered curriculum telemetry (always unshaped raw_reward!)
                    if uid in unobserved_uids:
                        if "raw_reward" in reward_info and reward_info["raw_reward"] is not None:
                            rr = float(reward_info["raw_reward"])
                        elif "raw_reward" in extra and extra["raw_reward"] is not None:
                            rr = float(extra["raw_reward"])
                        elif rm_scalar is not None:
                            rr = float(rm_scalar)
                        else:
                            rr = 0.0
                        raw_rewards_by_uid[uid].append(rr)

                        nt = self._unwrap_scalar(turns_val)
                        calls_by_uid[uid].append((nt / 2.0) if nt is not None else None)
                        sim_s = extra.get("sim_steps")
                        steps_by_uid[uid].append(float(sim_s) if sim_s is not None else None)
                        tot_tok = extra.get("total_out_tokens")
                        toks_by_uid[uid].append(float(tot_tok) if tot_tok is not None else None)
                        w_val = extra.get("wall_s", extra.get("wall"))
                        walls_by_uid[uid].append(float(w_val) if w_val is not None else None)
                        errors_by_uid[uid].append(str(extra.get("end") or "") == "lost")
                        rl_cuts_by_uid[uid].append("rl_cut_stop" in str(extra.get("reason") or ""))
                        run_dirs_by_uid[uid].append(str(extra.get("run_dir") or ""))

            # Feed unfiltered outcomes into CurriculumEngine BEFORE DAPO eviction
            for uid in sorted(unobserved_uids):
                task_id = self.curriculum.get_inflight_task_id(uid)
                if task_id is None:
                    continue
                self.curriculum.observe_group(
                    uid=uid,
                    task_id=task_id,
                    raw_rewards=raw_rewards_by_uid.get(uid, ()),
                    global_step=int(self.global_steps),
                    calls=calls_by_uid.get(uid),
                    sim_steps=steps_by_uid.get(uid),
                    out_tokens=toks_by_uid.get(uid),
                    wall_s=walls_by_uid.get(uid),
                    error_flags=errors_by_uid.get(uid),
                    rl_cut_flags=rl_cuts_by_uid.get(uid),
                    run_dirs=run_dirs_by_uid.get(uid),
                    expected_n=int(getattr(self, "default_rollout_n", 8)),
                )

            if not dapo_enabled:
                return set(), Counter()

            if missing_uids:
                raise RuntimeError(
                    f"Finished groups are missing DAPO metric {self.filter_groups_metric!r}: {sorted(missing_uids)[:5]}"
                )

            for uid in new_dapo_uids:
                values = dapo_metrics_by_uid[uid]
                cache[uid] = float(values[0]) if len(values) > 1 and float(np.std(values)) == 0.0 else None

            filtered = {uid: reward for uid, reward in cache.items() if reward is not None}
            return set(filtered), Counter(filtered.values())

        def _terminal_eviction_reasons(
            self, global_steps: int, partition_id: str
        ) -> tuple[set[str], set[str], set[str], Counter]:
            stale_uids, dapo_uids, failed_uids, dapo_counts = super()._terminal_eviction_reasons(
                global_steps, partition_id
            )
            # Also report complete PROMPT_FAILURE groups as error draws to the broken-task quarantine detector
            if partition_id == "train" and failed_uids:
                n = int(getattr(self, "default_rollout_n", 8))
                for uid in sorted(failed_uids - self.curriculum.observed_uids):
                    task_id = self.curriculum.get_inflight_task_id(uid)
                    if task_id is not None:
                        self.curriculum.observe_group(
                            uid=uid,
                            task_id=task_id,
                            raw_rewards=[],
                            global_step=int(global_steps),
                            error_flags=[True] * n,
                            expected_n=n,
                        )
            return stale_uids, dapo_uids, failed_uids, dapo_counts

        # ------------------------------------------------------------------ #
        # Stage B Batch Assembly, Soft-Wait, Metrics & Lifecycle Cleanup
        # ------------------------------------------------------------------ #

        def _has_enough_samples(
            self, global_steps: int, partition_id: str, batch_size: int, sampleable_keys: set[str]
        ) -> bool:
            ready = super()._has_enough_samples(global_steps, partition_id, batch_size, sampleable_keys)
            if not ready:
                self._stratify_wait_start = None
                return False
            if partition_id != "train" or batch_size <= 0:
                return True

            now = time.monotonic()
            if self._stratify_wait_start is None:
                self._stratify_wait_start = now
            elapsed = now - self._stratify_wait_start

            terminal_sessions = self.finished_session_keys[partition_id] | self.failure_session_keys[partition_id]
            done_by_uid = Counter(tq_schema.uid_of(k) for k in terminal_sessions)
            running_progress = {uid: done_by_uid[uid] for uid in self.running_keys[partition_id]}

            if self.curriculum.should_soft_wait(
                sampleable_uids=sampleable_keys,
                running_completed_sessions=running_progress,
                prompt_steps=self.prompt_global_steps[partition_id],
                batch_size=batch_size,
                global_step=int(global_steps),
                max_off_policy_threshold=self.max_off_policy_threshold,
                wait_elapsed_s=elapsed,
                rollout_n=int(getattr(self, "default_rollout_n", 8)),
            ):
                return False

            self.curriculum.last_stratify_wait_s = elapsed
            self._stratify_wait_start = None
            return True

        def _select_prompt_uids(
            self, partition_id: str, sampleable_keys: set[str], batch_size: int
        ) -> tuple[list[str], dict[str, dict], dict[str, int]]:
            if partition_id != "train":
                return super()._select_prompt_uids(partition_id, sampleable_keys, batch_size)
            prompt_steps = dict(self.prompt_global_steps[partition_id])
            partition_snapshot = dict(self.partitions[partition_id])
            selected_uids, _ = self.curriculum.select_batch_uids(
                sampleable_uids=sampleable_keys,
                prompt_steps=prompt_steps,
                batch_size=batch_size,
                global_step=int(self.global_steps),
                max_off_policy_threshold=self.max_off_policy_threshold,
            )
            self._stratify_wait_start = None
            return selected_uids, partition_snapshot, prompt_steps

        def materialize_sampleable(
            self, global_steps: int, partition_id: str, sampleable_keys: set[str], batch_size: int
        ):
            batch = super().materialize_sampleable(global_steps, partition_id, sampleable_keys, batch_size)
            if partition_id == "train":
                ready_by_fam, inflight_by_fam = self._live_family_inventory()
                for fam in self.curriculum._families:
                    self.curriculum.last_ready_by_fam[fam] = int(ready_by_fam.get(fam, 0))
                    self.curriculum.last_inflight_by_fam[fam] = float(inflight_by_fam.get(fam, 0.0))
                # Inject gauge metrics EXACTLY ONCE per consumed batch (right before
                # `_serve_request` snapshots `self._pending_metrics` into `out_metrics`),
                # avoiding `_accumulate_eviction_metrics` summing gauges across background polls!
                self._pending_metrics.update(self.curriculum.metrics())
            return batch

        def _materialize_batch(
            self, partition_id: str, selected_prompt_uids: list[str], partition_snapshot: dict[str, dict]
        ):
            batch = super()._materialize_batch(partition_id, selected_prompt_uids, partition_snapshot)
            if partition_id == "train":
                self.curriculum.release_inflight(selected_prompt_uids)
            return batch

        def _clear_groups(self, partition_id: str, uids: set[str]) -> None:
            super()._clear_groups(partition_id, uids)
            if partition_id == "train" and uids:
                self.curriculum.release_inflight(uids)

        # ------------------------------------------------------------------ #
        # Checkpoint Persistence & In-Flight Recovery (§3.6)
        # ------------------------------------------------------------------ #

        def save_checkpoint(self, local_global_step_folder: str, global_steps: int) -> None:
            super().save_checkpoint(local_global_step_folder, global_steps)
            state_path = os.path.join(os.path.abspath(local_global_step_folder), "curriculum_state.json")
            self.curriculum.save_atomic(state_path, global_steps=global_steps)

        def load_checkpoint(self, local_global_step_folder: str | None, global_steps: int) -> dict:
            if local_global_step_folder is not None:
                state_path = os.path.join(os.path.abspath(local_global_step_folder), "curriculum_state.json")
                if os.path.exists(state_path):
                    saved = json.loads(Path(state_path).read_text(encoding="utf-8"))
                    self.curriculum.load_state_dict(saved)
                    logger.info(
                        "[CurriculumStreamingDataloaderAsync] Restored curriculum state from %s (step=%s).",
                        state_path,
                        saved.get("global_steps"),
                    )
                else:
                    logger.warning(
                        "[CurriculumStreamingDataloaderAsync] No curriculum_state.json at %s; "
                        "continuing from difficulty_profile initialization.",
                        state_path,
                    )

            ret = super().load_checkpoint(local_global_step_folder, global_steps)
            self._reconcile_inflight_uid_meta()
            return ret

        def _reconcile_inflight_uid_meta(self) -> None:
            """Reconstruct `inflight_uid_meta` for any TQ train prompt UID missing after resume."""
            items = (tq.kv_list("train") or {}).get("train", {})
            live_prompt_uids = {
                key for key, tag in items.items() if tq_schema.is_prompt_tag(tag)
            }
            # Drop stale local inflight entries no longer in TQ
            stale_local = set(self.curriculum.inflight_uid_meta.keys()) - live_prompt_uids
            if stale_local:
                self.curriculum.release_inflight(stale_local)

            missing_uids = sorted(live_prompt_uids - set(self.curriculum.inflight_uid_meta.keys()))
            if not missing_uids:
                return
            try:
                td = tq.kv_batch_get(keys=missing_uids, partition_id="train", select_fields=["extra_info"])
                extras = list(td["extra_info"])
            except Exception as exc:
                logger.warning("Could not reconcile missing inflight UIDs from TQ: %s", exc)
                return

            for uid, extra_val in zip(missing_uids, extras, strict=True):
                extra = self._unwrap_extra(extra_val)
                ep = extra.get("episode") if isinstance(extra.get("episode"), dict) else {}
                task_id = str(ep.get("task") or "")
                if task_id:
                    tag = items.get(uid) or {}
                    self.curriculum.register_inflight(
                        uid,
                        task_id=task_id,
                        dispatch_step=int(tag.get("global_steps", self.global_steps)),
                    )
