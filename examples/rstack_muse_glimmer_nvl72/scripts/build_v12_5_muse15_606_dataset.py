#!/usr/bin/env python3
"""Build datasets/v12_5_muse15_606tasks/ for Muse-Glimmer-1.5-30B RL.

Starts from datasets/v12_5_muse15_499tasks/ (499 tasks, 6,560 rows) and appends:
  + 64 audited sweet-spot agx8000 dual Piper tasks (8 seeds each, budget=460, obj_pose_rand=None)
  + 43 audited clean RoboTwin 2.0 dual ARX-5 tasks (8 seeds each, per-task budget, obj_pose_rand=None,
    excluding the 7 audited P1 tasks)
  = 606 unique tasks (7,416 rows).

Rewrites all 14 parquets cleanly to point to:
  - rstack_v12_5_muse
  - robouniverse-mujoco-v12_5_606
with 0 stale paths.

Updates:
  - v12_sample_mixer_curriculum_config.json with balanced 5-family shares summing to 1.0
    (exact B=32 quotas: 7 LIBERO, 5 RoboLab, 7 RU-Franka, 8 RU-AgileX, 5 RoboTwin = 32)
  - v12_difficulty_profile.json so all 64 sweet-spot agx8000 + 43 clean RoboTwin ARX-5
    start in active_frontier (NOT hard_staging)
  - manifest_v12_5.json with exact 606-task counts, family breakdown, and repo paths.
"""
from __future__ import annotations

from collections import Counter
import copy
import json
from pathlib import Path
import re
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

BASE_CODE = Path("/home/hal-shared/yuxuan-afd/shared/code/hal-shao")
RUNS = Path("/home/hal-shared/yuxuan-afd/shared/runs/hal-shao")
SRC_DS = RUNS / "datasets/v12_5_muse15_499tasks"
DST_DS = RUNS / "datasets/v12_5_muse15_606tasks"
RU_NEW_DIR_NAME = "robouniverse-mujoco-v12_5_606"
RSTACK_NEW_DIR_NAME = "rstack_v12_5_muse"
CURRICULUM_631 = BASE_CODE / RU_NEW_DIR_NAME / "rstack_env/curricula/rl_v12_5_taskset_631.json"

EXCLUDED_ROBOTWIN_7 = frozenset({
    "robotwin__put_bottles_dustbin",
    "robotwin__place_a2b_left",
    "robotwin__place_a2b_right",
    "robotwin__pick_diverse_bottles",
    "robotwin__pick_dual_bottles",
    "robotwin__open_laptop",
    "robotwin__put_object_cabinet",
})

RGBD_REALISM_TRAIN = {
    "range": [0.2, 0.3],
    "prob": 0.65,
    "extrinsic_jitter_m": 0.002,
    "extrinsic_jitter_deg": 0.25,
}

FAMILY_BASE_SHARES_606 = {
    "libero_franka": 0.21875,
    "robolab_franka": 0.15625,
    "robouniverse_franka": 0.21875,
    "robouniverse_agilex": 0.25,
    "robotwin_arx5": 0.15625,
    "robodojo_agilex": 0.0,
}

_RE_RU_ANY = re.compile(r"robouniverse-mujoco(?:-v[0-9A-Za-z_.-]+)?")
_RE_RSTACK_OLD = re.compile(r"rstack_v12_5(?!_muse)(?![A-Za-z0-9_])")


def _rewrite_paths(obj: Any) -> Any:
    if isinstance(obj, str):
        s = _RE_RU_ANY.sub(RU_NEW_DIR_NAME, obj)
        s = _RE_RSTACK_OLD.sub(RSTACK_NEW_DIR_NAME, s)
        return s
    if isinstance(obj, list):
        return [_rewrite_paths(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _rewrite_paths(v) for k, v in obj.items()}
    return obj


def _write_table(rows: list[dict[str, Any]], out_path: Path) -> None:
    cols = list(rows[0].keys())
    tbl = pa.table({c: pa.array([r[c] for r in rows]) for c in cols})
    pq.write_table(tbl, out_path)


def _task_id(row: dict[str, Any]) -> str:
    return str(row["extra_info"]["episode"]["task"])


def main() -> None:
    DST_DS.mkdir(parents=True, exist_ok=True)
    cur631 = json.loads(CURRICULUM_631.read_text(encoding="utf-8"))

    agx64_specs = {
        tid: spec
        for tid, spec in sorted(cur631["train_tasks"]["robouniverse_agilex"].items())
        if spec.get("v12_5_source") == "agx8000_sweetspot_v12_5"
    }
    rt43_specs = {
        tid: spec
        for tid, spec in sorted(cur631["train_tasks"]["robotwin_arx5"].items())
        if tid not in EXCLUDED_ROBOTWIN_7
    }
    assert len(agx64_specs) == 64, f"Expected 64 agx8000 sweet-spot, got {len(agx64_specs)}"
    assert len(rt43_specs) == 43, f"Expected 43 clean RoboTwin ARX-5, got {len(rt43_specs)}"

    # 1. Load and rewrite base 499-task train.parquet
    base_rows = _rewrite_paths(pq.read_table(SRC_DS / "train.parquet").to_pylist())
    base_tasks = {_task_id(r) for r in base_rows}
    assert len(base_tasks) == 499, f"Expected 499 base tasks, got {len(base_tasks)}"
    assert not (base_tasks & set(agx64_specs)), f"Overlap with agx64: {base_tasks & set(agx64_specs)}"
    assert not (base_tasks & set(rt43_specs)), f"Overlap with rt43: {base_tasks & set(rt43_specs)}"

    # Clone a clean MuJoCo row template from base_rows
    mj_template = None
    for r in base_rows:
        if r["data_source"] == "rstack/robouniverse_mujoco":
            mj_template = copy.deepcopy(r)
            break
    assert mj_template is not None, "Could not find MuJoCo template row in train.parquet"

    next_index = max(int(r["extra_info"]["index"]) for r in base_rows) + 1
    new_rows: list[dict[str, Any]] = []

    def _append_task_rows(tid: str, spec: dict[str, Any], budget_override: int | None = None) -> None:
        nonlocal next_index
        seeds = list(spec.get("seeds") or range(8))
        assert len(seeds) == 8, f"{tid}: expected 8 seeds, got {seeds}"
        budget = int(budget_override if budget_override is not None else spec["budget"])
        max_calls = int(spec.get("max_calls", 60))
        for seed in seeds:
            row = copy.deepcopy(mj_template)
            row["data_source"] = "rstack/robouniverse_mujoco"
            row["prompt"] = [{"role": "user", "content": tid}]
            row["extra_info"]["index"] = next_index
            next_index += 1
            ep = row["extra_info"]["episode"]
            ep["task"] = tid
            ep["seed"] = int(seed)
            ep["max_calls"] = max_calls
            opts = ep["options"]
            opts["budget"] = budget
            opts["rgbd_realism"] = copy.deepcopy(RGBD_REALISM_TRAIN)
            opts["visual_dr"] = "off"
            opts["obj_pose_rand"] = None
            opts["terminate_on_success"] = None
            new_rows.append(row)

    for tid, spec in agx64_specs.items():
        _append_task_rows(tid, spec, budget_override=460)
    for tid, spec in rt43_specs.items():
        _append_task_rows(tid, spec)

    all_train_rows = base_rows + new_rows
    all_train_tasks = {_task_id(r) for r in all_train_rows}
    assert len(all_train_tasks) == 606, f"Expected 606 tasks, got {len(all_train_tasks)}"
    assert len(all_train_rows) == len(base_rows) + 107 * 8, (
        f"Unexpected train row count: {len(all_train_rows)}"
    )

    _write_table(all_train_rows, DST_DS / "train.parquet")
    print(f"[write] train.parquet: {len(all_train_rows)} rows ({len(all_train_tasks)} unique tasks)")

    # 2. Rewrite all other 13 parquets (val + eval parquets) cleanly
    parquet_count = 1
    for pq_file in sorted(SRC_DS.glob("*.parquet")):
        if pq_file.name == "train.parquet":
            continue
        rows = _rewrite_paths(pq.read_table(pq_file).to_pylist())
        _write_table(rows, DST_DS / pq_file.name)
        parquet_count += 1
        print(f"[write] {pq_file.name}: {len(rows)} rows")
    assert parquet_count == 14, f"Expected 14 parquets, got {parquet_count}"

    # Verify ZERO stale paths across all 14 parquets
    for pq_file in sorted(DST_DS.glob("*.parquet")):
        txt = json.dumps(pq.read_table(pq_file).to_pylist())
        assert "robouniverse-mujoco-v12_5_rebased" not in txt, f"Stale rebased path in {pq_file.name}"
        assert "robouniverse-mujoco-v12_5/" not in txt, f"Stale v12_5 path in {pq_file.name}"
        assert "robouniverse-mujoco-v12_4" not in txt, f"Stale v12_4 path in {pq_file.name}"
        assert "rstack_v12_5/" not in txt, f"Stale rstack_v12_5 path in {pq_file.name}"

    # Verify ZERO eval leaks:
    # - ALL 606 train tasks have 0 task-level overlap with Held-Out 47
    # - ALL 606 train (task, seed) pairs have 0 overlap with LIBERO-5 noleak
    # - ALL 107 newly added tasks have 0 task-level overlap with Tier-1 62, Held-Out 47, and LIBERO-5
    new_107_tasks = set(agx64_specs) | set(rt43_specs)
    all_train_pairs = {(_task_id(r), int(r["extra_info"]["episode"]["seed"])) for r in all_train_rows}

    heldout_tasks = {_task_id(r) for r in pq.read_table(DST_DS / "heldout47_ruval31_dojo16_v12_5_clean.parquet").to_pylist()}
    assert not (all_train_tasks & heldout_tasks), f"EVAL LEAK vs heldout47: {sorted(all_train_tasks & heldout_tasks)}"
    print(f"[check] 0 task leaks (all 606 & new 107) vs heldout47 ({len(heldout_tasks)} tasks)")

    lib5_rows = pq.read_table(DST_DS / "libero5_v12_5_noleak_clean.parquet").to_pylist()
    lib5_tasks = {_task_id(r) for r in lib5_rows}
    lib5_pairs = {(_task_id(r), int(r["extra_info"]["episode"]["seed"])) for r in lib5_rows}
    assert not (all_train_pairs & lib5_pairs), f"SEED LEAK vs libero5_noleak: {sorted(all_train_pairs & lib5_pairs)[:5]}"
    assert not (new_107_tasks & lib5_tasks), f"TASK LEAK (new 107) vs libero5_noleak"
    print(f"[check] 0 (task,seed) leaks (all 606) & 0 task leaks (new 107) vs libero5_noleak ({len(lib5_rows)} rows)")

    tier1_tasks = {_task_id(r) for r in pq.read_table(DST_DS / "tier1_62_v12_5_clean.parquet").to_pylist()}
    assert not (new_107_tasks & tier1_tasks), f"EVAL LEAK (new 107) vs tier1_62: {sorted(new_107_tasks & tier1_tasks)}"
    print(f"[check] 0 task leaks (new 107) vs tier1_62 ({len(tier1_tasks)} eval tasks)")

    # 3. Update v12_sample_mixer_curriculum_config.json
    cfg = json.loads((SRC_DS / "v12_sample_mixer_curriculum_config.json").read_text(encoding="utf-8"))
    cfg["family_base_shares"] = dict(FAMILY_BASE_SHARES_606)
    (DST_DS / "v12_sample_mixer_curriculum_config.json").write_text(
        json.dumps(cfg, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[write] v12_sample_mixer_curriculum_config.json: family_base_shares={cfg['family_base_shares']}")

    # 4. Update v12_difficulty_profile.json so +64 agx8000 and +43 robotwin start in active_frontier
    dp = json.loads((SRC_DS / "v12_difficulty_profile.json").read_text(encoding="utf-8"))
    dp_tasks = dp.setdefault("tasks", {})
    for tid, spec in agx64_specs.items():
        sr = float(spec.get("screen_pass_rate", 0.4))
        dp_tasks[tid] = {
            "benchmark": "robouniverse",
            "budget": 460,
            "budget_hit": 0.0,
            "context_choked": False,
            "embodiment": "agilex_piper_dual",
            "error_rate": 0.0,
            "family": "robouniverse_agilex",
            "horizon_tier": "long",
            "k_eval": 4,
            "mean_calls": 20.0,
            "mean_in_tok": 0.0,
            "mean_out_tok": 0.0,
            "mean_steps": float(spec.get("screen_expert_steps") or 240.0),
            "mean_wall_s": 180.0,
            "n_errors": 0,
            "n_trials": 4,
            "n_valid": 4,
            "near_miss_score": 0.5,
            "partition": "active_frontier",
            "pass_at_k": 1.0,
            "rl_cut_stop": 0.0,
            "skill_category": "agx8000",
            "sr": sr,
        }
    for tid, spec in rt43_specs.items():
        budget = int(spec["budget"])
        dp_tasks[tid] = {
            "benchmark": "robotwin",
            "budget": budget,
            "budget_hit": 0.0,
            "context_choked": False,
            "embodiment": "arx5_dual",
            "error_rate": 0.0,
            "family": "robotwin_arx5",
            "horizon_tier": "long" if budget >= 390 else "medium",
            "k_eval": 0,
            "mean_calls": 20.0,
            "mean_in_tok": 0.0,
            "mean_out_tok": 0.0,
            "mean_steps": float(spec.get("expert_steps") or 300.0),
            "mean_wall_s": 180.0,
            "n_errors": 0,
            "n_trials": 0,
            "n_valid": 0,
            "near_miss_score": 0.5,
            "partition": "active_frontier",
            "pass_at_k": 0.0,
            "rl_cut_stop": 0.0,
            "skill_category": tid.split("__", 1)[1],
            "sr": 0.4,
        }
    dp["tag"] = "v12_5_muse15_606tasks"
    (DST_DS / "v12_difficulty_profile.json").write_text(
        json.dumps(dp, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[write] v12_difficulty_profile.json: total entries={len(dp_tasks)} (+64 agx8000, +43 robotwin_arx5 in active_frontier)")

    # 5. Update manifest_v12_5.json
    man = json.loads((SRC_DS / "manifest_v12_5.json").read_text(encoding="utf-8"))
    man["train_rows"] = len(all_train_rows)
    man["train_unique_tasks"] = len(all_train_tasks)
    man["curriculum_overrides"]["family_base_shares"] = dict(FAMILY_BASE_SHARES_606)
    man["robouniverse_dir"] = str(BASE_CODE / RU_NEW_DIR_NAME)
    man["rstack_dir"] = str(BASE_CODE / RSTACK_NEW_DIR_NAME)
    man["added_agx8000_sweetspot_64"] = sorted(agx64_specs.keys())
    man["added_robotwin_arx5_43"] = sorted(rt43_specs.keys())
    man["excluded_robotwin_arx5_7"] = sorted(EXCLUDED_ROBOTWIN_7)
    man["v12_5_notes"] = (
        "Muse-Glimmer-1.5-30B v12.5 606-task RL pool: 499 verified base + 64 audited sweet-spot agx8000 "
        "dual Piper + 43 audited clean RoboTwin 2.0 dual ARX-5 (excl. 7 audited P1 tasks), pointing cleanly "
        f"to {RSTACK_NEW_DIR_NAME} and {RU_NEW_DIR_NAME} with ARX-5 implicit dof_damping P0 fix."
    )
    (DST_DS / "manifest_v12_5.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    print(f"[write] manifest_v12_5.json")
    print("\nSUCCESS: Built datasets/v12_5_muse15_606tasks/ cleanly!")


if __name__ == "__main__":
    main()
