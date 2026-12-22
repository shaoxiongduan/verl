#!/usr/bin/env python3
"""Build the clean 790-task Wave-2 Muse-1.5 RL dataset:
  /home/hal-shared/yuxuan-afd/shared/runs/hal-shao/datasets/v12_6_muse15_clean790/

Composition:
  - Base: 606 unique tasks from v12_5_muse15_606tasks/train.parquet
  - Minus: 13 verified-broken quarantined tasks from Section 5 of
    audits/muse15_active_frontier_data_quality_audit.md:
      * 10 verified physics/mechanism/sub-mm SDF bugs
      * 3 verified LIBERO invisible 10cm x 10cm BDDL box traps
    -> 593 clean retained tasks
  - Plus: 197 clean unseen agx8000 tasks from
    v12_5_muse15_diag_probe/probe_val.parquet (rstack/probe_unseen_agx200),
    after quarantining the 3 verified Tier-2 subprocess.Popen/_QueueConn.fileno()
    reset-crash tasks (exhaustive AST scan of all 600 RU tasks -> 0 remaining!),
    expanded to 8 seeds (0..7) matching the exact schema, fleet, data_source,
    rgbd_realism, and obj_pose_rand structure of existing agx8000 rows in
    v12_5_muse15_606tasks/train.parquet.
  - Total: 790 unique tasks (337 franka_single, 410 agilex_bimanual, 43 arx5_bimanual).

Outputs:
  - train.parquet
  - val.parquet (symlink -> v12_5_muse15_606tasks/val_ood_149_clean.parquet)
  - dataset_manifest.json
  - simple_sampler_config.json (group_mode=robot3, arm_alpha=0.7, arm_weight_cap=2.0)
"""
from __future__ import annotations

from collections import Counter
import copy
import json
import os
from pathlib import Path
import re
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

BASE_CODE = Path("/home/hal-shared/yuxuan-afd/shared/code/hal-shao")
RUNS = Path("/home/hal-shared/yuxuan-afd/shared/runs/hal-shao")
RU_DIR = BASE_CODE / "robouniverse-mujoco-v12_5_606"

SRC_606_DIR = RUNS / "datasets/v12_5_muse15_606tasks"
SRC_TRAIN_PQ = SRC_606_DIR / "train.parquet"
SRC_VAL_OOD_PQ = SRC_606_DIR / "val_ood_149_clean.parquet"
SRC_HELDOUT47_PQ = SRC_606_DIR / "heldout47_ruval31_dojo16_v12_5_clean.parquet"
SRC_LIBERO5_PQ = SRC_606_DIR / "libero5_v12_5_noleak_clean.parquet"

SRC_PROBE_DIR = RUNS / "datasets/v12_5_muse15_diag_probe"
SRC_PROBE_PQ = SRC_PROBE_DIR / "probe_val.parquet"
SRC_PROBE_MANIFEST = SRC_PROBE_DIR / "probe_manifest.json"

DST_DIR = RUNS / "datasets/v12_6_muse15_clean790"

# Exact 13 verified-broken tasks in base_606 from Section 5 of
# /home/hal-shared/yuxuan-afd/shared/runs/hal-shao/audits/muse15_active_frontier_data_quality_audit.md
QUARANTINE_13: dict[str, str] = {
    # 10 verified physics / mechanism travel / sub-mm SDF bugs
    "000617_press_switch": "XML 9mm slide vs 11mm verifier travel cap (51.6% mechanical travel fail)",
    "001855_press_switch": "pump_stroke 22mm vs 26mm verifier travel cap (76.8% mechanical travel fail)",
    "000705_pick_place": "spiky ball 6mm counter penetration hair-trigger + 3mm 48-plane wall check",
    "000961_lid_cover": "21.4cm metal lid on 8.8cm cup (2.43x overhang tips on release)",
    "agx8000__ep_cebe6eefcfe0b18eb4ed": "7 ping-pong balls 1.5mm tapered wall SDF + 0.1mN finger contact cap",
    "001722_pour_transfer": "multi-condition 0.5mm SAT convex-hull clearance + 2mm cavity gauntlet",
    "000541_lid_cover": "0.7mm cavity/shoulder clearance tolerance + 13cm hand clearance",
    "003566_stack_unstack": "0.8mm radial excess across 960 cup rings",
    "agx8000__ep_45b780cfe010fcb864ea": "chopsticks 1.0mm SDF + 15mN contact cap",
    "003459_wipe_clean": "4mm grid + 0 samples >6mm penetration physical-validity failure",
    # 3 verified LIBERO invisible 10cm x 10cm BDDL target-box traps
    "libero_90/37": "LIBERO invisible 10cm x 10cm plate_right_region BDDL box (80% early-done fail)",
    "libero_10/6": "LIBERO invisible 10cm x 10cm plate_right_region BDDL box (88% early-done fail)",
    "libero_90/34": "LIBERO invisible 10cm x 10cm porcelain_mug_front_region BDDL box (75% early-done fail)",
}

# Exact 3 Tier-2 subprocess.Popen / _QueueConn.fileno() reset-crash tasks in agx200
# (exhaustive AST scan of all 600 RU tasks in v12_6_data_and_sampler_causality_audit.md -> 0 remaining)
QUARANTINE_AGX200_3: dict[str, str] = {
    "agx8000__ep_2c66b75895bf97752f8b": "subprocess.Popen/_QueueConn.fileno() reset crash (100% episode_lost)",
    "agx8000__ep_61a7ba9673adef9ac26b": "subprocess.Popen/_QueueConn.fileno() reset crash (100% episode_lost)",
    "agx8000__ep_4a6e34990619eca57102": "subprocess.Popen/_QueueConn.fileno() reset crash (100% episode_lost)",
}

RGBD_REALISM_TRAIN = {
    "range": [0.2, 0.3],
    "prob": 0.65,
    "extrinsic_jitter_m": 0.002,
    "extrinsic_jitter_deg": 0.25,
}

OPR_AGILEX_TRAIN = {
    "xy_m": 0.025,
    "yaw_deg": 15.0,
    "prob": 0.85,
    "allowlist": "default",
}

SIMPLE_SAMPLER_CONFIG = {
    "seed": 1337,
    "group_mode": "robot3",
    "w_mixed": 1.0,
    "w_hard": 0.25,
    "w_easy": 0.15,
    "arm_alpha": 0.7,
    "arm_weight_cap": 2.0,
    "easy_enter_hits": 1,
    "hard_enter_hits": 1,
    "unwrap_seed_cursor": True,
}

EXPECTED_EXTRA_INFO_KEYS = frozenset({
    "charges",
    "env",
    "episode",
    "fleet",
    "harness",
    "index",
    "out",
    "sandbox",
    "strict_segments",
    "tools",
})


def canonical_task_key(task_id: str) -> str:
    """Normalize task ID for strict overlap checks."""
    return str(task_id).strip().lower()


def classify_family(task_id: str) -> str:
    if task_id.startswith("libero_"):
        return "libero_franka"
    if task_id.startswith("robolab__"):
        return "robolab_franka"
    if task_id.startswith("robotwin__"):
        return "robotwin_arx5"
    if task_id.startswith("robodojo__"):
        return "robodojo_agilex"
    if task_id.startswith("agx"):
        return "robouniverse_agilex"
    if re.match(r"^\d{6}_", task_id):
        return "robouniverse_franka"
    raise ValueError(f"Unrecognized task family for {task_id!r}")


def classify_arm(task_id: str) -> str:
    fam = classify_family(task_id)
    if fam in ("libero_franka", "robolab_franka", "robouniverse_franka"):
        return "single_arm"
    if fam in ("robouniverse_agilex", "robotwin_arx5", "robodojo_agilex"):
        return "twin_arm"
    raise ValueError(f"Cannot classify arm for {task_id!r} (family={fam!r})")


def classify_robot3(task_id: str) -> str:
    fam = classify_family(task_id)
    if fam in ("libero_franka", "robolab_franka", "robouniverse_franka"):
        return "franka_single"
    if fam in ("robouniverse_agilex", "robodojo_agilex"):
        return "agilex_bimanual"
    if fam == "robotwin_arx5":
        return "arx5_bimanual"
    raise ValueError(f"Cannot classify robot3 for {task_id!r} (family={fam!r})")


def _task_id(row: dict[str, Any]) -> str:
    return str(row["extra_info"]["episode"]["task"])


def _write_table(rows: list[dict[str, Any]], out_path: Path) -> pa.Table:
    cols = list(rows[0].keys())
    tbl = pa.table({c: pa.array([r[c] for r in rows]) for c in cols})
    pq.write_table(tbl, out_path)
    return tbl


def main() -> None:
    DST_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load v12_5_muse15_606tasks/train.parquet
    base_tbl = pq.read_table(SRC_TRAIN_PQ)
    base_rows = base_tbl.to_pylist()
    base_tasks = {_task_id(r) for r in base_rows}
    assert len(base_tasks) == 606, f"Expected 606 base tasks, got {len(base_tasks)}"

    # Verify all 13 quarantine targets exist in base 606
    missing_quar = sorted(set(QUARANTINE_13) - base_tasks)
    assert not missing_quar, f"Quarantine tasks missing from base 606: {missing_quar}"

    retained_rows = [r for r in base_rows if _task_id(r) not in QUARANTINE_13]
    retained_tasks = {_task_id(r) for r in retained_rows}
    assert len(retained_tasks) == 593, f"Expected 593 retained tasks, got {len(retained_tasks)}"

    # Clone an existing agx8000 row from base_rows as the exact train template
    agx_template = None
    for r in retained_rows:
        if r["data_source"] == "rstack/robouniverse_mujoco" and _task_id(r).startswith("agx8000__"):
            agx_template = copy.deepcopy(r)
            break
    assert agx_template is not None, "Could not find existing agx8000 template row in train.parquet"

    # 2. Load the 200 brand-new unseen agx8000 tasks from probe_val.parquet
    probe_rows = pq.read_table(SRC_PROBE_PQ).to_pylist()
    agx200_probe_rows = [r for r in probe_rows if r["data_source"] == "rstack/probe_unseen_agx200"]
    agx200_tasks = [_task_id(r) for r in agx200_probe_rows]
    assert len(agx200_tasks) == 200, f"Expected 200 probe_unseen_agx200 rows, got {len(agx200_tasks)}"
    assert len(set(agx200_tasks)) == 200, "Duplicate task IDs in probe_unseen_agx200"

    # Cross-check against probe_manifest.json
    probe_manifest = json.loads(SRC_PROBE_MANIFEST.read_text(encoding="utf-8"))
    manifest_agx200 = list(probe_manifest["tasks"]["probe_unseen_agx200"])
    assert set(agx200_tasks) == set(manifest_agx200), "probe_val.parquet agx200 != probe_manifest.json"

    # Ensure zero overlap between agx200 and base_606 (including quarantined)
    canon_base = {canonical_task_key(t) for t in base_tasks}
    canon_agx200 = {canonical_task_key(t) for t in agx200_tasks}
    assert not (canon_base & canon_agx200), f"agx200 overlaps base_606: {sorted(canon_base & canon_agx200)}"

    # Quarantine the 3 verified Tier-2 subprocess.Popen/_QueueConn.fileno() reset-crash tasks in agx200
    missing_agx_quar = sorted(set(QUARANTINE_AGX200_3) - set(agx200_tasks))
    assert not missing_agx_quar, f"agx200 quarantine tasks missing: {missing_agx_quar}"
    agx197_probe_rows = [r for r in agx200_probe_rows if _task_id(r) not in QUARANTINE_AGX200_3]
    agx197_tasks = [_task_id(r) for r in agx197_probe_rows]
    assert len(agx197_tasks) == 197, f"Expected 197 clean agx tasks, got {len(agx197_tasks)}"

    # Build 8 seed rows (0..7) for each of the 197 clean agx8000 tasks matching existing agx8000 schema
    new_agx_rows: list[dict[str, Any]] = []
    for pr in agx197_probe_rows:
        tid = _task_id(pr)
        pr_ep = pr["extra_info"]["episode"]
        budget = int(pr_ep["options"].get("budget") or 460)
        max_calls = int(pr_ep.get("max_calls") or 60)
        wall_limit = float(pr_ep.get("wall_limit") or 2400.0)
        for seed in range(8):
            row = copy.deepcopy(agx_template)
            row["data_source"] = "rstack/robouniverse_mujoco"
            row["prompt"] = [{"role": "user", "content": tid}]
            ep = row["extra_info"]["episode"]
            ep["task"] = tid
            ep["seed"] = int(seed)
            ep["max_calls"] = max_calls
            ep["wall_limit"] = wall_limit
            opts = ep["options"]
            opts["budget"] = budget
            opts["rgbd_realism"] = copy.deepcopy(RGBD_REALISM_TRAIN)
            opts["visual_dr"] = "off"
            opts["obj_pose_rand"] = copy.deepcopy(OPR_AGILEX_TRAIN)
            opts["terminate_on_success"] = None
            new_agx_rows.append(row)

    # Combine and assign clean monotonic extra_info.index
    all_rows = copy.deepcopy(retained_rows) + new_agx_rows
    for idx, row in enumerate(all_rows):
        row["extra_info"]["index"] = idx
        assert EXPECTED_EXTRA_INFO_KEYS.issubset(row["extra_info"].keys()), (
            f"Missing extra_info keys in row {idx}: {EXPECTED_EXTRA_INFO_KEYS - set(row['extra_info'].keys())}"
        )

    all_tasks = sorted({_task_id(r) for r in all_rows})
    assert len(all_tasks) == 790, f"Expected 790 unique tasks, got {len(all_tasks)}"

    # 3. Verify all agx8000 tasks exist on disk in mujoco_envs/ and data/tasks/
    all_agx_tasks = [t for t in all_tasks if t.startswith("agx")]
    missing_mujoco_envs = [t for t in all_agx_tasks if not (RU_DIR / "mujoco_envs" / t).is_dir()]
    missing_data_tasks = [t for t in all_agx_tasks if not (RU_DIR / "data" / "tasks" / t).is_dir()]
    assert not missing_mujoco_envs, f"Missing mujoco_envs dirs ({len(missing_mujoco_envs)}): {missing_mujoco_envs[:5]}"
    assert not missing_data_tasks, f"Missing data/tasks dirs ({len(missing_data_tasks)}): {missing_data_tasks[:5]}"

    # 4. Strict canonical overlap verification against val_ood_149_clean.parquet & heldout47 & libero5
    val_rows = pq.read_table(SRC_VAL_OOD_PQ).to_pylist()
    canon_all_train = {canonical_task_key(t) for t in all_tasks}
    canon_all_val = {canonical_task_key(_task_id(r)) for r in val_rows}

    # 4a. Brand-new agx200 MUST have 0 overlap with ALL 149 rows of val_ood_149_clean.parquet
    agx200_val_overlap = sorted(canon_agx200 & canon_all_val)
    assert not agx200_val_overlap, f"NEW agx200 overlaps val_ood_149_clean: {agx200_val_overlap}"

    # 4b. ALL 793 train tasks MUST have 0 overlap with OOD heldout47 + tier1_robodojo + unseen tier1_ru_agilex
    heldout47_tasks = {canonical_task_key(_task_id(r)) for r in pq.read_table(SRC_HELDOUT47_PQ).to_pylist()}
    train_heldout47_overlap = sorted(canon_all_train & heldout47_tasks)
    assert not train_heldout47_overlap, f"Train overlaps heldout47: {train_heldout47_overlap}"

    val_ood_zeroshot_ds = {
        "rstack/heldout47_robodojo",
        "rstack/heldout47_ru_agilex",
        "rstack/heldout47_ru_franka",
        "rstack/tier1_robodojo",
    }
    val_zeroshot_tasks = {
        canonical_task_key(_task_id(r)) for r in val_rows if r["data_source"] in val_ood_zeroshot_ds
    }
    # Plus the 3 unseen tier1_ru_agilex tasks not in base_606
    for r in val_rows:
        if r["data_source"] == "rstack/tier1_ru_agilex" and canonical_task_key(_task_id(r)) not in canon_base:
            val_zeroshot_tasks.add(canonical_task_key(_task_id(r)))
    train_val_zeroshot_overlap = sorted(canon_all_train & val_zeroshot_tasks)
    assert not train_val_zeroshot_overlap, f"Train overlaps OOD zero-shot val: {train_val_zeroshot_overlap}"

    # 4c. ALL 793 train (task, seed) pairs MUST have 0 overlap with LIBERO val & libero5_noleak
    train_pairs = {(canonical_task_key(_task_id(r)), int(r["extra_info"]["episode"]["seed"])) for r in all_rows}
    val_libero_pairs = {
        (canonical_task_key(_task_id(r)), int(r["extra_info"]["episode"]["seed"]))
        for r in val_rows
        if _task_id(r).startswith("libero_")
    }
    assert not (train_pairs & val_libero_pairs), (
        f"LIBERO (task, seed) leak vs val_ood_149_clean: {sorted(train_pairs & val_libero_pairs)[:5]}"
    )
    lib5_pairs = {
        (canonical_task_key(_task_id(r)), int(r["extra_info"]["episode"]["seed"]))
        for r in pq.read_table(SRC_LIBERO5_PQ).to_pylist()
    }
    assert not (train_pairs & lib5_pairs), (
        f"LIBERO (task, seed) leak vs libero5_noleak: {sorted(train_pairs & lib5_pairs)[:5]}"
    )

    # Record per-data_source breakdown of val_ood_149_clean vs train (for full transparency)
    val_overlap_by_ds: dict[str, dict[str, int]] = {}
    for r in val_rows:
        ds = str(r["data_source"])
        entry = val_overlap_by_ds.setdefault(ds, {"rows": 0, "task_in_train": 0, "task_seed_in_train": 0})
        entry["rows"] += 1
        ck = canonical_task_key(_task_id(r))
        seed = int(r["extra_info"]["episode"]["seed"])
        if ck in canon_all_train:
            entry["task_in_train"] += 1
        if (ck, seed) in train_pairs:
            entry["task_seed_in_train"] += 1

    # 5. Write train.parquet and verify schema parity with base_tbl
    out_train_pq = DST_DIR / "train.parquet"
    out_tbl = _write_table(all_rows, out_train_pq)
    assert out_tbl.column_names == base_tbl.column_names, (
        f"Column mismatch: {out_tbl.column_names} vs {base_tbl.column_names}"
    )

    # 6. Symlink val.parquet -> val_ood_149_clean.parquet
    out_val_link = DST_DIR / "val.parquet"
    if out_val_link.is_symlink() or out_val_link.exists():
        out_val_link.unlink()
    os.symlink(str(SRC_VAL_OOD_PQ), str(out_val_link))
    assert out_val_link.resolve() == SRC_VAL_OOD_PQ.resolve()

    # 7. Write simple_sampler_config.json
    cfg_path = DST_DIR / "simple_sampler_config.json"
    cfg_path.write_text(json.dumps(SIMPLE_SAMPLER_CONFIG, indent=2) + "\n", encoding="utf-8")

    # 8. Compute family, arm & robot3 breakdowns and write dataset_manifest.json
    family_counts = dict(sorted(Counter(classify_family(t) for t in all_tasks).items()))
    arm_counts = dict(sorted(Counter(classify_arm(t) for t in all_tasks).items()))
    robot3_counts = dict(sorted(Counter(classify_robot3(t) for t in all_tasks).items()))
    ds_row_counts = dict(sorted(Counter(str(r["data_source"]) for r in all_rows).items()))

    # Compute expected static robot3 weights at alpha=0.7, cap=2.0 for manifest transparency
    alpha = SIMPLE_SAMPLER_CONFIG["arm_alpha"]
    cap = SIMPLE_SAMPLER_CONFIG["arm_weight_cap"]
    n_total = len(all_tasks)
    raw_w = {g: cnt ** (alpha - 1.0) for g, cnt in robot3_counts.items()}
    mean_raw = sum(robot3_counts[g] * raw_w[g] for g in robot3_counts) / n_total
    norm_w = {g: min(cap, raw_w[g] / mean_raw) for g in robot3_counts}
    total_mass = sum(robot3_counts[g] * norm_w[g] for g in robot3_counts)
    expected_initial_robot3_share = {g: round(robot3_counts[g] * norm_w[g] / total_mass, 4) for g in robot3_counts}

    manifest = {
        "dataset_name": "v12_6_muse15_clean790",
        "sources": {
            "base_train_parquet": str(SRC_TRAIN_PQ),
            "val_ood_parquet": str(SRC_VAL_OOD_PQ),
            "probe_unseen_agx200_parquet": str(SRC_PROBE_PQ),
            "probe_manifest": str(SRC_PROBE_MANIFEST),
            "robouniverse_dir": str(RU_DIR),
        },
        "counts": {
            "base_unique_tasks": len(base_tasks),
            "quarantined_base_tasks": len(QUARANTINE_13),
            "quarantined_agx200_tasks": len(QUARANTINE_AGX200_3),
            "retained_base_tasks": len(retained_tasks),
            "added_agx197_tasks": len(agx197_tasks),
            "train_unique_tasks": len(all_tasks),
            "train_total_rows": len(all_rows),
            "val_total_rows": len(val_rows),
        },
        "family_counts": family_counts,
        "arm_counts": arm_counts,
        "robot3_counts": robot3_counts,
        "robot3_static_weights_alpha07_cap20": {k: round(v, 6) for k, v in norm_w.items()},
        "expected_initial_robot3_share": expected_initial_robot3_share,
        "data_source_row_counts": ds_row_counts,
        "quarantined_13": QUARANTINE_13,
        "quarantined_agx200_3": QUARANTINE_AGX200_3,
        "disk_verification": {
            "total_agx8000_tasks_checked": len(all_agx_tasks),
            "missing_mujoco_envs": 0,
            "missing_data_tasks": 0,
        },
        "overlap_audit": {
            "agx200_vs_base_606": 0,
            "agx200_vs_val_ood_149_clean": 0,
            "all_790_vs_heldout47": 0,
            "all_790_vs_val_ood_zeroshot_62": 0,
            "all_790_vs_val_libero_40_task_seed": 0,
            "all_790_vs_libero5_noleak_task_seed": 0,
            "val_ood_149_clean_by_data_source": val_overlap_by_ds,
        },
        "simple_sampler_config_path": str(cfg_path),
    }
    manifest_path = DST_DIR / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"[OK] Wrote {out_train_pq}: {len(all_rows)} rows, {len(all_tasks)} unique tasks")
    print(f"[OK] Symlinked {out_val_link} -> {SRC_VAL_OOD_PQ}")
    print(f"[OK] Wrote {cfg_path}")
    print(f"[OK] Wrote {manifest_path}")
    print(f"     Families: {family_counts}")
    print(f"     Arms:     {arm_counts}")
    print(f"     Robot3:   {robot3_counts} (weights={manifest['robot3_static_weights_alpha07_cap20']}, share={expected_initial_robot3_share})")
    print(f"     Disk check: {len(all_agx_tasks)} agx8000 tasks verified in mujoco_envs/ & data/tasks/")
    print(f"     Overlap: agx200 vs val_ood_149 = 0; all_790 vs heldout47/zeroshot62 = 0; LIBERO (task,seed) = 0")


if __name__ == "__main__":
    main()
