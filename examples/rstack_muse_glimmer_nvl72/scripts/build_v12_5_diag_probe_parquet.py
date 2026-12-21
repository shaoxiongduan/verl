#!/usr/bin/env python3
"""Build diagnostic GPU probe parquet (~387 rows) for S0/S10/S20 generalization,
single-layout memorization, and instant Goldilocks calibration.

Outputs under:
  /home/hal-shared/yuxuan-afd/shared/runs/hal-shao/datasets/v12_5_muse15_diag_probe/
    - probe_val.parquet   (387 rows, 100% schema-identical to val.parquet)
    - val.parquet         (symlink -> probe_val.parquet for --data-dir compatibility)
    - train.parquet       (symlink -> v12_5_muse15_606tasks/train.parquet)
    - v12_difficulty_profile.json
    - v12_sample_mixer_curriculum_config.json
    - probe_manifest.json

Four clean data_source suites (matching val.parquet's `rstack/<suite>` format):
  1. rstack/probe_unseen_agx200    (200 rows): Brand-new UNSEEN tier1_gold train gate2=success
     agx8000 tasks stratified across Held-Out 47 skill deserts, 0 overlap with all 14 parquets,
     downloaded & unpacked into data/tasks/, static verifier linted, rgbd_realism='off',
     obj_pose_rand='off', budget=460.
  2. rstack/probe_untested_hard97  ( 97 rows): All 97 never-tested-by-Muse hard_staging tasks
     from 606 train.parquet, exact train budget/max_calls, rgbd_realism='off', obj_pose_rand='off'.
  3. rstack/probe_retired_opr60    ( 60 rows): Stratified S20/S30 retired_mastered tasks
     (20 ru_agilex + 15 robolab + 13 ru_franka OPR-allowlisted with FORCED OPR
      prob=1.0, xy_m=0.035, yaw_deg=15.0, seed=17; + 12 libero with unseen seed=45).
  4. rstack/probe_retired_static30 ( 30 rows): Exact paired static control (seed=0,
     obj_pose_rand='off') on 30 of the same 60 retired tasks (10/8/6/6).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

BASE_CODE = Path("/home/hal-shared/yuxuan-afd/shared/code/hal-shao")
RUNS = Path("/home/hal-shared/yuxuan-afd/shared/runs/hal-shao")
RU_DIR = BASE_CODE / "robouniverse-mujoco-v12_5_606"
DS_606 = RUNS / "datasets/v12_5_muse15_606tasks"
DST_DIR = RUNS / "datasets/v12_5_muse15_diag_probe"

CORPUS_606_JSON = Path(
    "/home/hal-shao/.gemini/antigravity-cli/brain/"
    "a522afc0-a087-46a2-b963-78a8b636b745/scratch/corpus_606_master_fixed.json"
)
ALLOWLIST_JSON = RU_DIR / "rstack_env/curricula/v12_safe_obj_rand_allowlist.json"
CATALOG_CSV = RU_DIR / "data/catalog.csv"
TASKS_ROOT = RU_DIR / "data/tasks"
ZIPS_DIR = RU_DIR / "data/zips"
MUJOCO_ENVS = RU_DIR / "mujoco_envs"
HF_BASE_URL = "https://huggingface.co/datasets/Einsia/RoboUniverse-10K/resolve/main"

RNG_SEED = 20261221

# Target stratified quotas across Held-Out 47 skill deserts (sum = 200)
AGX200_QUOTAS: list[tuple[str, int]] = [
    ("lid_cover_cap", 38),
    ("multi_step_composite", 36),
    ("deformable_fold_cloth", 24),
    ("stack_unstack_align", 24),
    ("rotate_twist_orient", 22),
    ("insert_peg_hang_route", 22),
    ("bimanual_handover_coop", 17),
    ("wipe_sweep_clean", 17),
]

# Overflow priority if any desert loses candidates to static verifier lint
AGX200_OVERFLOW_ORDER: list[str] = [
    "lid_cover_cap",
    "multi_step_composite",
    "deformable_fold_cloth",
    "stack_unstack_align",
    "rotate_twist_orient",
    "insert_peg_hang_route",
    "tool_use_utensil",
    "pour_scoop_transfer",
    "bimanual_handover_coop",
    "wipe_sweep_clean",
    "articulated_door_drawer",
]

OPR_FORCED_JSON = json.dumps(
    {"xy_m": 0.035, "yaw_deg": 15.0, "prob": 1.0, "allowlist": "default"},
    separators=(",", ":"),
)


def classify_skill(tid: str, instr: str, raw_cat: str = "", family: str = "robouniverse_agilex") -> str:
    """Unified 15-category semantic skill taxonomy (matches corpus gap audit)."""
    low = (instr + " " + tid).lower()
    if family == "robouniverse_franka" or re.match(r"^\d{6}_", tid):
        m = re.match(r"^\d{6}_(.+)$", tid)
        if m:
            mapping = {
                "pick_place": "pick_place_container",
                "door_hinge_or_open_close": "articulated_door_drawer",
                "drawer_slide": "articulated_door_drawer",
                "stack_unstack": "stack_unstack_align",
                "lid_cover": "lid_cover_cap",
                "wipe_clean": "wipe_sweep_clean",
                "sweep": "wipe_sweep_clean",
                "push_topple": "push_pull_topple",
                "push_pull": "push_pull_topple",
                "rotate_twist": "rotate_twist_orient",
                "press_switch": "press_switch_button",
                "pour_transfer": "pour_scoop_transfer",
                "cable_routing": "insert_peg_hang_route",
                "insert_remove": "insert_peg_hang_route",
                "hang_unhang": "insert_peg_hang_route",
                "stir_mix": "tool_use_utensil",
                "fold_spread": "deformable_fold_cloth",
                "multi_step": "multi_step_composite",
            }
            if m.group(1) in mapping:
                return mapping[m.group(1)]

    if "handover" in low or "hand over" in low or (
        "pass " in low and ("other arm" in low or "hand" in low or ("left" in low and "right" in low))
    ):
        return "bimanual_handover_coop"
    if any(k in low for k in [
        "deposit_coin", "piggy bank", "insert", "plug", "slot", "peg", "ring onto",
        "cable", "thread", "hang ", "hanging_mug", "onto the rack", "on the hook", "on the peg", "zip",
    ]):
        return "insert_peg_hang_route"
    if any(k in low for k in ["pour", "dump", "scoop", "transfer liquid", "empty the", "into the big bin"]):
        return "pour_scoop_transfer"
    if any(k in low for k in ["wipe", "sweep", "brush", "clean the", "sponge", "mop", "dust"]):
        return "wipe_sweep_clean"
    if any(k in low for k in [
        "hammer", "beat_block", "chopstick", "utensil", "stir", "knife", "scissors",
        "stamp_seal", "ruler", "align_blocks", "grab_roller", "screwdriver", "wrench",
    ]):
        return "tool_use_utensil"
    if any(k in low for k in ["fold", "unfold", "towel", "cloth", "napkin", "shirt", "garment", "fabric"]):
        return "deformable_fold_cloth"
    if any(k in low for k in ["lid", "cover the", "uncover", "cap ", "close the pot", "put the lid", "remove the lid"]):
        return "lid_cover_cap"
    if any(k in low for k in [
        "drawer", "cabinet", "microwave", "oven", "fridge", "refrigerator", "door", "hinge",
        "open the ", "close the ", "laptop",
    ]):
        if any(k in low for k in [" and put ", " and place ", " into the ", " inside the ", " out of the ", " from the "]):
            return "multi_step_composite"
        return "articulated_door_drawer"
    if any(k in low for k in ["swap_", "swap the", "exchange"]) or (
        low.count(" and ") >= 1 and any(k in low for k in ["turn on", "put ", "place ", "push ", "press ", "stack "])
    ):
        if (
            any(k in low for k in ["turn on", "open", "close", "swap", "press", "button"])
            or ("put the" in low and low.count("put the") >= 2)
            or ("place the" in low and low.count("place the") >= 2)
        ):
            return "multi_step_composite"
    if any(k in low for k in ["stack", "unstack", "tower", "ranking", "sort ", "align", "line up", "in a row", "in order", "pyramid"]):
        return "stack_unstack_align"
    if any(k in low for k in ["switch", "button", "press ", "click_", "bell", "alarm", "turn on the stove", "turn on ", "toggle", "pump"]):
        return "press_switch_button"
    if any(k in low for k in ["rotate", "twist", "turn the ", "upright", "stand ", "adjust_bottle", "knob", "dial", "faucet", "valve", "orient", "flip "]):
        return "rotate_twist_orient"
    if any(k in low for k in ["both arms", "two arms", "bimanual", "lift_pot", "dual_", "together with both", "using both", "left and right"]):
        return "bimanual_handover_coop"
    if any(k in low for k in ["push", "pull", "slide", "topple", "knock", "move_playingcard", "shove", "nudge"]):
        return "push_pull_topple"
    if any(k in low for k in [
        "pick", "place", "put ", "move ", "bin", "plate", "bowl", "basket", "tray", "shelf",
        "table", "mat", "pad", "caddy", "mug", "cup", "bottle", "box", "container", "bagel",
        "banana", "can", "bread", "burger", "shoe", "stapler", "mouse",
    ]):
        return "pick_place_container"
    return "other"


def _task_is_ready(task_dir: Path) -> bool:
    return (
        task_dir.is_dir()
        and bool(list(task_dir.rglob("evaluator_adapter.py")))
        and bool(list(task_dir.rglob("env_spec.json")))
    )


def _download_file(url: str, dest: Path, expected_sha256: str | None = None, retries: int = 4) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "robouniverse-mujoco/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if expected_sha256:
                got = hashlib.sha256(data).hexdigest()
                if got.lower() != expected_sha256.lower():
                    raise RuntimeError(f"sha256 mismatch for {url}: got {got}, expected {expected_sha256}")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return
        except Exception as exc:
            last_err = exc
            tmp.unlink(missing_ok=True)
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed downloading {url}: {last_err}")


def _safe_extract_zip(zp: Path, dest_dir: Path) -> None:
    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zp, "r") as zf:
        for member in zf.infolist():
            rel = Path(member.filename)
            if rel.is_absolute() or ".." in rel.parts:
                raise RuntimeError(f"Unsafe zip member {member.filename!r} in {zp}")
        zf.extractall(dest_root)


def _ensure_tasks_downloaded(
    tids: list[str],
    catalog: dict[str, dict[str, str]],
    workers: int = 16,
) -> dict[str, str]:
    """Download & unpack any missing agx8000 tasks into TASKS_ROOT with SHA-256 verification."""
    statuses: dict[str, str] = {}
    to_fetch: list[str] = []
    for tid in tids:
        if _task_is_ready(TASKS_ROOT / tid):
            statuses[tid] = "cached"
        else:
            to_fetch.append(tid)

    if not to_fetch:
        return statuses

    print(f"[download] Fetching {len(to_fetch)} agx8000 task archives into {TASKS_ROOT} (workers={workers})...")

    def _one(tid: str) -> tuple[str, str]:
        row = catalog.get(tid)
        if row is None:
            return tid, "missing_from_catalog"
        tdir = TASKS_ROOT / tid
        zp = ZIPS_DIR / f"{tid}.zip"
        expected_sha = (row.get("sha256") or "").strip() or None
        try:
            need_dl = not (zp.is_file() and zp.stat().st_size > 0)
            if not need_dl and expected_sha:
                if hashlib.sha256(zp.read_bytes()).hexdigest().lower() != expected_sha.lower():
                    need_dl = True
            if need_dl:
                url = f"{HF_BASE_URL}/{row['archive']}"
                _download_file(url, zp, expected_sha256=expected_sha)
            _safe_extract_zip(zp, tdir)
            if not _task_is_ready(tdir):
                return tid, "incomplete_extract"
            return tid, "downloaded"
        except Exception as exc:
            return tid, f"error:{type(exc).__name__}:{exc}"

    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_one, tid) for tid in to_fetch]
        for fut in as_completed(futs):
            tid, st = fut.result()
            statuses[tid] = st
            done += 1
            if done % 50 == 0 or done == len(to_fetch):
                ok = sum(1 for v in statuses.values() if v in ("cached", "downloaded"))
                print(f"  [download] {done}/{len(to_fetch)} done ({ok}/{len(statuses)} ready) in {time.time()-t0:.1f}s")
    return statuses


# Static verifier & XML lint patterns (Gate 1 hygiene)
_RE_SUB2MM_SDF = re.compile(
    r"(?:sdf\s*<=?\s*\.?0*00[01]\d*\b|sdf\s*<=?[^\n]{0,60}\+\s*0?\.00[01]\d*\b|"
    r"containment_tolerance_m['\"]?\s*[:=]\s*0?\.00[01]\d*\b)",
    re.I,
)
_RE_INCONCLUSIVE_RELEASE = re.compile(
    r"(?:if\s+not\s+[^\n]*released[^\n]*inconclusive|Finger contacts do not establish release|"
    r"not\s+conditions\[['\"]released['\"]\][^\n]*inconclusive)",
    re.I,
)
_RE_SUB_MN_CONTACT = re.compile(r"contact[^\n]{0,40}<\s*(?:1e-4|0\.0001)\b", re.I)


def _normalize_xml_paths(xml_txt: str, asset_dir: Path) -> str:
    """Match core/rl_env.py path normalization for portable MuJoCo XML loading."""
    norm = re.sub(
        r'file="[^"]*/mujoco_envs/[^/"]+/([^"]+)"',
        lambda m_re: f'file="{(asset_dir / m_re.group(1)).as_posix()}"',
        xml_txt,
    )
    norm = re.sub(
        r'file="[^"]*/robots/([^"]+)"',
        lambda m_re: f'file="{(RU_DIR / "robots" / m_re.group(1)).as_posix()}"',
        norm,
    )
    return norm


def lint_agx_task(tid: str) -> tuple[bool, list[str]]:
    """Run static XML/asset existence + verifier hygiene lint on a candidate agx8000 task."""
    reasons: list[str] = []
    mj_dir = MUJOCO_ENVS / tid
    xml_p = mj_dir / "scene_rl.xml"
    qpos_p = mj_dir / "init_qpos.npy"
    tdir = TASKS_ROOT / tid

    if not xml_p.is_file():
        reasons.append("missing_scene_rl_xml")
    if not qpos_p.is_file():
        reasons.append("missing_init_qpos")
    if not _task_is_ready(tdir):
        reasons.append("task_dir_not_ready")
    if reasons:
        return False, reasons

    # Verify XML parses cleanly and normalized mesh/texture files exist on disk
    try:
        norm_txt = _normalize_xml_paths(xml_p.read_text(encoding="utf-8"), mj_dir)
        root = ET.fromstring(norm_txt)
        asset = root.find("asset")
        if asset is not None:
            meshdir = ""
            texturedir = ""
            comp = root.find("compiler")
            if comp is not None:
                meshdir = comp.attrib.get("meshdir", "")
                texturedir = comp.attrib.get("texturedir", "")
            for m_el in asset.findall("mesh"):
                fn = m_el.attrib.get("file")
                if fn:
                    p = Path(fn) if os.path.isabs(fn) else ((mj_dir / meshdir / fn) if meshdir else (mj_dir / fn))
                    if not p.is_file():
                        reasons.append(f"missing_mesh:{Path(fn).name}")
                        break
            for t_el in asset.findall("texture"):
                fn = t_el.attrib.get("file")
                if fn:
                    p = Path(fn) if os.path.isabs(fn) else ((mj_dir / texturedir / fn) if texturedir else (mj_dir / fn))
                    if not p.is_file():
                        reasons.append(f"missing_texture:{Path(fn).name}")
                        break
    except Exception as exc:
        reasons.append(f"xml_parse_err:{type(exc).__name__}")

    # Static verifier lint on verify.py
    verify_files = list(tdir.rglob("verify.py"))
    if not verify_files:
        reasons.append("missing_verify_py")
    else:
        vtxt = verify_files[0].read_text(encoding="utf-8", errors="ignore")
        if _RE_SUB2MM_SDF.search(vtxt):
            reasons.append("sub2mm_sdf_clearance")
        if _RE_INCONCLUSIVE_RELEASE.search(vtxt):
            reasons.append("inconclusive_on_release")
        if _RE_SUB_MN_CONTACT.search(vtxt):
            reasons.append("sub_mN_contact_threshold")

    return len(reasons) == 0, reasons


def verify_opr_on_cpu(tids: list[str], seed: int = 17) -> dict[str, dict[str, Any]]:
    """Verify via live CPU MuJoCo that apply_safe_obj_pose_rand moves >=1 body on seed."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    os.environ["GALLIUM_DRIVER"] = "llvmpipe"
    os.environ["OMP_NUM_THREADS"] = "1"

    if str(RU_DIR) not in sys.path:
        sys.path.insert(0, str(RU_DIR))

    import mujoco
    import numpy as np
    from rstack_env.obj_pose_rand import apply_safe_obj_pose_rand, parse_obj_pose_rand_spec

    cfg = parse_obj_pose_rand_spec(OPR_FORCED_JSON, seed=seed)
    results: dict[str, dict[str, Any]] = {}
    for tid in tids:
        mj_dir = MUJOCO_ENVS / tid
        xml_p = mj_dir / "scene_rl.xml"
        if not xml_p.is_file():
            xml_p = mj_dir / "scene.xml"
        qpos_p = mj_dir / "init_qpos.npy"
        try:
            norm_xml = _normalize_xml_paths(xml_p.read_text(encoding="utf-8"), mj_dir)
            m = mujoco.MjModel.from_xml_string(norm_xml)
            d = mujoco.MjData(m)
            if qpos_p.is_file():
                q0 = np.load(str(qpos_p))
                if q0.shape[0] == m.nq:
                    d.qpos[:] = q0
            mujoco.mj_forward(m, d)
            info = apply_safe_obj_pose_rand(m, d, task_id=tid, cfg=cfg)
            results[tid] = info
        except Exception as exc:
            results[tid] = {"applied": False, "reason": f"error:{type(exc).__name__}:{exc}"}
    return results


def cpu_backend_sanity_check(
    agx_sample_rows: list[dict[str, Any]],
    opr_sample_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Run live RoboUniverseBackend.reset() on CPU for sampled rows to verify 0 load errors."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    os.environ["GALLIUM_DRIVER"] = "llvmpipe"
    os.environ["OMP_NUM_THREADS"] = "1"

    if str(RU_DIR) not in sys.path:
        sys.path.insert(0, str(RU_DIR))

    from rstack_env.backend import make as make_backend

    sample_args = agx_sample_rows[0]["extra_info"]["env"]["args"]["args"]
    backend = make_backend(
        size=int(sample_args["size"]),
        frozen=bool(sample_args["frozen"]),
        budget=int(sample_args["budget"]),
        depth=bool(sample_args["depth"]),
        describe_specs=bool(sample_args["describe_specs"]),
        terminate_on_success=bool(sample_args["terminate_on_success"]),
        tasks_root=sample_args["tasks_root"],
        external_tasks_root=sample_args["external_tasks_root"],
        mujoco_envs_root=sample_args["mujoco_envs_root"],
        fast_evidence=bool(sample_args["fast_evidence"]),
    )

    checks: list[dict[str, Any]] = []
    try:
        for group_label, rows in [("probe_unseen_agx200", agx_sample_rows), ("probe_retired_opr60", opr_sample_rows)]:
            for r in rows:
                ep = r["extra_info"]["episode"]
                tid = ep["task"]
                spec = {
                    "task": tid,
                    "seed": int(ep["seed"]),
                    "settle": float(ep["settle"]),
                    "options": dict(ep["options"]),
                }
                t0 = time.time()
                res = backend.reset(spec)
                dt = time.time() - t0
                extra = res.get("extra") or {}
                opr_info = extra.get("obj_pose_rand") or {}
                obs_keys = sorted(res.keys())
                rec = {
                    "group": group_label,
                    "task": tid,
                    "seed": int(ep["seed"]),
                    "obj_pose_rand_spec": ep["options"]["obj_pose_rand"],
                    "reset_sec": round(dt, 2),
                    "ok": True,
                    "obs_keys": obs_keys,
                    "opr_applied": opr_info.get("applied"),
                    "opr_reason": opr_info.get("reason"),
                    "opr_moved_bodies": opr_info.get("n_moved_bodies"),
                    "opr_max_xy_m": opr_info.get("max_xy_shift_m"),
                    "opr_max_yaw_deg": opr_info.get("max_yaw_deg"),
                }
                checks.append(rec)
                print(
                    f"  [cpu-sanity] {group_label} | {tid} seed={ep['seed']} | "
                    f"{dt:.2f}s | opr_applied={rec['opr_applied']} moved={rec['opr_moved_bodies']} "
                    f"xy={rec['opr_max_xy_m']} yaw={rec['opr_max_yaw_deg']}"
                )
    finally:
        if hasattr(backend, "close"):
            try:
                backend.close()
            except Exception:
                pass
    return checks


def main() -> None:
    if str(RU_DIR) not in sys.path:
        sys.path.insert(0, str(RU_DIR))
    from rstack_env.build_task_descriptions import BLOCKLIST_TASKS
    from rstack_env.make_rl_data import DEFAULT_QUARANTINE_TASKS

    rng = random.Random(RNG_SEED)
    DST_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load val.parquet schema & templates + train.parquet configs + all 14 parquet task IDs
    val_tbl = pq.read_table(DS_606 / "val.parquet")
    val_schema = val_tbl.schema
    val_rows = val_tbl.to_pylist()
    train_rows = pq.read_table(DS_606 / "train.parquet").to_pylist()

    mj_template = copy.deepcopy(next(r for r in val_rows if r["data_source"] == "rstack/heldout47_ru_agilex"))
    lib_template = copy.deepcopy(next(r for r in val_rows if r["data_source"] == "rstack/libero_spatial"))

    all_14_tids: set[str] = set()
    for p in sorted(DS_606.glob("*.parquet")):
        for r in pq.read_table(p).to_pylist():
            all_14_tids.add(str(r["extra_info"]["episode"]["task"]))

    train_tids = {str(r["extra_info"]["episode"]["task"]) for r in train_rows}
    val_tids = {str(r["extra_info"]["episode"]["task"]) for r in val_rows}
    train_cfg_by_tid: dict[str, dict[str, Any]] = {}
    train_seeds_by_tid: dict[str, set[int]] = defaultdict(set)
    for r in train_rows:
        ep = r["extra_info"]["episode"]
        tid = str(ep["task"])
        train_seeds_by_tid[tid].add(int(ep["seed"]))
        if tid not in train_cfg_by_tid:
            train_cfg_by_tid[tid] = {
                "budget": int(ep["options"]["budget"]),
                "max_calls": int(ep["max_calls"]),
                "settle": float(ep["settle"]),
                "time_limit": float(ep["time_limit"]),
                "wall_limit": float(ep["wall_limit"]),
            }

    print(f"[init] Loaded val.parquet ({len(val_rows)} rows), train.parquet ({len(train_rows)} rows, {len(train_tids)} tasks), all_14_parquets ({len(all_14_tids)} unique tasks)")

    # 2. Load catalog.csv, corpus_606, allowlist
    catalog: dict[str, dict[str, str]] = {}
    with open(CATALOG_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            catalog[row["case"]] = row

    corpus_606: list[dict[str, Any]] = json.loads(CORPUS_606_JSON.read_text(encoding="utf-8"))
    allowlist_data = json.loads(ALLOWLIST_JSON.read_text(encoding="utf-8"))
    allowlist_set = set(allowlist_data["tasks"])

    # =========================================================================
    # GROUP 1: probe_unseen_agx200 (200 rows)
    # =========================================================================
    excl_agx = all_14_tids | set(DEFAULT_QUARANTINE_TASKS) | set(BLOCKLIST_TASKS.keys())
    unused_agx_by_skill: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for p in sorted(MUJOCO_ENVS.iterdir()):
        if not p.is_dir() or not p.name.startswith("agx8000__"):
            continue
        tid = p.name
        if tid in excl_agx:
            continue
        tm_p = p / "task_manifest.json"
        if not tm_p.is_file():
            continue
        tm = json.loads(tm_p.read_text(encoding="utf-8"))
        if not (tm.get("split") == "train" and tm.get("tier") == "tier1_gold" and tm.get("gate2_verdict") == "success"):
            continue
        if not (p / "scene_rl.xml").is_file() or not (p / "init_qpos.npy").is_file():
            continue
        if tid not in catalog and not _task_is_ready(TASKS_ROOT / tid):
            continue
        instr = str(tm.get("instruction") or "")
        sk = classify_skill(tid, instr, str(tm.get("category") or ""), "robouniverse_agilex")
        unused_agx_by_skill[sk].append({"tid": tid, "skill": sk, "instr": instr})

    total_unused_agx = sum(len(v) for v in unused_agx_by_skill.values())
    print(f"[agx200] Found {total_unused_agx} eligible unused agx8000 tier1_gold train gate2=success tasks on disk")

    # Deterministic shuffle within each skill bucket and pick a generous download buffer (~1.6x quota)
    quota_map = dict(AGX200_QUOTAS)
    buffer_tids: list[str] = []
    ordered_by_skill: dict[str, list[dict[str, Any]]] = {}
    for sk in sorted(unused_agx_by_skill.keys()):
        items = list(unused_agx_by_skill[sk])
        rng.shuffle(items)
        # Prefer tasks already cached in data/tasks first to save time, while keeping deterministic order
        items.sort(key=lambda x: (0 if _task_is_ready(TASKS_ROOT / x["tid"]) else 1))
        ordered_by_skill[sk] = items
        q = quota_map.get(sk, 0)
        if q > 0:
            buf_n = min(len(items), max(q + 15, int(q * 1.6)))
            buffer_tids.extend(x["tid"] for x in items[:buf_n])
        elif sk in ("tool_use_utensil", "pour_scoop_transfer"):
            buffer_tids.extend(x["tid"] for x in items)

    buffer_tids = list(dict.fromkeys(buffer_tids))
    dl_statuses = _ensure_tasks_downloaded(buffer_tids, catalog, workers=16)
    dl_counts = Counter(dl_statuses.values())
    print(f"[agx200] Buffer download summary ({len(buffer_tids)} candidates): {dict(dl_counts)}")

    # Lint all downloaded buffer candidates
    lint_pass_by_skill: dict[str, list[dict[str, Any]]] = defaultdict(list)
    lint_drops: dict[str, list[str]] = {}
    lint_drop_reasons = Counter()
    for sk, items in ordered_by_skill.items():
        for item in items:
            tid = item["tid"]
            if dl_statuses.get(tid) not in ("cached", "downloaded"):
                continue
            ok, reasons = lint_agx_task(tid)
            if ok:
                lint_pass_by_skill[sk].append(item)
            else:
                lint_drops[tid] = reasons
                for r in reasons:
                    lint_drop_reasons[r] += 1

    print(f"[agx200] Static verifier & XML lint passed: {sum(len(v) for v in lint_pass_by_skill.values())}, dropped: {len(lint_drops)} ({dict(lint_drop_reasons)})")

    # Select exact 200 stratified tasks across deserts
    selected_agx: list[dict[str, Any]] = []
    selected_agx_set: set[str] = set()
    for sk, q in AGX200_QUOTAS:
        avail = [x for x in lint_pass_by_skill[sk] if x["tid"] not in selected_agx_set]
        take = avail[:q]
        selected_agx.extend(take)
        selected_agx_set.update(x["tid"] for x in take)
        print(f"  [agx200] desert {sk:26s}: target={q:2d}, lint_clean_avail={len(avail):2d}, selected={len(take):2d}")

    # Top up to exact 200 if any desert fell short after lint
    if len(selected_agx) < 200:
        need = 200 - len(selected_agx)
        print(f"  [agx200] Topping up {need} remaining slots from desert surpluses...")
        for sk in AGX200_OVERFLOW_ORDER:
            if need <= 0:
                break
            avail = [x for x in lint_pass_by_skill[sk] if x["tid"] not in selected_agx_set]
            take = avail[:need]
            selected_agx.extend(take)
            selected_agx_set.update(x["tid"] for x in take)
            need -= len(take)
            if take:
                print(f"    + {len(take)} from {sk}")

    assert len(selected_agx) == 200, f"Expected 200 unseen agx8000 tasks, got {len(selected_agx)}"
    assert not (selected_agx_set & all_14_tids), f"OVERLAP DETECTED: {selected_agx_set & all_14_tids}"

    # =========================================================================
    # GROUP 2: probe_untested_hard97 (97 rows)
    # =========================================================================
    hard97_items = sorted(
        [r for r in corpus_606 if r["state_s30"] == "hard_staging" and int(r["n_eps_all"]) == 0],
        key=lambda x: (x["family"], x["tid"]),
    )
    assert len(hard97_items) == 97, f"Expected 97 untested hard_staging tasks, got {len(hard97_items)}"
    for item in hard97_items:
        assert item["tid"] in train_cfg_by_tid, f"hard97 task missing from train.parquet: {item['tid']}"
    print(f"[hard97] Selected exact 97 untested hard_staging tasks: {dict(Counter(x['family'] for x in hard97_items))}")

    # =========================================================================
    # GROUP 3 & 4: probe_retired_opr60 (60 rows) & probe_retired_static30 (30 rows)
    # =========================================================================
    # Prioritize S20 & S30 retired_mastered, with <=1 physical layout seen first (direct memorization probe!)
    def _ret_priority(r: dict[str, Any]) -> tuple[int, int, str]:
        in_s20 = 0 if r["state_s20"] == "retired_mastered" else 1
        low_layout = 0 if int(r.get("uniq_seeds_all", 0)) <= 1 else 1
        return (in_s20, low_layout, r["tid"])

    mj_ret_targets = [
        ("robouniverse_agilex", 20, 10),
        ("robolab_franka", 15, 8),
        ("robouniverse_franka", 13, 6),
    ]

    # Pre-verify OPR actually moves objects on seed=17 on CPU for candidate pool!
    mj_ret_cands_by_fam: dict[str, list[dict[str, Any]]] = {}
    all_mj_ret_tids: list[str] = []
    for fam, target_n, _ in mj_ret_targets:
        cands = [
            r for r in corpus_606
            if r["family"] == fam
            and r["state_s30"] == "retired_mastered"
            and r["tid"] in allowlist_set
        ]
        cands.sort(key=_ret_priority)
        mj_ret_cands_by_fam[fam] = cands
        all_mj_ret_tids.extend(r["tid"] for r in cands)

    print(f"[retired_opr60] Running live CPU OPR verification (seed=17) on {len(all_mj_ret_tids)} allowlisted retired candidates...")
    opr_cpu_results = verify_opr_on_cpu(all_mj_ret_tids, seed=17)

    selected_opr60: list[dict[str, Any]] = []
    selected_static30: list[dict[str, Any]] = []
    opr60_cpu_log: dict[str, dict[str, Any]] = {}

    for fam, target_n, static_n in mj_ret_targets:
        cands = mj_ret_cands_by_fam[fam]
        passing = [
            r for r in cands
            if opr_cpu_results.get(r["tid"], {}).get("applied") is True
            and int(opr_cpu_results.get(r["tid"], {}).get("n_moved_bodies", 0)) >= 1
        ]
        assert len(passing) >= target_n, (
            f"Not enough OPR-active retired tasks for {fam}: need {target_n}, got {len(passing)} "
            f"(out of {len(cands)})"
        )
        chosen = passing[:target_n]
        selected_opr60.extend(chosen)
        selected_static30.extend(chosen[:static_n])
        for r in chosen:
            opr60_cpu_log[r["tid"]] = opr_cpu_results[r["tid"]]
        n_s20 = sum(1 for r in chosen if r["state_s20"] == "retired_mastered")
        n_1lay = sum(1 for r in chosen if int(r.get("uniq_seeds_all", 0)) <= 1)
        print(
            f"  [retired_opr60] {fam:22s}: selected={len(chosen)} (static paired={static_n}), "
            f"S20-retired={n_s20}/{len(chosen)}, <=1-seed-seen={n_1lay}/{len(chosen)}, "
            f"100% live-OPR-moved on seed=17"
        )

    # LIBERO: 12 retired tasks where seed=45 is strictly UNSEEN in train.parquet (and != val seed 40)
    lib_cands = [
        r for r in corpus_606
        if r["family"] == "libero_franka"
        and r["state_s30"] == "retired_mastered"
        and 45 not in train_seeds_by_tid[r["tid"]]
    ]
    lib_cands.sort(key=_ret_priority)
    # Stratify across libero suites (goal, spatial, 10, object) so it's not all libero_object
    lib_by_suite: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in lib_cands:
        lib_by_suite[r["tid"].split("/")[0]].append(r)

    chosen_lib: list[dict[str, Any]] = []
    # Round-robin across suites, preferring S20-retired first
    suite_order = ["libero_spatial", "libero_goal", "libero_10", "libero_object"]
    # First pass: take S20-retired round-robin
    s20_queues = {s: [r for r in lib_by_suite[s] if r["state_s20"] == "retired_mastered"] for s in suite_order}
    while len(chosen_lib) < 12 and any(s20_queues.values()):
        for s in suite_order:
            if len(chosen_lib) >= 12:
                break
            if s20_queues[s]:
                chosen_lib.append(s20_queues[s].pop(0))
    # Fallback pass if <12 S20-retired: take remaining S30-retired
    if len(chosen_lib) < 12:
        chosen_ids = {r["tid"] for r in chosen_lib}
        for r in lib_cands:
            if len(chosen_lib) >= 12:
                break
            if r["tid"] not in chosen_ids:
                chosen_lib.append(r)
                chosen_ids.add(r["tid"])

    assert len(chosen_lib) == 12, f"Expected 12 LIBERO retired tasks with unseen seed=45, got {len(chosen_lib)}"
    selected_opr60.extend(chosen_lib)
    selected_static30.extend(chosen_lib[:6])
    print(
        f"  [retired_opr60] {'libero_franka':22s}: selected=12 (static paired=6), "
        f"suites={dict(Counter(r['tid'].split('/')[0] for r in chosen_lib))}, seed=45 strictly unseen in train"
    )

    assert len(selected_opr60) == 60, f"Expected 60 retired_opr60 rows, got {len(selected_opr60)}"
    assert len(selected_static30) == 30, f"Expected 30 retired_static30 rows, got {len(selected_static30)}"

    # =========================================================================
    # BUILD ALL ROWS WITH 100% val.parquet SCHEMA FIDELITY
    # =========================================================================
    rows: list[dict[str, Any]] = []
    idx = 0

    def _make_mj_row(
        tid: str,
        data_source: str,
        seed: int,
        budget: int,
        max_calls: int,
        obj_pose_rand: str,
        settle: float = 1.0,
        time_limit: float = 3600.0,
        wall_limit: float = 2400.0,
    ) -> dict[str, Any]:
        nonlocal idx
        r = copy.deepcopy(mj_template)
        r["data_source"] = data_source
        r["prompt"] = [{"role": "user", "content": tid}]
        r["extra_info"]["index"] = idx
        idx += 1
        ep = r["extra_info"]["episode"]
        ep["task"] = tid
        ep["seed"] = int(seed)
        ep["settle"] = float(settle)
        ep["time_limit"] = float(time_limit)
        ep["max_calls"] = int(max_calls)
        ep["wall_limit"] = float(wall_limit)
        opts = ep["options"]
        opts["terminate_on_success"] = None
        opts["budget"] = int(budget)
        opts["rgbd_realism"] = "off"
        opts["visual_dr"] = "off"
        opts["obj_pose_rand"] = obj_pose_rand
        return r

    def _make_libero_row(
        tid: str,
        data_source: str,
        seed: int,
        budget: int,
        max_calls: int,
        settle: float = 1.0,
        time_limit: float = 3600.0,
        wall_limit: float = 2400.0,
    ) -> dict[str, Any]:
        nonlocal idx
        r = copy.deepcopy(lib_template)
        r["data_source"] = data_source
        r["prompt"] = [{"role": "user", "content": tid}]
        r["extra_info"]["index"] = idx
        idx += 1
        ep = r["extra_info"]["episode"]
        ep["task"] = tid
        ep["seed"] = int(seed)
        ep["settle"] = float(settle)
        ep["time_limit"] = float(time_limit)
        ep["max_calls"] = int(max_calls)
        ep["wall_limit"] = float(wall_limit)
        opts = ep["options"]
        opts["terminate_on_success"] = False
        opts["budget"] = int(budget)
        opts["rgbd_realism"] = "off"
        opts["visual_dr"] = None
        opts["obj_pose_rand"] = None
        return r

    # 1. probe_unseen_agx200 (200)
    for item in selected_agx:
        rows.append(
            _make_mj_row(
                tid=item["tid"],
                data_source="rstack/probe_unseen_agx200",
                seed=0,
                budget=460,
                max_calls=60,
                obj_pose_rand="off",
            )
        )

    # 2. probe_untested_hard97 (97)
    for item in hard97_items:
        tid = item["tid"]
        cfg = train_cfg_by_tid[tid]
        rows.append(
            _make_mj_row(
                tid=tid,
                data_source="rstack/probe_untested_hard97",
                seed=0,
                budget=cfg["budget"],
                max_calls=cfg["max_calls"],
                obj_pose_rand="off",
                settle=cfg["settle"],
                time_limit=cfg["time_limit"],
                wall_limit=cfg["wall_limit"],
            )
        )

    # 3. probe_retired_opr60 (60)
    for item in selected_opr60:
        tid = item["tid"]
        cfg = train_cfg_by_tid[tid]
        if item["family"] == "libero_franka":
            rows.append(
                _make_libero_row(
                    tid=tid,
                    data_source="rstack/probe_retired_opr60",
                    seed=45,
                    budget=cfg["budget"],
                    max_calls=cfg["max_calls"],
                    settle=cfg["settle"],
                    time_limit=cfg["time_limit"],
                    wall_limit=cfg["wall_limit"],
                )
            )
        else:
            rows.append(
                _make_mj_row(
                    tid=tid,
                    data_source="rstack/probe_retired_opr60",
                    seed=17,
                    budget=cfg["budget"],
                    max_calls=cfg["max_calls"],
                    obj_pose_rand=OPR_FORCED_JSON,
                    settle=cfg["settle"],
                    time_limit=cfg["time_limit"],
                    wall_limit=cfg["wall_limit"],
                )
            )

    # 4. probe_retired_static30 (30)
    for item in selected_static30:
        tid = item["tid"]
        cfg = train_cfg_by_tid[tid]
        if item["family"] == "libero_franka":
            rows.append(
                _make_libero_row(
                    tid=tid,
                    data_source="rstack/probe_retired_static30",
                    seed=0,
                    budget=cfg["budget"],
                    max_calls=cfg["max_calls"],
                    settle=cfg["settle"],
                    time_limit=cfg["time_limit"],
                    wall_limit=cfg["wall_limit"],
                )
            )
        else:
            rows.append(
                _make_mj_row(
                    tid=tid,
                    data_source="rstack/probe_retired_static30",
                    seed=0,
                    budget=cfg["budget"],
                    max_calls=cfg["max_calls"],
                    obj_pose_rand="off",
                    settle=cfg["settle"],
                    time_limit=cfg["time_limit"],
                    wall_limit=cfg["wall_limit"],
                )
            )

    assert len(rows) == 387, f"Expected 387 total rows, got {len(rows)}"

    # Write probe_val.parquet using exact val.parquet PyArrow schema!
    out_pq = DST_DIR / "probe_val.parquet"
    out_tbl = pa.Table.from_pylist(rows, schema=val_schema)
    pq.write_table(out_tbl, out_pq)
    print(f"\n[write] {out_pq}: {out_tbl.num_rows} rows")

    # Symlink val.parquet -> probe_val.parquet AND train.parquet -> 606 train.parquet
    val_link = DST_DIR / "val.parquet"
    if val_link.exists() or val_link.is_symlink():
        val_link.unlink()
    val_link.symlink_to(out_pq.name)

    train_link = DST_DIR / "train.parquet"
    if train_link.exists() or train_link.is_symlink():
        train_link.unlink()
    train_link.symlink_to(DS_606 / "train.parquet")

    # Copy curriculum JSON configs for seamless --data-dir launch
    for fname in ("v12_difficulty_profile.json", "v12_sample_mixer_curriculum_config.json"):
        shutil.copy2(DS_606 / fname, DST_DIR / fname)
    print(f"[write] Created symlinks (val.parquet, train.parquet) & copied curriculum JSONs into {DST_DIR}")

    # =========================================================================
    # RIGOROUS VALIDATION
    # =========================================================================
    reloaded_tbl = pq.read_table(out_pq)
    assert reloaded_tbl.schema.equals(val_schema), (
        f"SCHEMA MISMATCH!\nGot:\n{reloaded_tbl.schema}\nExpected:\n{val_schema}"
    )
    reloaded_rows = reloaded_tbl.to_pylist()
    assert len(reloaded_rows) == 387

    ds_counts = Counter(r["data_source"] for r in reloaded_rows)
    assert ds_counts == {
        "rstack/probe_unseen_agx200": 200,
        "rstack/probe_untested_hard97": 97,
        "rstack/probe_retired_opr60": 60,
        "rstack/probe_retired_static30": 30,
    }, f"Unexpected data_source counts: {ds_counts}"

    # Verify 0 stale paths
    raw_txt = json.dumps(reloaded_rows)
    for bad in ("robouniverse-mujoco-v12_5_rebased", "robouniverse-mujoco-v12_5/", "robouniverse-mujoco-v12_4", "rstack_v12_5/"):
        assert bad not in raw_txt, f"Stale path found: {bad}"

    # Verify 0 overlap between probe_unseen_agx200 and val.parquet / train.parquet / all 14 parquets
    agx200_tids = {r["extra_info"]["episode"]["task"] for r in reloaded_rows if r["data_source"] == "rstack/probe_unseen_agx200"}
    assert len(agx200_tids) == 200
    assert not (agx200_tids & val_tids), f"LEAK vs val.parquet: {agx200_tids & val_tids}"
    assert not (agx200_tids & train_tids), f"LEAK vs train.parquet: {agx200_tids & train_tids}"
    assert not (agx200_tids & all_14_tids), f"LEAK vs 14 parquets: {agx200_tids & all_14_tids}"

    # Verify prompt == [{"role": "user", "content": task}] and unique indices
    indices = [r["extra_info"]["index"] for r in reloaded_rows]
    assert len(set(indices)) == len(reloaded_rows), "Duplicate extra_info.index!"
    for r in reloaded_rows:
        tid = r["extra_info"]["episode"]["task"]
        assert r["prompt"] == [{"role": "user", "content": tid}], f"Prompt mismatch on {tid}"
        assert r["extra_info"]["episode"]["options"]["rgbd_realism"] == "off"

    # Verify probe_retired_static30 is an exact subset of probe_retired_opr60
    opr60_tids = {r["extra_info"]["episode"]["task"] for r in reloaded_rows if r["data_source"] == "rstack/probe_retired_opr60"}
    static30_tids = {r["extra_info"]["episode"]["task"] for r in reloaded_rows if r["data_source"] == "rstack/probe_retired_static30"}
    assert static30_tids.issubset(opr60_tids), "probe_retired_static30 is not a subset of probe_retired_opr60!"

    # Verify LIBERO seeds in probe_retired_opr60 are strictly unseen in train.parquet
    for r in reloaded_rows:
        if r["data_source"] == "rstack/probe_retired_opr60" and r["extra_info"]["episode"]["task"].startswith("libero_"):
            tid = r["extra_info"]["episode"]["task"]
            sd = int(r["extra_info"]["episode"]["seed"])
            assert sd == 45 and sd not in train_seeds_by_tid[tid], f"LIBERO seed leak on {tid} seed={sd}"

    print("[validate] ALL schema, overlap, prompt, index, seed, and stale-path assertions PASSED!")

    # =========================================================================
    # LIVE CPU ENV-LOAD SANITY CHECK (3 sampled agx200 + 2 sampled retired_opr60)
    # =========================================================================
    agx_rows = [r for r in reloaded_rows if r["data_source"] == "rstack/probe_unseen_agx200"]
    opr_mj_rows = [
        r for r in reloaded_rows
        if r["data_source"] == "rstack/probe_retired_opr60"
        and not r["extra_info"]["episode"]["task"].startswith("libero_")
    ]
    agx_sample = [agx_rows[0], agx_rows[len(agx_rows) // 2], agx_rows[-1]]
    opr_sample = [opr_mj_rows[0], opr_mj_rows[-1]]
    print("\n[cpu-sanity] Loading 3 probe_unseen_agx200 + 2 probe_retired_opr60 rows through RoboUniverseBackend on CPU...")
    sanity_checks = cpu_backend_sanity_check(agx_sample, opr_sample)
    for sc in sanity_checks:
        assert sc["ok"], f"CPU sanity check failed: {sc}"
        if sc["group"] == "probe_retired_opr60":
            assert sc["opr_applied"] is True and (sc["opr_moved_bodies"] or 0) >= 1, f"OPR did not apply: {sc}"
        else:
            assert sc["opr_applied"] is False, f"OPR unexpectedly applied on clean agx200: {sc}"

    # Write manifest
    manifest = {
        "schema_identical_to_val_parquet": True,
        "total_rows": len(reloaded_rows),
        "data_source_counts": dict(ds_counts),
        "agx200_skill_counts": dict(Counter(x["skill"] for x in selected_agx)),
        "agx200_lint_drops": len(lint_drops),
        "agx200_lint_drop_reasons": dict(lint_drop_reasons),
        "hard97_family_counts": dict(Counter(x["family"] for x in hard97_items)),
        "retired_opr60_family_counts": dict(Counter(x["family"] for x in selected_opr60)),
        "retired_static30_family_counts": dict(Counter(x["family"] for x in selected_static30)),
        "overlap_checks": {
            "agx200_vs_val_parquet": 0,
            "agx200_vs_train_parquet": 0,
            "agx200_vs_all_14_parquets": 0,
            "libero_opr60_seed45_vs_train": 0,
        },
        "opr_forced_spec": OPR_FORCED_JSON,
        "opr_mujoco_seed": 17,
        "opr_libero_seed": 45,
        "opr60_live_cpu_verified_moved": len(opr60_cpu_log),
        "cpu_backend_sanity_checks": sanity_checks,
        "tasks": {
            "probe_unseen_agx200": [x["tid"] for x in selected_agx],
            "probe_untested_hard97": [x["tid"] for x in hard97_items],
            "probe_retired_opr60": [x["tid"] for x in selected_opr60],
            "probe_retired_static30": [x["tid"] for x in selected_static30],
        },
    }
    (DST_DIR / "probe_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nSUCCESS: Built & verified {out_pq} ({len(reloaded_rows)} rows) and manifest cleanly!")


if __name__ == "__main__":
    main()
