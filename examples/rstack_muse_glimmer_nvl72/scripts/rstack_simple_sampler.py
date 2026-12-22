#!/usr/bin/env python3
"""Ultra-Simple 2-Arm / 3-Bucket Weighted-Epoch Sampler for verl V1 Async RL.

Drop-in replacement for `rstack_curriculum_sampler_v12.py` exposing:
  - `HeterogeneousParquetRLHFDataset` (`data.custom_cls`)
  - `RStackSimpleSampler` (`trainer.v1.sampler.custom_sampler`, subclass of `StreamingDataloaderAsync`)
  - `SimpleSamplerEngine` (pure-Python, zero-Ray/torch core for deterministic unit testing)

Design (zero retirement, zero cooldown ladders, zero rigid family/bucket quotas):
  1. 2 Robot Arms ONLY: `single_arm` (LIBERO, RoboLab, RU-Franka) vs
     `twin_arm` (RU-AgileX / agx8000, RoboTwin, RoboDojo).
  2. 3 Online Difficulty Buckets ONLY:
       - `mixed` (default, and whenever 0 < sr < 1): w_mixed = 1.0
       - `hard`  (sr == 0.0 after hard_enter_hits):  w_hard  = 0.25
       - `easy`  (sr == 1.0 after easy_enter_hits):  w_easy  = 0.15
     Observes 100% of completed groups including DAPO-filtered 0/8 and 8/8 groups.
  3. Static arm balance weight w_arm(c) ~ N_c^(alpha - 1) (alpha=0.7, normalized to
     mean=1.0 across tasks, capped <= 2.5) computed ONCE from unique task counts.
     Combined per-task weight: w(task) = w_bucket(task) * w_arm(arm(task)).
  4. Weighted without-replacement epoch shuffles (exact p_i = w_i / max(w) inclusion
     per epoch + shuffle, with Efraimidis-Spirakis fallback on tiny pools), avoiding
     in-flight task duplicates and advancing a per-task monotonic seed cursor.
"""
from collections import Counter, OrderedDict, defaultdict
import copy
from dataclasses import dataclass
import json
import logging
import math
import os
from pathlib import Path
import random
import re
from typing import Any, Mapping, Sequence
import uuid

logger = logging.getLogger(__name__)

ARM_SINGLE = "single_arm"
ARM_TWIN = "twin_arm"
ALL_ARMS = (ARM_SINGLE, ARM_TWIN)

ROBOT_FRANKA = "franka_single"
ROBOT_AGILEX = "agilex_bimanual"
ROBOT_ARX5 = "arx5_bimanual"
ALL_ROBOTS = (ROBOT_FRANKA, ROBOT_AGILEX, ROBOT_ARX5)

FAM_LIBERO = "libero_franka"
FAM_ROBOLAB = "robolab_franka"
FAM_RU_FRANKA = "robouniverse_franka"
FAM_RU_AGILEX = "robouniverse_agilex"
FAM_ROBOTWIN = "robotwin_arx5"
ALL_FAMILIES5 = (FAM_LIBERO, FAM_ROBOLAB, FAM_RU_FRANKA, FAM_RU_AGILEX, FAM_ROBOTWIN)

GROUP_MODE_ARM2 = "arm2"
GROUP_MODE_ROBOT3 = "robot3"
GROUP_MODE_FAMILY5 = "family5"
VALID_GROUP_MODES = (GROUP_MODE_ARM2, GROUP_MODE_ROBOT3, GROUP_MODE_FAMILY5)

BUCKET_MIXED = "mixed"
BUCKET_HARD = "hard"
BUCKET_EASY = "easy"
ALL_BUCKETS = (BUCKET_MIXED, BUCKET_HARD, BUCKET_EASY)

SCHEMA_VERSION = "simple_sampler_state/1.0"
_RE_RU_FRANKA = re.compile(r"^\d{6}_")


# --------------------------------------------------------------------------- #
# Pure-Python Helpers & Parquet Loading
# --------------------------------------------------------------------------- #


def to_plain(obj: Any) -> Any:
    """Recursively convert numpy/pandas/OmegaConf containers & scalars to plain Python."""
    if isinstance(obj, dict):
        return {str(k): to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_plain(v) for v in obj]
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


def _normalize_path_list(val: Any) -> list[str]:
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


def sanitize_rstack_extra_info(extra: dict[str, Any]) -> dict[str, Any]:
    """Prune Arrow union-struct `None` keys across heterogeneous LIBERO + MuJoCo rows."""
    if not isinstance(extra, dict):
        return {}
    env = extra.get("env")
    if isinstance(env, dict):
        env_args = env.get("args")
        if isinstance(env_args, dict) and isinstance(env_args.get("args"), dict):
            env_args["args"] = {k: v for k, v in env_args["args"].items() if v is not None}
    ep = extra.get("episode")
    if isinstance(ep, dict) and isinstance(ep.get("options"), dict):
        ep["options"] = {k: v for k, v in ep["options"].items() if v is not None}
    fleet = extra.get("fleet")
    if isinstance(fleet, dict) and isinstance(fleet.get("vars"), dict):
        fleet["vars"] = {str(k): str(v) for k, v in fleet["vars"].items() if v is not None}
    if "length_shaping" in extra and extra["length_shaping"] is None:
        extra.pop("length_shaping", None)
    return extra


def classify_arm(task_id: str, metadata: Mapping[str, Any] | None = None) -> str:
    """Deterministically map a task ID / metadata into `single_arm` or `twin_arm`."""
    tid = str(task_id).strip()
    tid_low = tid.lower()
    if tid_low.startswith(("libero_", "robolab__")) or _RE_RU_FRANKA.match(tid):
        return ARM_SINGLE
    if tid_low.startswith(("agx", "robotwin__", "robodojo__")):
        return ARM_TWIN

    meta = metadata or {}
    arm_hint = str(meta.get("arm") or "").strip().lower()
    if arm_hint in ALL_ARMS:
        return arm_hint
    blob = " ".join(
        str(meta.get(k) or "") for k in ("embodiment", "family", "benchmark", "suite", "data_source")
    ).lower()
    if any(tok in blob for tok in ("agilex", "piper", "arx5", "robotwin", "robodojo", "dual")):
        return ARM_TWIN
    if any(tok in blob for tok in ("franka", "panda", "libero", "robolab")):
        return ARM_SINGLE
    raise ValueError(f"Cannot classify robot arm for task_id={task_id!r}, metadata={dict(meta)!r}")


def classify_robot3(task_id: str, metadata: Mapping[str, Any] | None = None) -> str:
    """Deterministically map a task ID / metadata into 3 robot embodiments:
    `franka_single`, `agilex_bimanual`, or `arx5_bimanual`.
    """
    tid = str(task_id).strip()
    tid_low = tid.lower()
    if tid_low.startswith(("libero_", "robolab__")) or _RE_RU_FRANKA.match(tid):
        return ROBOT_FRANKA
    if tid_low.startswith("robotwin__"):
        return ROBOT_ARX5
    if tid_low.startswith(("agx", "robodojo__")):
        return ROBOT_AGILEX

    meta = metadata or {}
    robot_hint = str(meta.get("robot") or meta.get("group") or "").strip().lower()
    if robot_hint in ALL_ROBOTS:
        return robot_hint
    blob = " ".join(
        str(meta.get(k) or "") for k in ("embodiment", "family", "benchmark", "suite", "data_source")
    ).lower()
    if any(tok in blob for tok in ("arx5", "robotwin")):
        return ROBOT_ARX5
    if any(tok in blob for tok in ("agilex", "piper", "robodojo")):
        return ROBOT_AGILEX
    if any(tok in blob for tok in ("franka", "panda", "libero", "robolab")):
        return ROBOT_FRANKA
    raise ValueError(f"Cannot classify robot3 embodiment for task_id={task_id!r}, metadata={dict(meta)!r}")


def classify_family5(task_id: str, metadata: Mapping[str, Any] | None = None) -> str:
    """Deterministically map a task ID / metadata into 5 benchmark/robot families:
    `libero_franka`, `robolab_franka`, `robouniverse_franka`, `robouniverse_agilex`, `robotwin_arx5`.
    """
    tid = str(task_id).strip()
    tid_low = tid.lower()
    if tid_low.startswith("libero_"):
        return FAM_LIBERO
    if tid_low.startswith("robolab__"):
        return FAM_ROBOLAB
    if _RE_RU_FRANKA.match(tid):
        return FAM_RU_FRANKA
    if tid_low.startswith("robotwin__"):
        return FAM_ROBOTWIN
    if tid_low.startswith(("agx", "robodojo__")):
        return FAM_RU_AGILEX

    meta = metadata or {}
    hint = str(meta.get("family") or meta.get("group") or "").strip().lower()
    if hint in ALL_FAMILIES5:
        return hint
    raise ValueError(f"Cannot classify family5 for task_id={task_id!r}, metadata={dict(meta)!r}")


def classify_group(
    task_id: str,
    group_mode: str = GROUP_MODE_ARM2,
    metadata: Mapping[str, Any] | None = None,
) -> str:
    if group_mode == GROUP_MODE_ARM2:
        return classify_arm(task_id, metadata)
    if group_mode == GROUP_MODE_ROBOT3:
        return classify_robot3(task_id, metadata)
    if group_mode == GROUP_MODE_FAMILY5:
        return classify_family5(task_id, metadata)
    raise ValueError(f"Unsupported group_mode={group_mode!r}; expected one of {VALID_GROUP_MODES}")


def load_heterogeneous_parquets(
    parquet_paths: Sequence[str | os.PathLike[str]],
) -> tuple[list[list[dict[str, Any]]], dict[str, list[tuple[int, int]]], dict[str, dict[str, Any]]]:
    """Load heterogeneous rstack parquets via pandas + plain dicts (zero Arrow struct concat)."""
    import pandas as pd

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
            row = to_plain(rec)
            extra = row.get("extra_info")
            row["extra_info"] = sanitize_rstack_extra_info(extra) if isinstance(extra, dict) else {}
            ep = row["extra_info"].get("episode") if isinstance(row["extra_info"].get("episode"), dict) else {}
            tid = str(ep.get("task") or "")
            if not tid:
                prompt = row.get("prompt")
                if isinstance(prompt, list) and prompt and isinstance(prompt[0], dict):
                    tid = str(prompt[0].get("content") or "")
            if not tid:
                raise ValueError(f"Row {row_idx} in {p} is missing extra_info.episode.task")

            file_rows.append(row)
            task_row_index[tid].append((src_idx, row_idx))
            if tid not in task_catalog:
                ds = str(row.get("data_source") or "")
                meta = {"task_id": tid, "data_source": ds}
                meta["arm"] = classify_arm(tid, meta)
                task_catalog[tid] = meta
        source_rows.append(file_rows)

    return source_rows, dict(task_row_index), task_catalog


def _resolve_filter_groups_metric_from_config(config: Any) -> str | None:
    """Re-resolve DAPO `filter_groups.metric` when `verl` suppresses it for custom samplers."""
    alg = getattr(config, "algorithm", None)
    if alg is None:
        return None
    fg = alg.get("filter_groups", None) if hasattr(alg, "get") else getattr(alg, "filter_groups", None)
    if fg is None:
        return None
    enabled = bool(fg.get("enable", False) if hasattr(fg, "get") else getattr(fg, "enable", False))
    if not enabled:
        return None
    metric = fg.get("metric", None) if hasattr(fg, "get") else getattr(fg, "metric", None)
    if not metric:
        raise ValueError("algorithm.filter_groups.metric must be set when group filtering is enabled")
    return str(metric)


def _rng_state_to_json(state: tuple[Any, ...]) -> list[Any]:
    return [int(state[0]), [int(x) for x in state[1]], state[2]]


def _rng_state_from_json(data: Sequence[Any]) -> tuple[Any, ...]:
    return (int(data[0]), tuple(int(x) for x in data[1]), data[2])


# --------------------------------------------------------------------------- #
# Layer 1: Pure-Python `SimpleSamplerConfig` & `SimpleSamplerEngine`
# --------------------------------------------------------------------------- #


@dataclass
class SimpleSamplerConfig:
    seed: int = 1337
    group_mode: str = GROUP_MODE_ARM2
    w_mixed: float = 1.0
    w_hard: float = 0.25
    w_easy: float = 0.15
    arm_alpha: float = 0.7
    arm_weight_cap: float = 2.5
    easy_enter_hits: int = 1
    hard_enter_hits: int = 1
    unwrap_seed_cursor: bool = True
    max_observed_uids: int = 4000
    init_state_path: str | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "SimpleSamplerConfig":
        if not data:
            return cls()
        plain = to_plain(dict(data))
        valid = set(cls.__dataclass_fields__.keys())
        return cls(**{k: v for k, v in plain.items() if k in valid and v is not None})


@dataclass
class TaskEntry:
    task_id: str
    arm: str
    bucket: str = BUCKET_MIXED
    seed_cursor: int = 0
    n_seen: int = 0
    consec_zero: int = 0
    consec_perfect: int = 0
    last_sr: float | None = None


class SimpleSamplerEngine:
    """Ultra-simple 2-arm / 3-bucket weighted without-replacement epoch sampler."""

    def __init__(
        self,
        tasks: Sequence[str] | Mapping[str, Mapping[str, Any]],
        config: SimpleSamplerConfig | Mapping[str, Any] | None = None,
    ) -> None:
        self.cfg = (
            copy.deepcopy(config)
            if isinstance(config, SimpleSamplerConfig)
            else SimpleSamplerConfig.from_dict(config)
        )
        if self.cfg.group_mode not in VALID_GROUP_MODES:
            raise ValueError(
                f"Unsupported group_mode={self.cfg.group_mode!r}; expected one of {VALID_GROUP_MODES}"
            )
        if self.cfg.group_mode == GROUP_MODE_FAMILY5:
            self.group_names = ALL_FAMILIES5
        elif self.cfg.group_mode == GROUP_MODE_ROBOT3:
            self.group_names = ALL_ROBOTS
        else:
            self.group_names = ALL_ARMS
        self.rng = random.Random(int(self.cfg.seed))
        self.global_steps: int = 0

        self.tasks: dict[str, TaskEntry] = {}
        if isinstance(tasks, Mapping):
            for tid in sorted(tasks.keys()):
                grp = classify_group(tid, self.cfg.group_mode, tasks[tid])
                self.tasks[str(tid)] = TaskEntry(task_id=str(tid), arm=grp)
        else:
            for tid in sorted(set(str(t) for t in tasks)):
                self.tasks[tid] = TaskEntry(task_id=tid, arm=classify_group(tid, self.cfg.group_mode))
        if not self.tasks:
            raise ValueError("SimpleSamplerEngine requires at least one task")

        self._task_ids: tuple[str, ...] = tuple(sorted(self.tasks.keys()))
        self.arm_counts: dict[str, int] = {
            grp: sum(1 for t in self.tasks.values() if t.arm == grp) for grp in self.group_names
        }
        self.arm_weights: dict[str, float] = self._compute_static_arm_weights()

        self.epoch_num: int = 0
        self.epoch_queue: list[str] = []
        self.inflight_uid_meta: dict[str, dict[str, Any]] = {}
        self._observed_uids: OrderedDict[str, None] = OrderedDict()
        self.counters: dict[str, int] = defaultdict(int)

        if self.cfg.init_state_path:
            init_p = Path(self.cfg.init_state_path)
            if not init_p.is_file():
                raise FileNotFoundError(f"SimpleSamplerConfig.init_state_path not found: {init_p}")
            self.load_state_dict(json.loads(init_p.read_text(encoding="utf-8")))
            self.inflight_uid_meta.clear()
            self._observed_uids.clear()
            self.global_steps = 0
            logger.info(
                "[SimpleSamplerEngine] Warm-started from %s: epoch_num=%d queue_rem=%d buckets=%s",
                init_p,
                self.epoch_num,
                len(self.epoch_queue),
                {b: sum(1 for t in self.tasks.values() if t.bucket == b) for b in ALL_BUCKETS},
            )

    def _compute_static_arm_weights(self) -> dict[str, float]:
        """Compute static w_group(c) ~ N_c^(alpha - 1), normalized to mean=1.0 across tasks, capped."""
        n_total = len(self.tasks)
        alpha = float(self.cfg.arm_alpha)
        cap = float(self.cfg.arm_weight_cap)
        raw = {grp: (cnt ** (alpha - 1.0)) for grp, cnt in self.arm_counts.items() if cnt > 0}
        mean_raw = sum(self.arm_counts[g] * raw[g] for g in raw) / float(n_total)
        return {grp: (min(cap, raw[grp] / mean_raw) if grp in raw else 0.0) for grp in self.group_names}

    def bucket_weight(self, bucket: str) -> float:
        if bucket == BUCKET_MIXED:
            return float(self.cfg.w_mixed)
        if bucket == BUCKET_HARD:
            return float(self.cfg.w_hard)
        if bucket == BUCKET_EASY:
            return float(self.cfg.w_easy)
        raise ValueError(f"Unknown bucket: {bucket!r}")

    def task_weight(self, task_id: str) -> float:
        t = self.tasks[task_id]
        return max(1e-9, self.bucket_weight(t.bucket) * self.arm_weights[t.arm])

    @property
    def observed_uids(self) -> set[str]:
        return set(self._observed_uids.keys())

    def set_step(self, step: int) -> None:
        self.global_steps = int(step)

    def _build_epoch_queue(self) -> list[str]:
        """Build a weighted without-replacement epoch with exact p_i = w_i / w_max inclusion."""
        weights = {tid: self.task_weight(tid) for tid in self._task_ids}
        w_max = max(weights.values())
        epoch = [tid for tid, w in weights.items() if self.rng.random() < (w / w_max)]
        if not epoch:
            # Extremely rare fallback: pick top-1 by Efraimidis-Spirakis
            epoch = [max(self._task_ids, key=lambda tid: math.log(max(1e-12, self.rng.random())) / weights[tid])]
        self.rng.shuffle(epoch)
        self.epoch_num += 1
        return epoch

    def _inflight_task_set(self) -> set[str]:
        return {str(m["task_id"]) for m in self.inflight_uid_meta.values() if "task_id" in m}

    def sample_tasks(self, n: int) -> list[tuple[str, int]]:
        """Sample `n` `(task_id, seed_cursor)` pairs via weighted without-replacement epochs."""
        if n <= 0:
            return []
        inflight = self._inflight_task_set()
        chosen: list[tuple[str, int]] = []
        chosen_tids: set[str] = set()

        for _ in range(n):
            excluded = inflight | chosen_tids
            picked: str | None = None

            # 1. Scan current epoch queue for first non-excluded task
            for idx, tid in enumerate(self.epoch_queue):
                if tid not in excluded:
                    picked = self.epoch_queue.pop(idx)
                    break

            # 2. If none in current queue, regenerate a fresh epoch with updated bucket weights
            if picked is None:
                deferred = list(self.epoch_queue)
                deferred_set = set(deferred)
                new_epoch = self._build_epoch_queue()
                self.epoch_queue = deferred + [t for t in new_epoch if t not in deferred_set]
                for idx, tid in enumerate(self.epoch_queue):
                    if tid not in excluded:
                        picked = self.epoch_queue.pop(idx)
                        break

            # 3. Tiny-pool safeguard: if non-excluded tasks exist outside the thinned epoch,
            #    pick one via Efraimidis-Spirakis (log(u) / w) so we never duplicate an in-flight task.
            if picked is None:
                free = [t for t in self._task_ids if t not in excluded]
                if free:
                    picked = max(
                        free,
                        key=lambda tid: math.log(max(1e-12, self.rng.random())) / self.task_weight(tid),
                    )
                else:
                    # Every task is simultaneously in-flight; fall back to queue head so we never stall.
                    if not self.epoch_queue:
                        self.epoch_queue = self._build_epoch_queue()
                    picked = self.epoch_queue.pop(0)

            entry = self.tasks[picked]
            seed_cursor = int(entry.seed_cursor)
            entry.seed_cursor += 1
            chosen.append((picked, seed_cursor))
            chosen_tids.add(picked)
            self.counters["total_dispatched"] += 1
            self.counters[f"dispatched_{entry.arm}"] += 1
            self.counters[f"dispatched_{entry.bucket}"] += 1

        return chosen

    def register_inflight(self, uid: str, task_id: str, dispatch_step: int = 0) -> None:
        entry = self.tasks.get(task_id)
        self.inflight_uid_meta[str(uid)] = {
            "task_id": str(task_id),
            "arm": entry.arm if entry is not None else classify_group(task_id, self.cfg.group_mode),
            "dispatch_step": int(dispatch_step),
        }

    def release_inflight(self, uids: Sequence[str] | set[str]) -> None:
        for uid in uids:
            self.inflight_uid_meta.pop(str(uid), None)

    def get_inflight_task_id(self, uid: str) -> str | None:
        meta = self.inflight_uid_meta.get(str(uid))
        return str(meta["task_id"]) if meta and "task_id" in meta else None

    def observe_group(
        self,
        uid: str,
        task_id: str,
        raw_rewards: Sequence[float],
        global_step: int = 0,
    ) -> str | None:
        """Observe one completed group (including DAPO-filtered 0/8 & 8/8) and update bucket."""
        uid_s = str(uid)
        if uid_s in self._observed_uids:
            return None
        self._observed_uids[uid_s] = None
        while len(self._observed_uids) > int(self.cfg.max_observed_uids):
            self._observed_uids.popitem(last=False)

        if task_id not in self.tasks or not raw_rewards:
            return None
        self.global_steps = max(self.global_steps, int(global_step))

        n_pass = sum(1 for r in raw_rewards if float(r) >= 0.5)
        sr = n_pass / float(len(raw_rewards))
        t = self.tasks[task_id]
        t.n_seen += 1
        t.last_sr = sr

        if 0.0 < sr < 1.0:
            t.bucket = BUCKET_MIXED
            t.consec_zero = 0
            t.consec_perfect = 0
            self.counters["observed_mixed"] += 1
        elif sr == 0.0:
            t.consec_zero += 1
            t.consec_perfect = 0
            if t.consec_zero >= int(self.cfg.hard_enter_hits):
                t.bucket = BUCKET_HARD
            elif t.bucket == BUCKET_EASY:
                t.bucket = BUCKET_MIXED
            self.counters["observed_hard"] += 1
        else:  # sr == 1.0
            t.consec_perfect += 1
            t.consec_zero = 0
            if t.consec_perfect >= int(self.cfg.easy_enter_hits):
                t.bucket = BUCKET_EASY
            elif t.bucket == BUCKET_HARD:
                t.bucket = BUCKET_MIXED
            self.counters["observed_easy"] += 1

        self.counters["total_observed"] += 1
        return t.bucket

    def get_metrics(self) -> dict[str, float]:
        bucket_counts = Counter(t.bucket for t in self.tasks.values())
        arm_mass = {
            grp: sum(self.task_weight(t.task_id) for t in self.tasks.values() if t.arm == grp)
            for grp in self.group_names
        }
        tot_mass = max(1e-9, sum(arm_mass.values()))
        metrics: dict[str, float] = {
            "simple_sampler/epoch_num": float(self.epoch_num),
            "simple_sampler/queue_remaining": float(len(self.epoch_queue)),
            "simple_sampler/inflight_groups": float(len(self.inflight_uid_meta)),
            "simple_sampler/total_dispatched": float(self.counters["total_dispatched"]),
            "simple_sampler/total_observed": float(self.counters["total_observed"]),
        }
        for b in ALL_BUCKETS:
            metrics[f"simple_sampler/n_{b}"] = float(bucket_counts[b])
        for grp in self.group_names:
            metrics[f"simple_sampler/weight_share_{grp}"] = float(arm_mass[grp] / tot_mass)
            metrics[f"simple_sampler/dispatched_{grp}"] = float(self.counters[f"dispatched_{grp}"])
        return metrics

    def state_dict(self, global_steps: int | None = None) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "global_steps": int(self.global_steps if global_steps is None else global_steps),
            "rng_state": _rng_state_to_json(self.rng.getstate()),
            "epoch_num": int(self.epoch_num),
            "epoch_queue": list(self.epoch_queue),
            "tasks": {
                tid: {
                    "bucket": t.bucket,
                    "seed_cursor": int(t.seed_cursor),
                    "n_seen": int(t.n_seen),
                    "consec_zero": int(t.consec_zero),
                    "consec_perfect": int(t.consec_perfect),
                    "last_sr": t.last_sr,
                }
                for tid, t in self.tasks.items()
            },
            "inflight_uid_meta": {uid: dict(m) for uid, m in self.inflight_uid_meta.items()},
            "observed_uids": list(self._observed_uids.keys()),
            "counters": dict(self.counters),
        }

    def load_state_dict(self, data: Mapping[str, Any]) -> None:
        self.global_steps = int(data.get("global_steps", self.global_steps))
        if data.get("rng_state") is not None:
            self.rng.setstate(_rng_state_from_json(data["rng_state"]))
        self.epoch_num = int(data.get("epoch_num", 0))
        self.epoch_queue = [str(t) for t in (data.get("epoch_queue") or []) if str(t) in self.tasks]
        for tid, raw in (data.get("tasks") or {}).items():
            if tid not in self.tasks:
                continue
            t = self.tasks[tid]
            t.bucket = str(raw.get("bucket", BUCKET_MIXED))
            t.seed_cursor = int(raw.get("seed_cursor", 0))
            t.n_seen = int(raw.get("n_seen", 0))
            t.consec_zero = int(raw.get("consec_zero", 0))
            t.consec_perfect = int(raw.get("consec_perfect", 0))
            t.last_sr = raw.get("last_sr", None)
        self.inflight_uid_meta = {
            str(uid): dict(m) for uid, m in (data.get("inflight_uid_meta") or {}).items()
        }
        self._observed_uids.clear()
        for uid in data.get("observed_uids") or []:
            self._observed_uids[str(uid)] = None
        while len(self._observed_uids) > int(self.cfg.max_observed_uids):
            self._observed_uids.popitem(last=False)
        self.counters = defaultdict(int, {str(k): int(v) for k, v in (data.get("counters") or {}).items()})

    def save_atomic(self, path: str | os.PathLike[str], global_steps: int | None = None) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f"{target.name}.tmp.{os.getpid()}")
        payload = json.dumps(self.state_dict(global_steps=global_steps), indent=2, sort_keys=True)
        with tmp.open("w", encoding="utf-8") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
        return target


# --------------------------------------------------------------------------- #
# Layer 2: `verl` V1 `HeterogeneousParquetRLHFDataset` & `RStackSimpleSampler`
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
    from verl.utils.dataset.rl_dataset import collate_fn
    from verl.utils.tensor import tensordict_utils as tu

    _HAS_VERL = True
except ImportError:  # pragma: no cover - pure-Python environments without verl
    _HAS_VERL = False
    _TorchDataset = object  # type: ignore[misc,assignment]


class _SimpleDataLoaderStub:
    """Minimal stateful dataloader stub for `StreamingDataloaderAsync`'s `data.pt` hook."""

    def __init__(self, owner: Any) -> None:
        self._owner = owner

    def state_dict(self) -> dict[str, Any]:
        return {"simple_sampler": True, "global_steps": int(getattr(self._owner, "global_steps", 0))}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        del state


if _HAS_VERL:

    class HeterogeneousParquetRLHFDataset(_TorchDataset):
        """Drop-in `RLHFDataset` (`data.custom_cls`) for heterogeneous rstack parquets."""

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
                for rec in pd.read_parquet(p).to_dict(orient="records"):
                    row = to_plain(rec)
                    row["extra_info"] = sanitize_rstack_extra_info(row.get("extra_info") or {})
                    rows.append(row)

            if self.max_samples > 0 and self.max_samples < len(rows):
                shuffle = bool(config.get("shuffle", False)) if hasattr(config, "get") else False
                seed = config.get("seed", None) if hasattr(config, "get") else None
                if shuffle:
                    idx = np.random.default_rng(seed).choice(len(rows), size=self.max_samples, replace=False)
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

    class RStackSimpleSampler(StreamingDataloaderAsync):
        """`verl` V1 async dataloader wrapping `SimpleSamplerEngine` with zero `verl` core edits."""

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
        ) -> None:
            resolved_metric = (
                filter_groups_metric
                if filter_groups_metric is not None
                else _resolve_filter_groups_metric_from_config(config)
            )
            sampler_cfg = config.trainer.v1.sampler
            raw_sk = (
                sampler_cfg.get("sampler_kwargs", None)
                if hasattr(sampler_cfg, "get")
                else getattr(sampler_cfg, "sampler_kwargs", None)
            )
            self._sampler_kwargs_dict: dict[str, Any] = to_plain(raw_sk) if raw_sk is not None else {}

            super().__init__(
                config=config,
                tokenizer=tokenizer,
                processor=processor,
                llm_client=llm_client,
                teacher_client=teacher_client,
                reward_loop_worker_handles=reward_loop_worker_handles,
                filter_groups_metric=resolved_metric,
            )

        def _build_train_dataloader(self, tokenizer, processor) -> None:
            del tokenizer, processor
            sk = getattr(self, "_sampler_kwargs_dict", None) or {}
            source_parquets = _normalize_path_list(sk.get("source_parquets")) or _normalize_path_list(
                self.config.data.train_files
            )
            if not source_parquets:
                raise ValueError("RStackSimpleSampler requires source_parquets or data.train_files")

            self._source_rows, self._task_row_index, task_catalog = load_heterogeneous_parquets(source_parquets)

            cfg_dict: dict[str, Any] = {}
            cfg_path = sk.get("sampler_config") or sk.get("curriculum_config")
            if cfg_path and Path(cfg_path).is_file():
                cfg_dict.update(json.loads(Path(cfg_path).read_text(encoding="utf-8")))
            valid_keys = set(SimpleSamplerConfig.__dataclass_fields__.keys())
            for k, v in sk.items():
                if k in valid_keys and v is not None:
                    cfg_dict[k] = v
            if "seed" not in cfg_dict and self.config.data.get("seed", None) is not None:
                cfg_dict["seed"] = int(self.config.data.seed)

            self.engine = SimpleSamplerEngine(tasks=task_catalog, config=SimpleSamplerConfig.from_dict(cfg_dict))
            self.gen_batch_size = resolve_gen_batch_size(self.config)
            self.train_dataset_size = sum(len(rows) for rows in self._source_rows)
            self.steps_per_epoch = max(1, self.train_dataset_size // int(self.config.data.train_batch_size))
            self.train_dataloader = _SimpleDataLoaderStub(self)
            self.train_dataloader_it = None

            logger.info(
                "[RStackSimpleSampler] Loaded %d tasks (%d rows): group_mode=%s, groups=%s, group_weights=%s",
                len(self.engine.tasks),
                self.train_dataset_size,
                self.engine.cfg.group_mode,
                self.engine.arm_counts,
                {k: round(v, 4) for k, v in self.engine.arm_weights.items()},
            )

        def _build_rlhf_sample(self, task_id: str, seed_cursor: int) -> dict[str, Any]:
            pool = self._task_row_index[task_id]
            src_idx, row_idx = pool[seed_cursor % len(pool)]
            row_dict = copy.deepcopy(self._source_rows[src_idx][row_idx])

            prompt_key = self.config.data.get("prompt_key", "prompt")
            raw_prompt = row_dict.get(prompt_key)
            if raw_prompt is None:
                raw_prompt = [{"role": "user", "content": task_id}]
            row_dict["raw_prompt"] = copy.deepcopy(raw_prompt)
            row_dict["dummy_tensor"] = torch.tensor([0], dtype=torch.uint8)

            extra = row_dict.get("extra_info")
            if not isinstance(extra, dict):
                extra = {}
                row_dict["extra_info"] = extra

            if self.engine.cfg.unwrap_seed_cursor:
                ep = extra.setdefault("episode", {})
                opts = ep.setdefault("options", {})
                opts["rgbd_realism_seed"] = int(seed_cursor)
                # Advance episode.seed monotonically for non-LIBERO (fresh obj_pose_rand),
                # while keeping LIBERO episode.seed strictly from the non-leaked train pool.
                if not task_id.startswith("libero_"):
                    ep["seed"] = int(seed_cursor)

            row_dict["index"] = extra.get("index", row_idx)
            row_dict["tools_kwargs"] = extra.get("tools_kwargs", {})
            row_dict["interaction_kwargs"] = extra.get("interaction_kwargs", {})
            return row_dict

        def _next_train_batch(self, num_prompts: int):
            if num_prompts <= 0 or num_prompts % self.gen_batch_size != 0:
                raise ValueError(
                    f"num_prompts ({num_prompts}) must be a positive multiple of gen_batch_size ({self.gen_batch_size})"
                )
            picks = self.engine.sample_tasks(num_prompts)
            samples: list[dict[str, Any]] = []
            uids: list[str] = []
            for task_id, seed_cursor in picks:
                samples.append(self._build_rlhf_sample(task_id, seed_cursor))
                uid = str(uuid.uuid4())
                uids.append(uid)
                self.engine.register_inflight(uid, task_id, dispatch_step=int(self.global_steps))

            all_keys = set().union(*(s.keys() for s in samples))
            for s in samples:
                for k in all_keys:
                    s.setdefault(k, None)

            batch_dict = collate_fn(samples)
            batch_dict["uid"] = np.array(uids, dtype=object)
            batch = tu.get_tensordict(batch_dict)
            tu.assign_non_tensor_data(batch, "global_steps", self.global_steps)
            return batch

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
            """Observe 100% unfiltered finished groups (including 0/8 & 8/8) BEFORE DAPO eviction."""
            if partition_id == "val":
                return set(), Counter()

            finished_uids = self.finished_keys[partition_id]
            cache = self._dapo_classification_cache[partition_id]
            for uid in cache.keys() - finished_uids:
                del cache[uid]

            dapo_enabled = self.filter_groups_metric is not None
            new_dapo_uids = (finished_uids - cache.keys()) if dapo_enabled else set()
            unobserved_uids = finished_uids - self.engine.observed_uids
            fetch_uids = new_dapo_uids | unobserved_uids

            traj_keys = [k for k in self.partitions[partition_id] if tq_schema.uid_of(k) in fetch_uids]
            use_reward = self.filter_groups_metric == FILTER_GROUPS_REWARD_METRIC
            dapo_metrics_by_uid: dict[str, list[float]] = defaultdict(list)
            raw_rewards_by_uid: dict[str, list[float]] = defaultdict(list)
            missing_uids = (new_dapo_uids - {tq_schema.uid_of(k) for k in traj_keys}) if dapo_enabled else set()

            if traj_keys:
                td = tq.kv_batch_get(
                    keys=traj_keys,
                    partition_id=partition_id,
                    select_fields=["rm_scores", "extra_fields"],
                )
                rm_list = list(td["rm_scores"]) if "rm_scores" in td else [None] * len(traj_keys)
                extra_list = list(td["extra_fields"]) if "extra_fields" in td else [{}] * len(traj_keys)
                for key, rm_val, extra_val in zip(traj_keys, rm_list, extra_list, strict=True):
                    uid = tq_schema.uid_of(key)
                    extra = self._unwrap_extra(extra_val)
                    reward_info = extra.get("reward_extra_info")
                    if not isinstance(reward_info, dict):
                        reward_info = {}
                    rm_scalar = self._unwrap_scalar(rm_val)

                    if dapo_enabled and uid in new_dapo_uids:
                        if use_reward:
                            if rm_scalar is None:
                                missing_uids.add(uid)
                            else:
                                dapo_metrics_by_uid[uid].append(rm_scalar)
                        elif self.filter_groups_metric not in reward_info:
                            missing_uids.add(uid)
                        else:
                            dapo_metrics_by_uid[uid].append(float(reward_info[self.filter_groups_metric]))

                    if uid in unobserved_uids:
                        if reward_info.get("raw_reward") is not None:
                            rr = float(reward_info["raw_reward"])
                        elif extra.get("raw_reward") is not None:
                            rr = float(extra["raw_reward"])
                        elif rm_scalar is not None:
                            rr = float(rm_scalar)
                        else:
                            rr = 0.0
                        raw_rewards_by_uid[uid].append(rr)

            for uid in sorted(unobserved_uids):
                task_id = self.engine.get_inflight_task_id(uid)
                if task_id is not None:
                    self.engine.observe_group(
                        uid=uid,
                        task_id=task_id,
                        raw_rewards=raw_rewards_by_uid.get(uid, ()),
                        global_step=int(self.global_steps),
                    )

            if not dapo_enabled:
                return set(), Counter()
            if missing_uids:
                raise RuntimeError(
                    f"Finished groups are missing DAPO metric {self.filter_groups_metric!r}: {sorted(missing_uids)[:5]}"
                )
            for uid in new_dapo_uids:
                vals = dapo_metrics_by_uid[uid]
                cache[uid] = float(vals[0]) if len(vals) > 1 and float(np.std(vals)) == 0.0 else None
            filtered = {uid: r for uid, r in cache.items() if r is not None}
            return set(filtered), Counter(filtered.values())

        def materialize_sampleable(
            self, global_steps: int, partition_id: str, sampleable_keys: set[str], batch_size: int
        ):
            batch = super().materialize_sampleable(global_steps, partition_id, sampleable_keys, batch_size)
            if partition_id == "train":
                self._pending_metrics.update(self.engine.get_metrics())
            return batch

        def _materialize_batch(
            self, partition_id: str, selected_prompt_uids: list[str], partition_snapshot: dict[str, dict]
        ):
            batch = super()._materialize_batch(partition_id, selected_prompt_uids, partition_snapshot)
            if partition_id == "train":
                self.engine.release_inflight(selected_prompt_uids)
            return batch

        def _clear_groups(self, partition_id: str, uids: set[str]) -> None:
            super()._clear_groups(partition_id, uids)
            if partition_id == "train" and uids:
                self.engine.release_inflight(uids)

        def save_checkpoint(self, local_global_step_folder: str, global_steps: int) -> None:
            super().save_checkpoint(local_global_step_folder, global_steps)
            state_path = os.path.join(os.path.abspath(local_global_step_folder), "simple_sampler_state.json")
            self.engine.save_atomic(state_path, global_steps=global_steps)

        def load_checkpoint(self, local_global_step_folder: str | None, global_steps: int) -> dict:
            if local_global_step_folder is not None:
                state_path = os.path.join(os.path.abspath(local_global_step_folder), "simple_sampler_state.json")
                if os.path.exists(state_path):
                    self.engine.load_state_dict(json.loads(Path(state_path).read_text(encoding="utf-8")))
            ret = super().load_checkpoint(local_global_step_folder, global_steps)
            self._reconcile_inflight_uid_meta()
            return ret

        def _reconcile_inflight_uid_meta(self) -> None:
            items = (tq.kv_list("train") or {}).get("train", {})
            live_uids = {k for k, tag in items.items() if tq_schema.is_prompt_tag(tag)}
            stale = set(self.engine.inflight_uid_meta.keys()) - live_uids
            if stale:
                self.engine.release_inflight(stale)
            missing = sorted(live_uids - set(self.engine.inflight_uid_meta.keys()))
            if not missing:
                return
            try:
                td = tq.kv_batch_get(keys=missing, partition_id="train", select_fields=["extra_info"])
                extras = list(td["extra_info"])
            except Exception as exc:
                logger.warning("Could not reconcile missing inflight UIDs from TQ: %s", exc)
                return
            for uid, extra_val in zip(missing, extras, strict=True):
                ep = self._unwrap_extra(extra_val).get("episode")
                tid = str(ep.get("task") or "") if isinstance(ep, dict) else ""
                if tid:
                    tag = items.get(uid) or {}
                    self.engine.register_inflight(uid, tid, dispatch_step=int(tag.get("global_steps", self.global_steps)))

        # Convenience forwarders
        def get_metrics(self) -> dict[str, float]:
            return self.engine.get_metrics()

        def state_dict(self) -> dict[str, Any]:
            return self.engine.state_dict(global_steps=int(self.global_steps))

        def load_state_dict(self, data: Mapping[str, Any]) -> None:
            self.engine.load_state_dict(data)

        def set_step(self, step: int) -> None:
            self.global_steps = int(step)
            self.engine.set_step(step)
