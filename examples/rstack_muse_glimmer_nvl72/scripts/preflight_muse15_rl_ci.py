#!/usr/bin/env python3
"""Permanent End-to-End Muse-Glimmer-1.5-30B RL Pre-Flight CI Suite.

Prevents regressions such as BUG-1 (double-wrapped ViT 2D positional embedding),
BUG-2 (ref model silently falling back to FP32 FSDP1 + torch.compile), and
BUG-3c (score_centering support-mass shift corrupting kl_penalty) from EVER
slipping into RL training again.

Covers ALL 6 Pre-Flight Gates on real `Muse-Glimmer-1.5-30B`:
  - Gate 1: BUG-1 Single-Wrap & Full-Stack Vision Parity (vLLM vs HF)
      * CPU forward/reverse import order + sitecustomize sync + exact `ij` layout
      * Live GPU parity on 512x512, 512x384, 1024x768, 640x480, 1280x720,
        and mixed 512x384+1024x768 under exact RL PYTHONPATH:
        assert wrapper depth == 1 on BOTH vLLM & HF, 2D pos_emb rel_L2 < 0.1%
        & cos > 0.9999, 50L-ViT cos > 0.98, 30B logits cos > 0.995 & KL < 0.05.
  - Gate 2: BUG-2 `ref` & `actor` FSDP2 + BF16 + `use_torch_compile=False` Config Gate
      * Parses exact Hydra overrides emitted by `run_nvl72_muse_glimmer_async_sc.sh`
        (`DRY_RUN_HYDRA=1`) for `USE_KL_LOSS=True` and `USE_KL_LOSS=False`
        (plus `FSDP_MODEL_DTYPE=fp32` and `FSDP_MODEL_DTYPE=bfloat16`),
        composes real Hydra `ppo_trainer` config, instantiates real `verl`
        `FSDPActorConfig` & `FSDPEngineConfig` via `omega_conf_to_dataclass`.
  - Gate 3: Live 2-GPU `FSDP2 (SP=2)` Actor vs `FSDP2 (SP=2)` Ref (`param_offload=True`)
      * Runs real `verl` `FSDPEngineWithLMHead` (SP=2, FA4, Liger RoPE `nvidia-triton`,
        Triton fused LM-head, `use_remove_padding=True`, `bfloat16 pixel_values`)
        on real multi-turn MuJoCo (512x384 + 1024x768, 6 images) and LIBERO
        (512x512, 6 images) trajectories rendered with `HFRenderer`.
      * Asserts `fsdp_version(ref) == 2`, `CPUOffloadPolicy`, `bfloat16` CPU params,
        `max |logp(actor) - logp(ref)| < 1e-5`, and `kl_loss == 0.0000` (`< 1e-6`).
  - Gate 4: Live `FSDP2 (SP=2)` vs `vLLM (TP=1, DFlash-2 k=8)` End-to-End Multi-Turn
      Logprob & KL Parity (MuJoCo 512x384+1024x768 vs LIBERO 512x512)
      * Uses exact `verl` `dedup_image_tokens`, `top_p=1.0`, `temperature=1.0`,
        `mm_device_do_normalize=False`, `DFlash-2 k=8`, and `compute_offpolicy_metrics`
        (`mean |Δlogp|`, `ppo_kl`, `k3_kl`, `chi2_token`, `ppl_ratio`).
      * Verifies MuJoCo parity is as tight as LIBERO parity on BOTH live decode
        tokens AND full multi-turn assistant spans.
  - Gate 5: Live Precision & Speculative Ablation Guards
      * 5a: `bfloat16 pixel_values` vs `fp32 pixel_values` inside real 2-GPU
        `FSDP2 (SP=2)` proving `VERL_TQ_PIXEL_VALUES_DTYPE=bfloat16` is lossless.
      * 5b: `vLLM DFlash-2 k=8` ON vs OFF exact logprob parity (`|Δlogp| < 1e-3`).
  - Gate 6: BUG-3c `score_centering` + `kl_penalty` (`top_p=0.95, top_k=64`)
      & `RStackSimpleSampler` (`load_extern_type` on `clean790` + `family5`) Guard.

Usage (via Ray Client pinned strictly to one clean 4xGB200 node, e.g. 10.244.11.64):
    /home/hal-shao/FastVideo-internal/.venv/bin/python -u preflight_muse15_rl_ci.py \\
        --node-ip 10.244.11.64 \\
        --json-out /home/hal-shared/yuxuan-afd/shared/runs/hal-shao/audits/muse15_preflight_ci_results.json

Usage (CPU-only fast check on login node):
    /home/hal-shared/yuxuan-afd/shared/code/hal-shao/envs/qwen4-rl/bin/python -u preflight_muse15_rl_ci.py --skip-gpu
"""

from __future__ import annotations

import argparse
import base64
import gc
import glob
import io
import json
import math
import os
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np

# ==============================================================================
# Canonical Paths & Constants
# ==============================================================================

BASE_DIR = Path("/home/hal-shared/yuxuan-afd/shared/code/hal-shao")
RUNS_DIR = Path("/home/hal-shared/yuxuan-afd/shared/runs/hal-shao")

QWEN4_RL_PY = str(BASE_DIR / "envs" / "qwen4-rl" / "bin" / "python")
MUSE_PATCH_DIR = BASE_DIR / "scripts" / "muse_glimmer_vllm_patch"
VERL_ROOT = BASE_DIR / "verl_v12_muse"
VERL_PATCH_FILE = (
    VERL_ROOT
    / "examples"
    / "rstack_muse_glimmer_nvl72"
    / "scripts"
    / "muse_glimmer_vllm_patch"
    / "sitecustomize.py"
)
RUN_SCRIPT = (
    VERL_ROOT
    / "examples"
    / "rstack_muse_glimmer_nvl72"
    / "run_nvl72_muse_glimmer_async_sc.sh"
)
RSTACK_ROOT = BASE_DIR / "rstack_v12_5_muse"
ROBOUNIVERSE_ROOT = BASE_DIR / "robouniverse-mujoco-v12_5_606"
SAMPLER_SCRIPT = BASE_DIR / "scripts" / "rstack_simple_sampler.py"
CLEAN790_DIR = RUNS_DIR / "datasets" / "v12_6_muse15_clean790"
FAMILY5_CFG = CLEAN790_DIR / "simple_sampler_config.v12_8_family5.json"

DEFAULT_MODEL_PATH = "/home/hal-shared/yuxuan-afd/shared/models/Muse-Glimmer-1.5-30B"
DEFAULT_DFLASH_PATH = "/home/hal-shared/yuxuan-afd/shared/models/Muse-Glimmer-1.5-30B-assistant"
DEFAULT_RAY_ADDR = "ray://10.244.22.157:10001"
DEFAULT_NODE_IP = "10.244.11.64"
DEFAULT_MUJOCO_RUN_DIR = (
    "/var/tmp/hal-shao-rstack-runs/"
    "async_sc_muse15_v12_7_790t_24g_8t16r_s0_tokm_opo_grp_tspike2k_cut0_robot3_lr1e6"
)
DEFAULT_JSON_OUT = str(RUNS_DIR / "audits" / "muse15_preflight_ci_results.json")

STOP_TOKEN_IDS = [200001, 200008]  # <|end_of_text|>, <|eot|>
CURRENT_DATE = "2026-12-20"
REASONING_EFFORT = "xhigh"

GATE1_GPU_CASES: list[dict[str, Any]] = [
    {
        "name": "LIBERO_512x512",
        "sizes": [(512, 512)],
        "prompt": "What color is the rectangular block in the top-left corner of the image? Answer concisely.",
        "assistant_prefix": " to=user<|message|>The rectangular block in the top-left corner is",
    },
    {
        "name": "MuJoCo_512x384",
        "sizes": [(512, 384)],
        "prompt": "What color is the rectangular block in the top-left corner of the image? Answer concisely.",
        "assistant_prefix": " to=user<|message|>The rectangular block in the top-left corner is",
    },
    {
        "name": "MuJoCo_HD_1024x768",
        "sizes": [(1024, 768)],
        "prompt": "What color is the rectangular block in the top-left corner of the image? Answer concisely.",
        "assistant_prefix": " to=user<|message|>The rectangular block in the top-left corner is",
    },
    {
        "name": "RealSense_640x480",
        "sizes": [(640, 480)],
        "prompt": "What color is the rectangular block in the top-left corner of the image? Answer concisely.",
        "assistant_prefix": " to=user<|message|>The rectangular block in the top-left corner is",
    },
    {
        "name": "RealSense_1280x720",
        "sizes": [(1280, 720)],
        "prompt": "What color is the rectangular block in the top-left corner of the image? Answer concisely.",
        "assistant_prefix": " to=user<|message|>The rectangular block in the top-left corner is",
    },
    {
        "name": "MultiImage_512x384+1024x768",
        "sizes": [(512, 384), (1024, 768)],
        "prompt": "Compare the two camera views. What color is the block in the top-left corner?",
        "assistant_prefix": " to=user<|message|>In both views, the block in the top-left corner is",
    },
]


# ==============================================================================
# Shared Helpers & Production RL Environment Builder
# ==============================================================================


def build_exact_rl_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Build the EXACT production RL environment variables used by run_nvl72_muse_glimmer_async_sc.sh."""
    hf_modules = "/var/tmp/hal-shao-hf-modules"
    triton_cache = "/var/tmp/hal-shao-triton"
    fi_ws = "/var/tmp/hal-shao-flashinfer"
    fi_autotune = str(BASE_DIR / "cache" / "vllm_fi_autotune")
    os.makedirs(hf_modules, exist_ok=True)
    os.makedirs(triton_cache, exist_ok=True)
    os.makedirs(fi_ws, exist_ok=True)
    os.makedirs(fi_autotune, exist_ok=True)

    rl_pythonpath = os.pathsep.join([
        str(MUSE_PATCH_DIR),
        str(VERL_ROOT),
        str(RSTACK_ROOT),
        str(ROBOUNIVERSE_ROOT),
        hf_modules,
    ])
    env = os.environ.copy()
    env.update({
        "CC": "/usr/bin/gcc",
        "CXX": "/usr/bin/g++",
        "CUDA_HOME": "/home/hal-shared/AFD/cuda-13.0",
        "CUDA_PATH": "/home/hal-shared/AFD/cuda-13.0",
        "CUDACXX": "/home/hal-shared/AFD/cuda-13.0/bin/nvcc",
        "PATH": f"{Path(QWEN4_RL_PY).parent}:/home/hal-shared/AFD/cuda-13.0/bin:/usr/bin:/bin",
        "LIBRARY_PATH": "/var/tmp/hal-shao-driver-lib:/home/hal-shared/AFD/cuda-13.0/lib64:/home/hal-shared/AFD/cuda-13.0/lib64/stubs",
        "TRITON_CACHE_DIR": triton_cache,
        "FLASHINFER_WORKSPACE_BASE": fi_ws,
        "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR": fi_autotune,
        "VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS": "flashinfer::trtllm_bf16_moe",
        "HF_HOME": "/home/hal-shared/yuxuan-afd/shared/models/hf",
        "HF_HUB_OFFLINE": "1",
        "USE_HUB_KERNELS": "0",
        "HF_MODULES_CACHE": hf_modules,
        "PYTHONPATH": rl_pythonpath,
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "LIGER_KERNEL_IMPL_ROPE": "nvidia-triton",
        "VERL_TQ_PIXEL_VALUES_DTYPE": "bfloat16",
        "TOKENIZERS_PARALLELISM": "false",
        "NCCL_MNNVL_ENABLE": "1",
        "NCCL_CUMEM_ENABLE": "1",
        "NCCL_LAUNCH_ORDER_IMPLICIT": "1",
        "VLLM_ALLREDUCE_USE_FLASHINFER": "0",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "RAY_AUTH_MODE": "disabled",
        "RAY_USE_UVLOOP": "0",
        "PYTHONUNBUFFERED": "1",
    })
    if extra:
        env.update(extra)
    return env


def _wrapper_depth(fn: Any) -> int:
    d = 0
    cur = fn
    while hasattr(cur, "__wrapped__"):
        d += 1
        cur = cur.__wrapped__
    return d


def _compute_tensor_metrics(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    a_f = a.astype(np.float64)
    b_f = b.astype(np.float64)
    diff = a_f - b_f
    max_abs = float(np.max(np.abs(diff)))
    rel_l2 = float(np.linalg.norm(diff) / (np.linalg.norm(b_f) + 1e-12))
    if a_f.ndim == 2:
        dot = np.sum(a_f * b_f, axis=-1)
        denom = (np.linalg.norm(a_f, axis=-1) * np.linalg.norm(b_f, axis=-1)) + 1e-12
        mean_cos = float(np.mean(dot / denom))
    else:
        dot = float(np.dot(a_f.reshape(-1), b_f.reshape(-1)))
        denom = float(np.linalg.norm(a_f) * np.linalg.norm(b_f) + 1e-12)
        mean_cos = dot / denom
    return {"rel_l2": rel_l2, "max_abs": max_abs, "mean_cos": mean_cos}


def make_synthetic_robot_image(width: int, height: int, seed: int = 0):
    """Deterministic, spatially asymmetric RGB image with strong H vs W structure."""
    from PIL import Image

    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    xn = xx / max(width - 1, 1)
    yn = yy / max(height - 1, 1)
    r = (180.0 * xn + 50.0 * np.sin(8.0 * np.pi * xn) + rng.normal(0, 4, (height, width))).clip(0, 255)
    g = (180.0 * yn + 50.0 * np.cos(6.0 * np.pi * yn) + rng.normal(0, 4, (height, width))).clip(0, 255)
    b = (220.0 * ((xn > 0.65) & (yn < 0.35)).astype(np.float32) + 40.0 * (1.0 - xn * yn)).clip(0, 255)
    r[int(0.1 * height) : int(0.3 * height), int(0.05 * width) : int(0.2 * width)] = 245
    g[int(0.1 * height) : int(0.3 * height), int(0.05 * width) : int(0.2 * width)] = 20
    b[int(0.1 * height) : int(0.3 * height), int(0.05 * width) : int(0.2 * width)] = 20
    r[int(0.65 * height) : int(0.9 * height), int(0.75 * width) : int(0.95 * width)] = 20
    g[int(0.65 * height) : int(0.9 * height), int(0.75 * width) : int(0.95 * width)] = 240
    b[int(0.65 * height) : int(0.9 * height), int(0.75 * width) : int(0.95 * width)] = 40
    img = np.stack([r, g, b], axis=-1).astype(np.uint8)
    return Image.fromarray(img, mode="RGB")


def _pil_to_data_url(img) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _parse_nvidia_smi_used_mib(smi_output: str) -> list[int]:
    used: list[int] = []
    for line in smi_output.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2:
            val_str = parts[1].replace("MiB", "").strip()
            used.append(int(float(val_str)))
    return used


# ==============================================================================
# GATE 1 (CPU): BUG-1 Single-Wrap & Import-Order Immunity
# ==============================================================================

_REF_IJ_SNIPPET = r"""
import numpy as np

def ref_pos_emb_layout(pos_h, pos_w, grid_h, grid_w, swap_hw=False):
    if swap_hw:
        grid_h, grid_w = grid_w, grid_h
    h_grid = (np.arange(grid_h, dtype=np.float32) + np.float32(0.5)) * np.float32(pos_h / grid_h) - np.float32(0.5)
    w_grid = (np.arange(grid_w, dtype=np.float32) + np.float32(0.5)) * np.float32(pos_w / grid_w) - np.float32(0.5)
    h_floor = np.floor(h_grid).astype(np.int64)
    w_floor = np.floor(w_grid).astype(np.int64)
    h_ceil = h_floor + 1
    w_ceil = w_floor + 1
    h_frac = h_grid - h_floor.astype(np.float32)
    w_frac = w_grid - w_floor.astype(np.float32)
    h_floor_valid = (h_floor >= 0) & (h_floor < pos_h)
    h_ceil_valid = (h_ceil >= 0) & (h_ceil < pos_h)
    w_floor_valid = (w_floor >= 0) & (w_floor < pos_w)
    w_ceil_valid = (w_ceil >= 0) & (w_ceil < pos_w)
    h_floor = h_floor.clip(0, pos_h - 1)
    h_ceil = h_ceil.clip(0, pos_h - 1)
    w_floor = w_floor.clip(0, pos_w - 1)
    w_ceil = w_ceil.clip(0, pos_w - 1)
    h_floor_offset = h_floor * pos_w
    h_ceil_offset = h_ceil * pos_w
    indices = np.stack([
        (h_floor_offset[:, None] + w_floor[None, :]).reshape(-1),
        (h_floor_offset[:, None] + w_ceil[None, :]).reshape(-1),
        (h_ceil_offset[:, None] + w_floor[None, :]).reshape(-1),
        (h_ceil_offset[:, None] + w_ceil[None, :]).reshape(-1),
    ])
    weights = np.stack([
        ((1 - h_frac)[:, None] * (1 - w_frac)[None, :] * (h_floor_valid[:, None] & w_floor_valid[None, :])).reshape(-1),
        ((1 - h_frac)[:, None] * w_frac[None, :] * (h_floor_valid[:, None] & w_ceil_valid[None, :])).reshape(-1),
        (h_frac[:, None] * (1 - w_frac)[None, :] * (h_ceil_valid[:, None] & w_floor_valid[None, :])).reshape(-1),
        (h_frac[:, None] * w_frac[None, :] * (h_ceil_valid[:, None] & w_ceil_valid[None, :])).reshape(-1),
    ])
    return indices, weights

def wrapper_depth(fn):
    d = 0
    cur = fn
    while hasattr(cur, "__wrapped__"):
        d += 1
        cur = cur.__wrapped__
    return d
"""


def run_gate1_cpu() -> dict[str, Any]:
    """Gate 1 (CPU): sitecustomize sync + exact RL PYTHONPATH double-wrap immunity."""
    t0 = time.time()
    src = (MUSE_PATCH_DIR / "sitecustomize.py").read_text(encoding="utf-8")
    dst = VERL_PATCH_FILE.read_text(encoding="utf-8")
    assert src == dst, f"sitecustomize.py mismatch between {MUSE_PATCH_DIR} and {VERL_PATCH_FILE}!"

    rl_env = build_exact_rl_env()

    def _run_py(code: str, pythonpath: str | None = None) -> str:
        env = dict(rl_env)
        if pythonpath is not None:
            env["PYTHONPATH"] = pythonpath
        proc = subprocess.run([QWEN4_RL_PY, "-c", code], env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            raise AssertionError(
                f"Gate 1 CPU subprocess failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        return proc.stdout

    # 1) Exact RL PYTHONPATH forward order: sitecustomize -> vLLM -> patch_vllm x2 + HF -> _patch x2
    fwd_code = _REF_IJ_SNIPPET + r"""
import sitecustomize  # noqa: F401
from types import SimpleNamespace
import torch
from vllm.model_executor.models.muse_glimmer import MuseGlimmerVisionEncoder
from verl.workers.rollout.vllm.patch.model_patch import patch_vllm_muse_glimmer_ij_pos_encoding
import transformers.models.muse_glimmer.modeling_muse_glimmer as hf_mod
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerVisionConfig
from verl.workers.engine.fsdp.models.vlm import _patch_muse_glimmer_ij_pos_encoding

assert patch_vllm_muse_glimmer_ij_pos_encoding() is True
assert patch_vllm_muse_glimmer_ij_pos_encoding() is True
_patch_muse_glimmer_ij_pos_encoding(hf_mod)
_patch_muse_glimmer_ij_pos_encoding(hf_mod)

vllm_fn = MuseGlimmerVisionEncoder._get_pos_emb_layout
hf_fn = hf_mod.MuseGlimmerVisionPatchEmbedder.forward
assert wrapper_depth(vllm_fn) == 1, f"vLLM wrapper depth={wrapper_depth(vllm_fn)} != 1"
assert wrapper_depth(hf_fn) == 1, f"HF wrapper depth={wrapper_depth(hf_fn)} != 1"
assert getattr(vllm_fn, "_muse15_ij_patched", False) and getattr(vllm_fn, "_verl_ij_pos_patched", False)
assert getattr(hf_fn, "_muse15_ij_patched", False) and getattr(hf_fn, "_verl_ij_pos_patched", False)

dummy = SimpleNamespace(pos_emb_height=16, pos_emb_width=16, use_ij_pos_encoding=True)
for gh, gw in [(38, 38), (28, 38), (54, 72), (34, 46), (52, 92)]:
    idx, w = vllm_fn(dummy, gh, gw)
    ref_idx, ref_w = ref_pos_emb_layout(16, 16, gh, gw, swap_hw=False)
    assert np.array_equal(idx, ref_idx) and np.allclose(w, ref_w, atol=1e-6), f"vLLM ij mismatch {(gh, gw)}"
    if gh != gw:
        xy_idx, _ = ref_pos_emb_layout(16, 16, gh, gw, swap_hw=True)
        assert not np.array_equal(idx, xy_idx), f"Non-square {(gh, gw)} fell back to xy!"

dummy_v10 = SimpleNamespace(pos_emb_height=16, pos_emb_width=16, use_ij_pos_encoding=False)
idx10, w10 = vllm_fn(dummy_v10, 28, 38)
xy_idx, xy_w = ref_pos_emb_layout(16, 16, 28, 38, swap_hw=True)
assert np.array_equal(idx10, xy_idx) and np.allclose(w10, xy_w, atol=1e-6)

cfg = MuseGlimmerVisionConfig(
    hidden_size=16, num_attention_heads=2, num_hidden_layers=1, intermediate_size=32,
    patch_size=2, patch_temporal=1, spatial_merge_size=2,
    pos_emb_height=16, pos_emb_width=16, use_ij_pos_encoding=True,
)
embedder = hf_mod.MuseGlimmerVisionPatchEmbedder(cfg)
torch.manual_seed(42)
with torch.no_grad():
    embedder.patch_embedding.weight.zero_()
    if embedder.patch_embedding.bias is not None:
        embedder.patch_embedding.bias.zero_()
    embedder.position_embedding_table.weight.normal_()
    table = embedder.position_embedding_table.weight.detach().float().numpy()
    for gh, gw in [(38, 38), (28, 38), (54, 72), (34, 46), (52, 92)]:
        px = torch.zeros((gh * gw, 3 * 2 * 2), dtype=torch.float32)
        grid = torch.tensor([[1, gh, gw]], dtype=torch.long)
        out = embedder(px, grid_thw=grid).detach().float().numpy()
        idx, w = ref_pos_emb_layout(16, 16, gh, gw, swap_hw=False)
        ref = (table[idx] * w[..., None]).sum(axis=0)
        rel_l2 = float(np.linalg.norm(out - ref) / (np.linalg.norm(ref) + 1e-12))
        assert rel_l2 < 1e-5, f"HF pos_emb mismatch on {(gh, gw)}: rel_l2={rel_l2}"
print("GATE1_CPU_FWD_OK")
"""
    assert "GATE1_CPU_FWD_OK" in _run_py(fwd_code)

    # 2) Reverse import order: verl patch BEFORE sitecustomize
    rev_code = _REF_IJ_SNIPPET + f"""
import sys
from vllm.model_executor.models.muse_glimmer import MuseGlimmerVisionEncoder
from verl.workers.rollout.vllm.patch.model_patch import patch_vllm_muse_glimmer_ij_pos_encoding
import transformers.models.muse_glimmer.modeling_muse_glimmer as hf_mod
from verl.workers.engine.fsdp.models.vlm import _patch_muse_glimmer_ij_pos_encoding

assert patch_vllm_muse_glimmer_ij_pos_encoding() is True
_patch_muse_glimmer_ij_pos_encoding(hf_mod)
sys.path.insert(0, {str(MUSE_PATCH_DIR)!r})
import sitecustomize  # noqa: F401
assert patch_vllm_muse_glimmer_ij_pos_encoding() is True
_patch_muse_glimmer_ij_pos_encoding(hf_mod)

assert wrapper_depth(MuseGlimmerVisionEncoder._get_pos_emb_layout) == 1
assert wrapper_depth(hf_mod.MuseGlimmerVisionPatchEmbedder.forward) == 1
print("GATE1_CPU_REV_OK")
"""
    assert "GATE1_CPU_REV_OK" in _run_py(rev_code, pythonpath=str(VERL_ROOT))

    return {
        "status": "PASS",
        "sitecustomize_in_sync": True,
        "vllm_wrapper_depth": 1,
        "hf_wrapper_depth": 1,
        "import_orders_verified": ["forward_exact_rl_pythonpath", "reverse_verl_before_sitecustomize"],
        "grids_verified": [[38, 38], [28, 38], [54, 72], [34, 46], [52, 92]],
        "wall_s": round(time.time() - t0, 2),
    }


# ==============================================================================
# GATE 2 (CPU): BUG-2 `ref` & `actor` FSDP2 + BF16 + use_torch_compile=False
# ==============================================================================


def run_gate2_config_gate() -> dict[str, Any]:
    """Parse exact Hydra overrides from run_nvl72_muse_glimmer_async_sc.sh under
    USE_KL_LOSS=True and USE_KL_LOSS=False (plus FSDP_MODEL_DTYPE=fp32/bfloat16),
    compose real Hydra config, and instantiate real verl FSDPActorConfig & FSDPEngineConfig.
    """
    t0 = time.time()
    code = f"""
import json, os, subprocess
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import open_dict
from verl.utils.misc.config import omega_conf_to_dataclass
from verl.workers.config import FSDPActorConfig, FSDPEngineConfig

run_script = {str(RUN_SCRIPT)!r}
cfg_dir = {str(VERL_ROOT / 'verl' / 'trainer' / 'config')!r}

def eval_case(use_kl_loss: str, fsdp_model_dtype: str):
    env = os.environ.copy()
    env["DRY_RUN_HYDRA"] = "1"
    env["USE_KL_LOSS"] = use_kl_loss
    env["FSDP_MODEL_DTYPE"] = fsdp_model_dtype
    env["SP"] = "2"
    env["TP"] = "1"
    env["RAY_ADDRESS"] = "127.0.0.1:6379"
    proc = subprocess.run(["bash", run_script], env=env, capture_output=True, text=True, check=True)
    overrides = [line for line in proc.stdout.splitlines() if line.strip()]

    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = compose(config_name="ppo_trainer", overrides=overrides)

    # Mirror engine_workers.py:640-648 & 692 exact dataclass instantiation!
    with open_dict(cfg.actor_rollout_ref.ref):
        cfg.actor_rollout_ref.ref.ppo_mini_batch_size = cfg.actor_rollout_ref.actor.ppo_mini_batch_size
        cfg.actor_rollout_ref.ref.ppo_micro_batch_size = cfg.actor_rollout_ref.ref.pop("log_prob_micro_batch_size", None)
        cfg.actor_rollout_ref.ref.ppo_micro_batch_size_per_gpu = cfg.actor_rollout_ref.ref.pop("log_prob_micro_batch_size_per_gpu", None)
        cfg.actor_rollout_ref.ref.use_dynamic_bsz = cfg.actor_rollout_ref.ref.pop("log_prob_use_dynamic_bsz", True)
        cfg.actor_rollout_ref.ref.ppo_max_token_len_per_gpu = cfg.actor_rollout_ref.ref.pop("log_prob_max_token_len_per_gpu", None)

    actor_dc = omega_conf_to_dataclass(cfg.actor_rollout_ref.actor)
    ref_dc = omega_conf_to_dataclass(cfg.actor_rollout_ref.ref)
    actor_fsdp = omega_conf_to_dataclass(cfg.actor_rollout_ref.actor.fsdp_config)
    ref_fsdp = omega_conf_to_dataclass(cfg.actor_rollout_ref.ref.fsdp_config)

    assert isinstance(actor_dc, FSDPActorConfig)
    assert isinstance(ref_dc, FSDPActorConfig)
    assert isinstance(actor_fsdp, FSDPEngineConfig)
    assert isinstance(ref_fsdp, FSDPEngineConfig)

    return {{
        "override_count": len(overrides),
        "use_kl_loss": bool(cfg.actor_rollout_ref.actor.use_kl_loss),
        "use_kl_in_reward": bool(cfg.algorithm.use_kl_in_reward),
        "actor": {{
            "strategy": actor_dc.strategy,
            "engine_strategy": actor_dc.engine.strategy,
            "fsdp_strategy": actor_fsdp.strategy,
            "model_dtype": actor_fsdp.model_dtype,
            "dtype": actor_fsdp.dtype,
            "use_torch_compile": bool(actor_fsdp.use_torch_compile),
            "sp": int(actor_fsdp.ulysses_sequence_parallel_size),
            "freeze_vision_encoder": bool(actor_fsdp.freeze_vision_encoder),
        }},
        "ref": {{
            "strategy": ref_dc.strategy,
            "engine_strategy": ref_dc.engine.strategy,
            "fsdp_strategy": ref_fsdp.strategy,
            "model_dtype": ref_fsdp.model_dtype,
            "dtype": ref_fsdp.dtype,
            "use_torch_compile": bool(ref_fsdp.use_torch_compile),
            "param_offload": bool(ref_fsdp.param_offload),
            "forward_only": bool(ref_fsdp.forward_only),
            "sp": int(ref_fsdp.ulysses_sequence_parallel_size),
        }},
    }}

out = {{
    "kl_true_default_fp32_master": eval_case("True", "fp32"),
    "kl_true_bf16_actor": eval_case("True", "bfloat16"),
    "kl_false_default_fp32_master": eval_case("False", "fp32"),
    "kl_false_bf16_actor": eval_case("False", "bfloat16"),
}}
print("GATE2_JSON:" + json.dumps(out))
"""
    proc = subprocess.run([QWEN4_RL_PY, "-c", code], env=build_exact_rl_env(), capture_output=True, text=True)
    if proc.returncode != 0:
        raise AssertionError(
            f"Gate 2 config gate failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    marker = [l for l in proc.stdout.splitlines() if l.startswith("GATE2_JSON:")]
    assert marker, f"Missing GATE2_JSON marker in output:\n{proc.stdout}"
    data = json.loads(marker[-1][len("GATE2_JSON:") :])

    # Strict BUG-2 assertions for USE_KL_LOSS=True (both actor master weight modes)
    for k, expected_actor_mdtype in [
        ("kl_true_default_fp32_master", "fp32"),
        ("kl_true_bf16_actor", "bfloat16"),
    ]:
        c = data[k]
        assert c["use_kl_loss"] is True
        r = c["ref"]
        assert r["strategy"] == "fsdp2", f"{k}: ref.strategy={r['strategy']}"
        assert r["engine_strategy"] == "fsdp2", f"{k}: ref.engine.strategy={r['engine_strategy']}"
        assert r["fsdp_strategy"] == "fsdp2", f"{k}: ref.fsdp_config.strategy={r['fsdp_strategy']}"
        assert r["model_dtype"] == "bfloat16", f"{k}: ref.fsdp_config.model_dtype={r['model_dtype']}"
        assert r["dtype"] == "bfloat16", f"{k}: ref.fsdp_config.dtype={r['dtype']}"
        assert r["use_torch_compile"] is False, f"{k}: ref.fsdp_config.use_torch_compile={r['use_torch_compile']}"
        assert r["param_offload"] is True, f"{k}: ref.fsdp_config.param_offload={r['param_offload']}"
        assert r["forward_only"] is True, f"{k}: ref.fsdp_config.forward_only={r['forward_only']}"
        assert r["sp"] == 2, f"{k}: ref.fsdp_config.sp={r['sp']}"

        a = c["actor"]
        assert a["strategy"] == "fsdp2", f"{k}: actor.strategy={a['strategy']}"
        assert a["engine_strategy"] == "fsdp2", f"{k}: actor.engine.strategy={a['engine_strategy']}"
        assert a["fsdp_strategy"] == "fsdp2", f"{k}: actor.fsdp_config.strategy={a['fsdp_strategy']}"
        assert a["model_dtype"] == expected_actor_mdtype, f"{k}: actor.fsdp_config.model_dtype={a['model_dtype']}"
        assert a["dtype"] == "bfloat16", f"{k}: actor.fsdp_config.dtype={a['dtype']}"
        assert a["use_torch_compile"] is False, f"{k}: actor.fsdp_config.use_torch_compile={a['use_torch_compile']}"

    # Strict assertions for USE_KL_LOSS=False (ref disabled, actor cleanly configured)
    for k, expected_actor_mdtype in [
        ("kl_false_default_fp32_master", "fp32"),
        ("kl_false_bf16_actor", "bfloat16"),
    ]:
        c = data[k]
        assert c["use_kl_loss"] is False, f"{k}: expected use_kl_loss=False"
        assert c["use_kl_in_reward"] is False, f"{k}: expected use_kl_in_reward=False so ref is never instantiated"
        a = c["actor"]
        assert a["strategy"] == "fsdp2"
        assert a["fsdp_strategy"] == "fsdp2"
        assert a["model_dtype"] == expected_actor_mdtype
        assert a["dtype"] == "bfloat16"
        assert a["use_torch_compile"] is False

    return {
        "status": "PASS",
        "cases": data,
        "wall_s": round(time.time() - t0, 2),
    }


# ==============================================================================
# GATE 6 (CPU): BUG-3c score_centering + kl_penalty & RStackSimpleSampler Guard
# ==============================================================================


def run_gate6_score_centering_and_sampler_guard() -> dict[str, Any]:
    """Gate 6:
    1) Verify BUG-3c: score_centering preserves raw_log_probs for kl_penalty even at
       top_p=0.95, top_k=64 (both policy == ref -> kl_loss == 0.0 AND policy != ref ->
       kl_loss matches exact unshifted kl_penalty).
    2) Verify RStackSimpleSampler & HeterogeneousParquetRLHFDataset load cleanly via
       verl's `load_extern_type` and instantiate cleanly on `clean790` + `family5`.
    """
    t0 = time.time()
    code = f"""
import json
from collections import Counter
from pathlib import Path
import torch
from tensordict import TensorDict

from verl.trainer.config.algorithm import RolloutCorrectionConfig
from verl.trainer.ppo.core_algos import kl_penalty
from verl.trainer.ppo.score_centering import score_centering_ppo_loss
from verl.utils.misc.import_utils import load_extern_type
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.padding import left_right_2_no_padding, no_padding_2_padding
from verl.workers.config import ActorConfig, PolicyLossConfig

def make_truncated_head(log_p, top_p, k):
    # Apply top_k then top_p nucleus truncation to log_p (nnz, vocab)
    vals, idx = torch.topk(log_p, k=min(k, log_p.shape[-1]), dim=-1)
    probs = vals.exp()
    cum = probs.cumsum(dim=-1)
    keep = (cum - probs) < top_p
    keep[:, 0] = True
    masked_vals = vals.masked_fill(~keep, float("-inf"))
    renorm = masked_vals - masked_vals.logsumexp(dim=-1, keepdim=True)
    # Pad truncated entries with -inf / id 0 (masked out in support)
    out_ids = idx.clone()
    out_lp = renorm.clone()
    return out_ids, out_lp, keep

def test_bug3c_case(vocab, top_p, top_k, seed):
    torch.manual_seed(seed)
    prompts = torch.tensor([[0, 5, 6], [7, 8, 1]])
    responses = torch.tensor([[1, 2, 0], [3, 4, 5]])
    attention_mask = torch.tensor([[0, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]])
    response_mask = attention_mask[:, 3:]
    advantages = torch.randn(2, 3)
    data = TensorDict(
        {{
            "prompts": prompts,
            "responses": responses,
            "input_ids": torch.cat([prompts, responses], dim=1),
            "attention_mask": attention_mask,
            "response_mask": response_mask,
            "position_ids": (attention_mask.cumsum(-1) - 1).clamp_min(0),
            "advantages": advantages,
        }},
        batch_size=[2],
    )
    tu.assign_non_tensor(data, dp_size=1, batch_num_tokens=int(response_mask.sum()), global_batch_size=2)
    data = left_right_2_no_padding(data)
    cu_seqlens = data["input_ids"].offsets()
    nnz = int(cu_seqlens[-1])

    # Craft logits with rich tail mass outside top_p=0.95 / top_k=64 so log_support_mass < -0.05!
    logits = torch.randn(nnz, vocab) * 0.6
    next_ids = torch.roll(data["input_ids"].values(), shifts=-1)
    logits[torch.arange(nnz), next_ids] = logits.max(-1).values + 0.5
    log_p = torch.log_softmax(logits, dim=-1)

    topk_ids, topk_lp, keep = make_truncated_head(log_p, top_p=top_p, k=top_k)
    in_support = torch.zeros((nnz, vocab), dtype=torch.bool)
    for r in range(nnz):
        in_support[r, topk_ids[r][keep[r]]] = True
    log_support_mass = log_p.masked_fill(~in_support, float("-inf")).logsumexp(-1)
    min_lsm = float(log_support_mass.min().item())
    assert min_lsm < -0.02, f"Expected nontrivial support truncation at top_p={{top_p}}, top_k={{top_k}}, got {{min_lsm}}"

    data["rollout_topk_ids"] = torch.nested.nested_tensor_from_jagged(topk_ids, cu_seqlens)
    data["rollout_topk_log_probs"] = torch.nested.nested_tensor_from_jagged(topk_lp, cu_seqlens)
    data["rollout_support_complete"] = torch.nested.nested_tensor_from_jagged(
        torch.ones(nnz, dtype=torch.bool), cu_seqlens
    )

    full_vocab = log_p.gather(-1, next_ids.unsqueeze(-1)).squeeze(-1)
    old_lp = torch.nested.nested_tensor_from_jagged(full_vocab - log_support_mass, cu_seqlens)
    data["old_log_probs"] = no_padding_2_padding(old_lp, data)

    rc_cfg = RolloutCorrectionConfig(
        bypass_mode=True,
        loss_type="reinforce",
        rollout_is="token",
        rollout_is_threshold=2.0,
        score_centering=True,
    )
    actor_cfg = ActorConfig(
        strategy="fsdp2",
        rollout_n=1,
        ppo_micro_batch_size_per_gpu=1,
        loss_agg_mode="token-mean",
        use_kl_loss=True,
        kl_loss_coef=0.1,
        kl_loss_type="low_var_kl",
        policy_loss=PolicyLossConfig(
            loss_mode="bypass_mode",
            rollout_correction=rc_cfg,
        ),
    )
    actor_cfg.global_batch_info.update(dp_size=1, batch_num_tokens=None, global_batch_size=None, loss_scale_factor=None)

    # Case A: policy == ref -> KL must be ~0.0 (NOT shifted by log_support_mass!)
    data["ref_log_prob"] = no_padding_2_padding(torch.nested.nested_tensor_from_jagged(full_vocab.detach(), cu_seqlens), data)
    logits_a = logits.clone().requires_grad_(True)
    fv_a = torch.log_softmax(logits_a, dim=-1).gather(-1, next_ids.unsqueeze(-1)).squeeze(-1)
    orig_nested = torch.nested.nested_tensor_from_jagged(fv_a, cu_seqlens)
    model_out_a = {{"log_probs": orig_nested}}
    hook_a = score_centering_ppo_loss(actor_cfg, student_logits=logits_a.unsqueeze(0), data=data)
    model_out_a.update({{k_: torch.nested.nested_tensor_from_jagged(v_.squeeze(0), cu_seqlens) for k_, v_ in hook_a.items()}})
    _, metrics_a = score_centering_ppo_loss(actor_cfg, model_output=model_out_a, data=data)
    kl_same = float(metrics_a["kl_loss"].aggregate())
    assert model_out_a["log_probs"] is orig_nested, "model_output['log_probs'] was mutated!"
    assert "sc_log_support_mass" in model_out_a
    assert abs(kl_same) < 1e-6, f"BUG-3c regression: policy==ref KL={{kl_same}} != 0!"

    # Case B: policy != ref -> kl_loss must match EXACT unshifted kl_penalty(full_vocab, ref)
    ref_fv = full_vocab.detach() - 0.15
    data["ref_log_prob"] = no_padding_2_padding(torch.nested.nested_tensor_from_jagged(ref_fv, cu_seqlens), data)
    logits_b = logits.clone().requires_grad_(True)
    fv_b = torch.log_softmax(logits_b, dim=-1).gather(-1, next_ids.unsqueeze(-1)).squeeze(-1)
    model_out_b = {{"log_probs": torch.nested.nested_tensor_from_jagged(fv_b, cu_seqlens)}}
    hook_b = score_centering_ppo_loss(actor_cfg, student_logits=logits_b.unsqueeze(0), data=data)
    model_out_b.update({{k_: torch.nested.nested_tensor_from_jagged(v_.squeeze(0), cu_seqlens) for k_, v_ in hook_b.items()}})
    _, metrics_b = score_centering_ppo_loss(actor_cfg, model_output=model_out_b, data=data)
    kl_shifted_actual = float(metrics_b["kl_loss"].aggregate())

    fv_pad = no_padding_2_padding(torch.nested.nested_tensor_from_jagged(full_vocab.detach(), cu_seqlens), data)
    ref_pad = no_padding_2_padding(torch.nested.nested_tensor_from_jagged(ref_fv, cu_seqlens), data)
    expected_kl_mat = kl_penalty(fv_pad, ref_pad, "low_var_kl")
    expected_kl = float(expected_kl_mat[response_mask.bool()].mean().item())
    assert abs(kl_shifted_actual - expected_kl) < 1e-5, (
        f"BUG-3c mismatch on policy!=ref: got {{kl_shifted_actual}} vs expected {{expected_kl}}"
    )
    return {{
        "vocab": vocab,
        "top_p": top_p,
        "top_k": top_k,
        "min_log_support_mass": round(min_lsm, 6),
        "kl_when_policy_eq_ref": kl_same,
        "kl_when_policy_ne_ref": round(kl_shifted_actual, 6),
        "expected_unshifted_kl": round(expected_kl, 6),
    }}

bug3c_topp95_topk64 = test_bug3c_case(vocab=256, top_p=0.95, top_k=64, seed=42)
bug3c_topp70_topk4 = test_bug3c_case(vocab=16, top_p=0.70, top_k=4, seed=7)

# 2) RStackSimpleSampler via verl load_extern_type on clean790 + family5
import sys
sampler_path = {str(SAMPLER_SCRIPT)!r}
sampler_cls = load_extern_type(sampler_path, "RStackSimpleSampler")
dataset_cls = load_extern_type(sampler_path, "HeterogeneousParquetRLHFDataset")
assert sampler_cls.__name__ == "RStackSimpleSampler"
assert dataset_cls.__name__ == "HeterogeneousParquetRLHFDataset"
sys.path.insert(0, str(Path(sampler_path).parent))
import rstack_simple_sampler as rss
engine_cls = rss.SimpleSamplerEngine
cfg_cls = rss.SimpleSamplerConfig
load_parquets_fn = rss.load_heterogeneous_parquets

rows, _, catalog = load_parquets_fn([Path({str(CLEAN790_DIR / 'train.parquet')!r})])
assert len(catalog) == 790, f"Expected 790 unique tasks in clean790, got {{len(catalog)}}"
for crasher in (
    "agx8000__ep_2c66b75895bf97752f8b",
    "agx8000__ep_61a7ba9673adef9ac26b",
    "agx8000__ep_4a6e34990619eca57102",
):
    assert crasher not in catalog, f"Quarantined crasher {{crasher}} found in clean790!"

fam5_raw = json.loads(Path({str(FAMILY5_CFG)!r}).read_text(encoding="utf-8"))
fam5_cfg = cfg_cls.from_dict(fam5_raw)
assert fam5_cfg.group_mode == "family5"
eng = engine_cls(catalog, config=fam5_cfg)
expected_counts = {{
    "libero_franka": 75,
    "robolab_franka": 73,
    "robouniverse_franka": 189,
    "robouniverse_agilex": 410,
    "robotwin_arx5": 43,
}}
assert eng.arm_counts == expected_counts, f"Unexpected family5 counts: {{eng.arm_counts}}"
for g, w in eng.arm_weights.items():
    assert 0.0 < w <= 2.0, f"Weight out of cap for {{g}}: {{w}}"
batch = eng.sample_tasks(32)
assert len(batch) == 32

out = {{
    "bug3c_topp95_topk64": bug3c_topp95_topk64,
    "bug3c_topp70_topk4": bug3c_topp70_topk4,
    "load_extern_type": {{
        "RStackSimpleSampler": sampler_cls.__name__,
        "HeterogeneousParquetRLHFDataset": dataset_cls.__name__,
    }},
    "clean790_family5": {{
        "n_tasks": len(catalog),
        "group_mode": fam5_cfg.group_mode,
        "arm_counts": eng.arm_counts,
        "arm_weights": {{k: round(float(v), 6) for k, v in eng.arm_weights.items()}},
        "sample_batch_len": len(batch),
    }},
}}
print("GATE6_JSON:" + json.dumps(out))
"""
    proc = subprocess.run([QWEN4_RL_PY, "-c", code], env=build_exact_rl_env(), capture_output=True, text=True)
    if proc.returncode != 0:
        raise AssertionError(
            f"Gate 6 failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    marker = [l for l in proc.stdout.splitlines() if l.startswith("GATE6_JSON:")]
    assert marker, f"Missing GATE6_JSON marker in output:\n{proc.stdout}"
    data = json.loads(marker[-1][len("GATE6_JSON:") :])
    return {
        "status": "PASS",
        **data,
        "wall_s": round(time.time() - t0, 2),
    }


# ==============================================================================
# GATE 1 (GPU WORKERS): HF Reference & vLLM Full-Stack Vision Parity
# ==============================================================================


def _worker_gate1_hf(model_path: str, out_pt: str) -> None:
    import sitecustomize  # noqa: F401
    import torch
    import transformers.models.muse_glimmer.modeling_muse_glimmer as hf_mod
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from verl.workers.engine.fsdp.models.vlm import _patch_muse_glimmer_ij_pos_encoding

    torch.backends.cuda.enable_cudnn_sdp(False)
    _patch_muse_glimmer_ij_pos_encoding(hf_mod)
    _patch_muse_glimmer_ij_pos_encoding(hf_mod)
    fwd = hf_mod.MuseGlimmerVisionPatchEmbedder.forward
    hf_depth = _wrapper_depth(fwd)
    assert hf_depth == 1, f"Expected HF wrapper depth 1, got {hf_depth}"
    assert getattr(fwd, "_muse15_ij_patched", False) and getattr(fwd, "_verl_ij_pos_patched", False)

    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
    )
    model.eval()
    assert bool(getattr(model.config.vision_config, "use_ij_pos_encoding", False)) is True

    results: dict[str, Any] = {"_meta": {"hf_wrapper_depth": hf_depth}}
    with torch.no_grad():
        for case_idx, case in enumerate(GATE1_GPU_CASES):
            imgs = [make_synthetic_robot_image(w, h, seed=100 * case_idx + i) for i, (w, h) in enumerate(case["sizes"])]
            content = [{"type": "image", "image": img} for img in imgs] + [{"type": "text", "text": case["prompt"]}]
            text = (
                processor.apply_chat_template(
                    [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
                )
                + case["assistant_prefix"]
            )
            inputs = processor(text=[text], images=imgs, add_special_tokens=False, return_tensors="pt")
            input_ids = inputs["input_ids"].to("cuda:0")
            attention_mask = inputs["attention_mask"].to("cuda:0")
            pixel_values = inputs["pixel_values"].to("cuda:0", dtype=torch.bfloat16)
            image_grid_thw = inputs["image_grid_thw"].to("cuda:0")

            zero_px = torch.zeros_like(pixel_values)
            hf_pos_emb = model.model.vision_tower.patch_embedder(zero_px, image_grid_thw).float().cpu().numpy()
            hf_patch_emb = model.model.vision_tower.patch_embedder(pixel_values, image_grid_thw).float().cpu().numpy()
            vis_out = model.model.get_image_features(pixel_values, image_grid_thw, return_dict=True)
            vis_emb = torch.cat(vis_out.pooler_output, dim=0).float().cpu().numpy()

            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                use_cache=False,
            )
            logits = out.logits[0, -1, :].float()
            logprobs = torch.log_softmax(logits, dim=-1)
            top_vals, top_ids = torch.topk(logprobs, k=20)
            results[case["name"]] = {
                "text": text,
                "input_ids": inputs["input_ids"][0].tolist(),
                "image_grid_thw": inputs["image_grid_thw"].tolist(),
                "pixel_values_bf16": pixel_values.cpu(),
                "pos_emb": hf_pos_emb,
                "patch_emb": hf_patch_emb,
                "vis_emb": vis_emb,
                "next_logits": logits.cpu().numpy(),
                "next_logprobs": logprobs.cpu().numpy(),
                "top20_ids": top_ids.cpu().tolist(),
                "top20_logprobs": top_vals.cpu().tolist(),
            }

    torch.save(results, out_pt)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def _worker_gate1_vllm(model_path: str, hf_pt: str, out_json: str) -> None:
    import sitecustomize  # noqa: F401
    import torch
    from vllm import LLM, SamplingParams
    from vllm.model_executor.models.muse_glimmer import MuseGlimmerVisionEncoder
    from verl.workers.rollout.vllm.patch.model_patch import patch_vllm_muse_glimmer_ij_pos_encoding

    assert patch_vllm_muse_glimmer_ij_pos_encoding() is True
    assert patch_vllm_muse_glimmer_ij_pos_encoding() is True
    fn = MuseGlimmerVisionEncoder._get_pos_emb_layout
    vllm_depth = _wrapper_depth(fn)
    assert vllm_depth == 1, f"Expected vLLM wrapper depth 1, got {vllm_depth}"
    assert getattr(fn, "_muse15_ij_patched", False) and getattr(fn, "_verl_ij_pos_patched", False)

    hf_results = torch.load(hf_pt, weights_only=False)
    hf_depth = int(hf_results["_meta"]["hf_wrapper_depth"])

    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        tensor_parallel_size=1,
        enforce_eager=True,
        enable_prefix_caching=False,
        mm_processor_cache_gb=0,
        max_model_len=4096,
        gpu_memory_utilization=0.78,
        limit_mm_per_prompt={"image": 4},
        mm_device_do_normalize=False,
        disable_custom_all_reduce=True,
        trust_remote_code=True,
    )
    worker = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker
    vllm_model = worker.model_runner.model
    assert bool(getattr(vllm_model.vision_encoder, "use_ij_pos_encoding", False)) is True

    captured_logits: list[np.ndarray] = []
    orig_compute_logits = vllm_model.compute_logits

    def _capturing_compute_logits(hidden_states):
        logits = orig_compute_logits(hidden_states)
        if logits is not None and logits.shape[0] == 1:
            captured_logits.append(logits[0].detach().float().cpu().numpy())
        return logits

    vllm_model.compute_logits = _capturing_compute_logits

    metrics: dict[str, Any] = {}
    sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20)
    for case_idx, case in enumerate(GATE1_GPU_CASES):
        name = case["name"]
        ref = hf_results[name]
        imgs = [make_synthetic_robot_image(w, h, seed=100 * case_idx + i) for i, (w, h) in enumerate(case["sizes"])]
        grid_thw = torch.tensor(ref["image_grid_thw"], dtype=torch.long)
        pv_gpu = ref["pixel_values_bf16"].to("cuda:0", dtype=torch.bfloat16)

        with torch.no_grad():
            vllm_pos_parts = [
                vllm_model.vision_encoder._get_pos_emb(int(gh), int(gw), pv_gpu.device).to(torch.bfloat16)
                for gt, gh, gw in ref["image_grid_thw"]
                for _ in range(int(gt))
            ]
            vllm_pos = torch.cat(vllm_pos_parts, dim=0)
            vllm_patch = vllm_model.vision_encoder.conv1_linear(pv_gpu) + vllm_pos
            pos_m = _compute_tensor_metrics(vllm_pos.float().cpu().numpy(), ref["pos_emb"])
            patch_m = _compute_tensor_metrics(vllm_patch.float().cpu().numpy(), ref["patch_emb"])
            vllm_vis_list = vllm_model.embed_multimodal(pixel_values=pv_gpu, image_grid_thw=grid_thw)
            vllm_vis = torch.cat(list(vllm_vis_list), dim=0).float().cpu().numpy()
            vis_m = _compute_tensor_metrics(vllm_vis, ref["vis_emb"])

        captured_logits.clear()
        mm_data = {"image": imgs[0] if len(imgs) == 1 else imgs}
        outs = llm.generate([{"prompt": ref["text"], "multi_modal_data": mm_data}], sampling_params=sp, use_tqdm=False)
        out0 = outs[0]
        prompt_ids_match = list(out0.prompt_token_ids) == list(ref["input_ids"])
        assert prompt_ids_match, f"[{name}] Prompt token IDs mismatch!"
        assert len(captured_logits) >= 1, f"[{name}] Failed to capture vLLM logits!"

        vllm_logits = captured_logits[-1]
        hf_logits = ref["next_logits"]
        logits_m = _compute_tensor_metrics(vllm_logits, hf_logits)
        vllm_lp = torch.log_softmax(torch.from_numpy(vllm_logits), dim=-1).numpy()
        hf_lp = ref["next_logprobs"]
        p_vllm = np.exp(vllm_lp.astype(np.float64))
        kl_vllm_hf = float(np.sum(p_vllm * (vllm_lp.astype(np.float64) - hf_lp.astype(np.float64))))
        vllm_top1 = int(out0.outputs[0].token_ids[0])
        hf_top1 = int(ref["top20_ids"][0])

        # Strict Gate 1 assertions
        assert pos_m["rel_l2"] < 0.001, f"[{name}] pos_emb rel_L2={pos_m['rel_l2']:.6f} >= 0.1%!"
        assert pos_m["mean_cos"] > 0.9999, f"[{name}] pos_emb cos={pos_m['mean_cos']:.6f} <= 0.9999!"
        assert patch_m["rel_l2"] < 0.005, f"[{name}] patch_emb rel_L2={patch_m['rel_l2']:.6f} >= 0.5%!"
        assert patch_m["mean_cos"] > 0.9999, f"[{name}] patch_emb cos={patch_m['mean_cos']:.6f} <= 0.9999!"
        assert vis_m["rel_l2"] < 0.20, f"[{name}] 50L-ViT rel_L2={vis_m['rel_l2']:.6f} >= 20%!"
        assert vis_m["mean_cos"] > 0.98, f"[{name}] 50L-ViT cos={vis_m['mean_cos']:.6f} <= 0.98!"
        assert logits_m["mean_cos"] > 0.995, f"[{name}] logits cos={logits_m['mean_cos']:.6f} <= 0.995!"
        assert kl_vllm_hf < 0.05, f"[{name}] KL(vLLM||HF)={kl_vllm_hf:.6f} >= 0.05!"
        assert vllm_top1 == hf_top1, f"[{name}] top1 mismatch: vLLM={vllm_top1} vs HF={hf_top1}"

        metrics[name] = {
            "grid_thw": ref["image_grid_thw"],
            "prompt_ids_match": prompt_ids_match,
            "pos_rel_l2": pos_m["rel_l2"],
            "pos_mean_cos": pos_m["mean_cos"],
            "patch_rel_l2": patch_m["rel_l2"],
            "patch_mean_cos": patch_m["mean_cos"],
            "vis_rel_l2": vis_m["rel_l2"],
            "vis_mean_cos": vis_m["mean_cos"],
            "logits_mean_cos": logits_m["mean_cos"],
            "kl_vllm_hf": kl_vllm_hf,
            "top1_match": vllm_top1 == hf_top1,
        }

    Path(out_json).write_text(
        json.dumps(
            {
                "status": "PASS",
                "vllm_wrapper_depth": vllm_depth,
                "hf_wrapper_depth": hf_depth,
                "cases": metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    del llm
    gc.collect()
    torch.cuda.empty_cache()


# ==============================================================================
# MULTI-TURN TRAJECTORY BUILDER (Real MuJoCo 512x384+1024x768 & LIBERO 512x512)
# ==============================================================================


def _load_real_episode_turns(run_dir: str, domain: str) -> tuple[list[dict], list[dict], str]:
    """Load real multi-turn messages + tools from v12.7 episodes on 10.244.11.64,
    ensuring MuJoCo has 6 images (5x 512x384 + 1x 1024x768) and LIBERO has 6x 512x512.
    Falls back cleanly to synthetic multi-turn HFRenderer conversations if run_dir is absent.
    """
    from PIL import Image

    eps = sorted(glob.glob(os.path.join(run_dir, "*", "episode.json"))) if os.path.isdir(run_dir) else []
    if domain == "mujoco" and eps:
        for ep_path in eps[:400]:
            ep_dir = os.path.dirname(ep_path)
            m_jsonl = os.path.join(ep_dir, "streams", "model.jsonl")
            m_bin = os.path.join(ep_dir, "streams", "model.bin")
            if not (os.path.isfile(m_jsonl) and os.path.isfile(m_bin)):
                continue
            hd_candidates = [
                p
                for p in sorted(glob.glob(os.path.join(ep_dir, "work", "*.png")))
                if Image.open(p).size == (1024, 768)
            ]
            if not hd_candidates:
                continue
            recs = [json.loads(l) for l in open(m_jsonl)]
            if len(recs) < 4:
                continue
            with open(m_bin, "rb") as f:
                # Pick a call with 3-5 images and ~6k-10k tokens so multi-turn prompt + HD frame fits cleanly
                chosen = None
                for idx in range(min(len(recs), 8)):
                    r = recs[idx]
                    f.seek(r["offset"])
                    d = json.loads(zlib.decompress(f.read(r["size"])).decode("utf-8"))
                    msgs = d["request"]["messages"]
                    n_imgs = sum(
                        1
                        for m in msgs
                        if isinstance(m.get("content"), list)
                        for c in m["content"]
                        if c.get("type") == "image_url"
                    )
                    resp = json.loads(d["response"])
                    ptoks = int(resp.get("usage", {}).get("prompt_tokens", 0))
                    if n_imgs >= 3 and ptoks <= 10000:
                        chosen = (d["request"]["messages"], d["request"].get("tools") or [], resp)
                if chosen is not None:
                    msgs, tools, resp = chosen
                    # Append the model's real assistant turn + a user turn with 2x 512x384 + 1x 1024x768 HD real frames
                    # so total images == 6 (5x 512x384 + 1x 1024x768) across multiple turns!
                    choice_msg = resp["choices"][0]["message"]
                    asst_msg: dict[str, Any] = {"role": "assistant", "content": choice_msg.get("content") or ""}
                    if choice_msg.get("reasoning_content"):
                        asst_msg["reasoning_content"] = choice_msg["reasoning_content"]
                    if choice_msg.get("tool_calls"):
                        asst_msg["tool_calls"] = choice_msg["tool_calls"]
                    msgs = list(msgs) + [asst_msg]
                    # Gather extra real 512x384 frames from the same episode
                    sd_candidates = [
                        p
                        for p in sorted(glob.glob(os.path.join(ep_dir, "work", ".show", "*.jpg")))
                        if Image.open(p).size == (512, 384)
                    ]
                    extra_imgs = [Image.open(p).convert("RGB") for p in sd_candidates[-2:]] + [
                        Image.open(hd_candidates[0]).convert("RGB")
                    ]
                    if choice_msg.get("tool_calls"):
                        for tc in choice_msg["tool_calls"]:
                            msgs.append({
                                "role": "tool",
                                "tool_call_id": tc["id"],
                                "name": tc["function"]["name"],
                                "content": "Captured updated 512x384 wrist/external frames and 1024x768 HD external view.",
                            })
                    msgs.append({
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": _pil_to_data_url(im)}} for im in extra_imgs
                        ]
                        + [
                            {
                                "type": "text",
                                "text": (
                                    "Here are the updated 512x384 camera views and the 1024x768 HD external camera frame. "
                                    "Inspect the object and gripper alignment carefully and output your next step."
                                ),
                            }
                        ],
                    })
                    return msgs, tools, f"real_mujoco:{os.path.basename(ep_dir)}"

    if domain == "libero" and eps:
        for ep_path in eps[:400]:
            ep_dir = os.path.dirname(ep_path)
            m_jsonl = os.path.join(ep_dir, "streams", "model.jsonl")
            m_bin = os.path.join(ep_dir, "streams", "model.bin")
            if not (os.path.isfile(m_jsonl) and os.path.isfile(m_bin)):
                continue
            ep_meta = json.load(open(ep_path))
            if "libero" not in str(ep_meta.get("spec", {}).get("task", "")).lower():
                continue
            recs = [json.loads(l) for l in open(m_jsonl)]
            if len(recs) < 4:
                continue
            with open(m_bin, "rb") as f:
                chosen = None
                for idx in range(min(len(recs), 8)):
                    r = recs[idx]
                    f.seek(r["offset"])
                    d = json.loads(zlib.decompress(f.read(r["size"])).decode("utf-8"))
                    msgs = d["request"]["messages"]
                    sizes = []
                    for m in msgs:
                        if isinstance(m.get("content"), list):
                            for c in m["content"]:
                                if c.get("type") == "image_url":
                                    url = c["image_url"]["url"]
                                    if url.startswith("data:image"):
                                        im = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
                                        sizes.append(im.size)
                    resp = json.loads(d["response"])
                    ptoks = int(resp.get("usage", {}).get("prompt_tokens", 0))
                    if len(sizes) >= 4 and all(w == h for w, h in sizes) and ptoks <= 10500:
                        chosen = (msgs, d["request"].get("tools") or [], resp)
                if chosen is not None:
                    msgs, tools, resp = chosen
                    choice_msg = resp["choices"][0]["message"]
                    asst_msg = {"role": "assistant", "content": choice_msg.get("content") or ""}
                    if choice_msg.get("reasoning_content"):
                        asst_msg["reasoning_content"] = choice_msg["reasoning_content"]
                    if choice_msg.get("tool_calls"):
                        asst_msg["tool_calls"] = choice_msg["tool_calls"]
                    msgs = list(msgs) + [asst_msg]
                    sq_candidates = [
                        p
                        for p in sorted(glob.glob(os.path.join(ep_dir, "work", ".show", "*.jpg")))
                        if Image.open(p).size == (512, 512)
                    ]
                    extra_imgs = [Image.open(p).convert("RGB") for p in sq_candidates[-2:]]
                    if choice_msg.get("tool_calls"):
                        for tc in choice_msg["tool_calls"]:
                            msgs.append({
                                "role": "tool",
                                "tool_call_id": tc["id"],
                                "name": tc["function"]["name"],
                                "content": "Captured updated 512x512 agentview and eye-in-hand frames.",
                            })
                    msgs.append({
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": _pil_to_data_url(im)}} for im in extra_imgs
                        ]
                        + [
                            {
                                "type": "text",
                                "text": (
                                    "Here are the updated 512x512 camera views. "
                                    "Inspect the object and gripper alignment carefully and output your next step."
                                ),
                            }
                        ],
                    })
                    return msgs, tools, f"real_libero:{os.path.basename(ep_dir)}"

    # Deterministic fallback if run on a node without /var/tmp/hal-shao-rstack-runs
    if domain == "mujoco":
        sizes = [(512, 384), (512, 384), (512, 384), (512, 384), (512, 384), (1024, 768)]
    else:
        sizes = [(512, 512)] * 6
    imgs = [make_synthetic_robot_image(w, h, seed=500 + i) for i, (w, h) in enumerate(sizes)]
    msgs = [
        {"role": "system", "content": "You are a robot manipulation assistant analyzing multi-view camera observations."},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": _pil_to_data_url(imgs[0])}},
                {"type": "image_url", "image_url": {"url": _pil_to_data_url(imgs[1])}},
                {"type": "text", "text": "Turn 1: Locate the target block and describe the gripper approach."},
            ],
        },
        {
            "role": "assistant",
            "content": "The red block is in the upper-left quadrant. I will move the end-effector 4 cm along +X and -2 cm along Y to align above the grasp center.",
        },
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": _pil_to_data_url(imgs[2])}},
                {"type": "image_url", "image_url": {"url": _pil_to_data_url(imgs[3])}},
                {"type": "text", "text": "Turn 2: Updated wrist and external frames after approach. Verify alignment."},
            ],
        },
        {
            "role": "assistant",
            "content": "Alignment looks centered within 5 mm. Lowering Z by 3 cm and closing gripper jaws to 0.02 m.",
        },
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": _pil_to_data_url(imgs[4])}},
                {"type": "image_url", "image_url": {"url": _pil_to_data_url(imgs[5])}},
                {"type": "text", "text": "Turn 3: Final verification frames including HD view. Confirm grasp and plan lift."},
            ],
        },
    ]
    return msgs, [], f"synthetic_{domain}"


def _worker_build_multiturn_fixtures(model_path: str, run_dir: str, out_pt: str) -> None:
    import torch
    from transformers import AutoProcessor
    from rstack.gateway.render import HFRenderer

    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    renderer = HFRenderer(
        processor.tokenizer,
        template_kwargs={"reasoning_effort": REASONING_EFFORT, "current_date": CURRENT_DATE},
        processor=processor,
    )

    fixtures: dict[str, Any] = {}
    for domain in ("mujoco", "libero"):
        msgs, tools, source_tag = _load_real_episode_turns(run_dir, domain)
        prompt_ids = renderer.prompt_ids(msgs, tools, add_generation_prompt=True)
        ordered_urls = renderer.ordered_image_urls(msgs)
        images = [renderer.image(u) for u in ordered_urls]
        img_sizes = [(im.width, im.height) for im in images]

        # Compute exact multi-turn assistant token mask within prompt_ids
        prior_asst_mask = [0] * len(prompt_ids)
        for idx, m in enumerate(msgs):
            if m.get("role") == "assistant":
                start = len(renderer.prompt_ids(msgs[:idx], tools, add_generation_prompt=True))
                end = len(renderer.prompt_ids(msgs[: idx + 1], tools, add_generation_prompt=False))
                for pos in range(max(0, start), min(len(prompt_ids), end)):
                    prior_asst_mask[pos] = 1

        # Precompute image processor tensors (exact verl AgentLoopWorkerTQ path)
        mm_out = processor.image_processor(images=images, return_tensors="pt")
        pv_fp32 = mm_out["pixel_values"].to(torch.float32).contiguous()
        pv_bf16 = mm_out["pixel_values"].to(torch.bfloat16).contiguous()
        grid_thw = mm_out["image_grid_thw"].to(torch.long).contiguous()

        # Store images as lossless PNG bytes so every worker gets bitwise identical PIL RGB images
        img_png_bytes = []
        for im in images:
            b = io.BytesIO()
            im.convert("RGB").save(b, format="PNG")
            img_png_bytes.append(b.getvalue())

        fixtures[domain] = {
            "domain": domain,
            "source_tag": source_tag,
            "prompt_ids": list(prompt_ids),
            "prior_asst_mask": prior_asst_mask,
            "n_prior_asst_tokens": int(sum(prior_asst_mask)),
            "n_images": len(images),
            "img_sizes": img_sizes,
            "img_png_bytes": img_png_bytes,
            "pixel_values_fp32": pv_fp32,
            "pixel_values_bf16": pv_bf16,
            "image_grid_thw": grid_thw,
        }
        print(
            f"[fixture:{domain}] source={source_tag} | prompt_len={len(prompt_ids)} | "
            f"prior_asst_toks={sum(prior_asst_mask)} | n_imgs={len(images)} | sizes={img_sizes}",
            flush=True,
        )

    torch.save(fixtures, out_pt)


# ==============================================================================
# GATE 4 & 5b (GPU WORKER): vLLM (TP=1, DFlash-2 k=8 ON / OFF, dedup_image_tokens)
# ==============================================================================


def _worker_vllm_multiturn(
    model_path: str,
    dflash_path: str,
    dflash_on: bool,
    fixtures_pt: str,
    ref_gen_pt: str,
    out_pt: str,
) -> None:
    import sitecustomize  # noqa: F401
    import torch
    from PIL import Image
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    from vllm.model_executor.models.muse_glimmer import MuseGlimmerVisionEncoder
    from verl.workers.rollout.utils import dedup_image_tokens
    from verl.workers.rollout.vllm.patch.model_patch import patch_vllm_muse_glimmer_ij_pos_encoding

    assert patch_vllm_muse_glimmer_ij_pos_encoding() is True
    assert patch_vllm_muse_glimmer_ij_pos_encoding() is True
    fn = MuseGlimmerVisionEncoder._get_pos_emb_layout
    assert _wrapper_depth(fn) == 1, f"Expected vLLM wrapper depth 1, got {_wrapper_depth(fn)}"

    fixtures = torch.load(fixtures_pt, weights_only=False)
    ref_gen = torch.load(ref_gen_pt, weights_only=False) if ref_gen_pt else None
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

    max_prompt_plus_gen = max(len(f["prompt_ids"]) for f in fixtures.values()) + 512
    max_model_len = max(16384, ((max_prompt_plus_gen + 1023) // 1024) * 1024)

    llm_kwargs: dict[str, Any] = dict(
        model=model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        tensor_parallel_size=1,
        gpu_memory_utilization=0.80,
        max_model_len=max_model_len,
        max_num_seqs=16,
        limit_mm_per_prompt={"image": 16},
        mm_device_do_normalize=False,
        disable_custom_all_reduce=True,
        enable_prefix_caching=False,
    )
    if dflash_on:
        llm_kwargs["speculative_config"] = {
            "method": "dflash",
            "model": dflash_path,
            "num_speculative_tokens": 8,
        }

    t0 = time.time()
    llm = LLM(**llm_kwargs)
    print(f"[vllm dflash={dflash_on}] loaded in {time.time() - t0:.1f}s (max_model_len={max_model_len})", flush=True)

    results: dict[str, Any] = {"_meta": {"dflash_on": dflash_on, "wrapper_depth": _wrapper_depth(fn)}}
    for domain in ("mujoco", "libero"):
        fx = fixtures[domain]
        imgs = [Image.open(io.BytesIO(b)).convert("RGB") for b in fx["img_png_bytes"]]
        prompt_ids = list(fx["prompt_ids"])
        # Exact production verl path: dedup_image_tokens before passing to vLLM!
        dedup_ids = dedup_image_tokens(prompt_ids, processor)

        # 1) Live RL stochastic rollout generation (temp=1.0, top_p=1.0, top_k=-1) when dflash_on (primary)
        #    When dflash_off, reuse exact gen_ids from dflash_on for exact token-by-token parity!
        if ref_gen is None:
            sp_live = SamplingParams(
                temperature=1.0,
                top_p=1.0,
                top_k=-1,
                seed=42,
                max_tokens=256,
                stop_token_ids=STOP_TOKEN_IDS,
                skip_special_tokens=False,
                logprobs=20,
            )
            g_out = llm.generate(
                [{"prompt_token_ids": dedup_ids, "multi_modal_data": {"image": imgs}}],
                sampling_params=sp_live,
                use_tqdm=False,
            )[0]
            assert list(g_out.prompt_token_ids) == prompt_ids, (
                f"[{domain}] dedup_image_tokens round-trip prompt_token_ids mismatch: "
                f"vLLM={len(g_out.prompt_token_ids)} vs HF={len(prompt_ids)}"
            )
            gen_ids = list(g_out.outputs[0].token_ids)
            decode_logprobs = [
                float(lp_dict[tid].logprob)
                for tid, lp_dict in zip(gen_ids, g_out.outputs[0].logprobs)
            ]
        else:
            gen_ids = list(ref_gen[domain]["gen_ids"])
            decode_logprobs = None

        # 2) Greedy decode check (temp=0.0, 64 tokens) to directly compare DFlash ON vs OFF live decode logprobs!
        sp_greedy = SamplingParams(
            temperature=0.0,
            max_tokens=64,
            stop_token_ids=STOP_TOKEN_IDS,
            skip_special_tokens=False,
            logprobs=1,
        )
        gr_out = llm.generate(
            [{"prompt_token_ids": dedup_ids, "multi_modal_data": {"image": imgs}}],
            sampling_params=sp_greedy,
            use_tqdm=False,
        )[0]
        assert list(gr_out.prompt_token_ids) == prompt_ids
        greedy_ids = list(gr_out.outputs[0].token_ids)
        greedy_logprobs = [
            float(lp_dict[tid].logprob)
            for tid, lp_dict in zip(greedy_ids, gr_out.outputs[0].logprobs)
        ]

        # 3) Teacher-forced prompt_logprobs on the FULL multi-turn sequence (prompt_ids + gen_ids)
        full_ids = prompt_ids + gen_ids
        full_dedup_ids = dedup_ids + gen_ids
        sp_tf = SamplingParams(temperature=1.0, top_p=1.0, max_tokens=1, prompt_logprobs=1)
        tf_out = llm.generate(
            [{"prompt_token_ids": full_dedup_ids, "multi_modal_data": {"image": imgs}}],
            sampling_params=sp_tf,
            use_tqdm=False,
        )[0]
        assert list(tf_out.prompt_token_ids) == full_ids, (
            f"[{domain}] full multi-turn prompt_token_ids mismatch!"
        )
        plps = tf_out.prompt_logprobs
        assert plps is not None and len(plps) == len(full_ids)
        # plps[t] holds log P(full_ids[t] | full_ids[:t]) for t >= 1
        tf_logprobs = [0.0]
        for t in range(1, len(full_ids)):
            lp_dict = plps[t]
            tid = full_ids[t]
            tf_logprobs.append(float(lp_dict[tid].logprob))

        results[domain] = {
            "prompt_len": len(prompt_ids),
            "gen_len": len(gen_ids),
            "full_len": len(full_ids),
            "gen_ids": gen_ids,
            "full_ids": full_ids,
            "decode_logprobs": decode_logprobs,
            "greedy_ids": greedy_ids,
            "greedy_logprobs": greedy_logprobs,
            "tf_logprobs": tf_logprobs,
        }
        print(
            f"[vllm dflash={dflash_on} {domain}] prompt_len={len(prompt_ids)} gen_len={len(gen_ids)} "
            f"greedy_len={len(greedy_ids)} tf_mean_gen_lp={np.mean(tf_logprobs[len(prompt_ids):]):.4f}",
            flush=True,
        )

    torch.save(results, out_pt)
    del llm
    gc.collect()
    torch.cuda.empty_cache()


# ==============================================================================
# GATE 3, 4 & 5a (2-GPU torchrun WORKER): Real verl FSDPEngineWithLMHead (SP=2)
# ==============================================================================


def _worker_fsdp2_sp2_actor_ref(
    model_path: str,
    fixtures_pt: str,
    vllm_on_pt: str,
    out_pt: str,
) -> None:
    """Runs inside `torchrun --nproc_per_node=2` on 2 GPUs of 10.244.11.64!
    Instantiates the REAL `verl` `FSDPEngineWithLMHead` for:
      1) Actor: strategy=fsdp2, model_dtype=fp32 (master weights), dtype=bfloat16 (MP),
         ulysses_sequence_parallel_size=2, use_torch_compile=False, param_offload=False,
         freeze_vision_encoder=True, FA4, Liger RoPE (nvidia-triton), Triton fused LM-head.
         Evaluates BOTH `bfloat16 pixel_values` AND `fp32 pixel_values`.
      2) Ref: strategy=fsdp2, model_dtype=bfloat16, dtype=bfloat16, param_offload=True,
         forward_only=True, ulysses_sequence_parallel_size=2, use_torch_compile=False,
         FA4, Liger RoPE (nvidia-triton), Triton fused LM-head.
         Verifies fsdp_version == 2, CPUOffloadPolicy, bfloat16 CPU weights!
    """
    import sitecustomize  # noqa: F401
    import torch
    import torch.distributed as dist
    from tensordict import NonTensorStack, TensorDict
    import transformers.models.muse_glimmer.modeling_muse_glimmer as hf_mod

    from verl.trainer.config import CheckpointConfig
    from verl.utils.dataset.dataset_utils import DatasetPadMode
    from verl.utils.tensor import tensordict_utils as tu
    from verl.workers.config import FSDPEngineConfig, FSDPOptimizerConfig, HFModelConfig
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead
    from verl.workers.engine.fsdp.utils.fsdp_utils import fsdp_version

    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    assert world_size == 2, f"Expected WORLD_SIZE=2 for SP=2 FSDP2 check, got {world_size}"

    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")

    try:
        fixtures = torch.load(fixtures_pt, weights_only=False)
        vllm_on = torch.load(vllm_on_pt, weights_only=False)

        def build_model_cfg() -> HFModelConfig:
            return HFModelConfig(
                path=model_path,
                trust_remote_code=True,
                use_remove_padding=True,
                enable_gradient_checkpointing=True,
                enable_activation_offload=False,
                use_liger=True,
                use_fused_kernels=True,
                fused_kernel_options={"impl_backend": "triton"},
                override_config={"attn_implementation": "flash_attention_4"},
            )

        def eval_engine_on_trajs(engine: FSDPEngineWithLMHead, pv_dtype_key: str) -> dict[str, list[float]]:
            out_lps: dict[str, list[float]] = {}
            with engine.eval_mode(), torch.no_grad():
                for domain in ("mujoco", "libero"):
                    fx = fixtures[domain]
                    full_ids = vllm_on[domain]["full_ids"]
                    seq_len = len(full_ids)
                    ids_t = torch.tensor(full_ids, dtype=torch.long)
                    pos_t = torch.arange(seq_len, dtype=torch.long)
                    offsets = torch.tensor([0, seq_len], dtype=torch.long)

                    pv = fx[pv_dtype_key]
                    grid = fx["image_grid_thw"]
                    mb = TensorDict(
                        {
                            "input_ids": torch.nested.nested_tensor_from_jagged(ids_t, offsets),
                            "position_ids": torch.nested.nested_tensor_from_jagged(pos_t, offsets),
                            "multi_modal_inputs": NonTensorStack({"pixel_values": pv, "image_grid_thw": grid}),
                        },
                        batch_size=[1],
                    )
                    tu.assign_non_tensor(
                        mb,
                        use_remove_padding=True,
                        use_fused_kernels=True,
                        pad_mode=DatasetPadMode.NO_PADDING,
                        calculate_entropy=False,
                        calculate_sum_pi_squared=False,
                        distillation_use_topk=False,
                        distillation_only=False,
                        score_centering=False,
                        temperature=1.0,
                    )
                    _, meta = engine.forward_step(mb, loss_function=None, forward_only=True)
                    # log_probs[i] = log P(full_ids[i+1] | full_ids[:i+1]); shift to align with full_ids[t]
                    lp_rolled = meta["model_output"]["log_probs"].values().float().cpu().tolist()
                    assert len(lp_rolled) == seq_len
                    aligned = [0.0] + lp_rolled[:-1]
                    out_lps[domain] = aligned
            return out_lps

        # ------------------------------------------------------------------
        # 1) Build & Run REAL FSDP2 (SP=2) ACTOR (fp32 master + bf16 MP)
        # ------------------------------------------------------------------
        t0 = time.time()
        actor_engine_cfg = FSDPEngineConfig(
            strategy="fsdp2",
            model_dtype="fp32",
            dtype="bfloat16",
            reshard_after_forward=True,
            param_offload=False,
            optimizer_offload=False,
            ulysses_sequence_parallel_size=2,
            freeze_vision_encoder=True,
            use_torch_compile=False,
            forward_only=False,
            use_remove_padding=True,
        )
        actor_optim_cfg = FSDPOptimizerConfig(lr=1e-6, weight_decay=0.01, clip_grad=1.0)
        actor_engine = FSDPEngineWithLMHead(
            model_config=build_model_cfg(),
            engine_config=actor_engine_cfg,
            optimizer_config=actor_optim_cfg,
            checkpoint_config=CheckpointConfig(),
        )
        actor_engine.initialize()
        actor_fsdp_ver = int(fsdp_version(actor_engine.module))
        hf_depth_after_actor = _wrapper_depth(hf_mod.MuseGlimmerVisionPatchEmbedder.forward)
        assert actor_fsdp_ver == 2, f"Actor expected FSDP2, got {actor_fsdp_ver}"
        assert hf_depth_after_actor == 1, f"HF wrapper depth after FSDP2 actor init={hf_depth_after_actor}"

        if rank == 0:
            print(f"[fsdp2-sp2] Actor initialized (FSDP v{actor_fsdp_ver}) in {time.time() - t0:.1f}s", flush=True)

        actor_bf16_pv = eval_engine_on_trajs(actor_engine, "pixel_values_bf16")
        actor_fp32_pv = eval_engine_on_trajs(actor_engine, "pixel_values_fp32")

        # ------------------------------------------------------------------
        # 2) Build & Run REAL FSDP2 (SP=2) REF (bf16 + CPUOffloadPolicy)
        #    Keep actor alive alongside ref to verify coexistence on 2 GPUs!
        # ------------------------------------------------------------------
        t1 = time.time()
        ref_engine_cfg = FSDPEngineConfig(
            strategy="fsdp2",
            model_dtype="bfloat16",
            dtype="bfloat16",
            reshard_after_forward=True,
            param_offload=True,
            optimizer_offload=False,
            ulysses_sequence_parallel_size=2,
            use_torch_compile=False,
            forward_only=True,
            use_remove_padding=True,
        )
        ref_engine = FSDPEngineWithLMHead(
            model_config=build_model_cfg(),
            engine_config=ref_engine_cfg,
            optimizer_config=None,
            checkpoint_config=CheckpointConfig(),
        )
        ref_engine.initialize()
        ref_fsdp_ver = int(fsdp_version(ref_engine.module))
        ref_uses_cpu_offload = bool(getattr(ref_engine, "_uses_fsdp2_cpu_offload_policy", False))
        first_ref_param = next(ref_engine.module.parameters())
        ref_param_dtype = str(first_ref_param.dtype)
        ref_param_device = str(first_ref_param.device.type)
        hf_depth_after_ref = _wrapper_depth(hf_mod.MuseGlimmerVisionPatchEmbedder.forward)

        # BUG-4 Guard: verify ALL RoPE inv_freq buffers stay strictly torch.float32 on BOTH actor & ref!
        actor_inv_freq_dtypes = {
            n: str(b.dtype) for n, b in actor_engine.module.named_buffers() if "inv_freq" in n
        }
        ref_inv_freq_dtypes = {
            n: str(b.dtype) for n, b in ref_engine.module.named_buffers() if "inv_freq" in n
        }
        assert actor_inv_freq_dtypes and all(v == "torch.float32" for v in actor_inv_freq_dtypes.values()), (
            f"BUG-4: Actor inv_freq buffers downcast from fp32: {actor_inv_freq_dtypes}"
        )
        assert ref_inv_freq_dtypes and all(v == "torch.float32" for v in ref_inv_freq_dtypes.values()), (
            f"BUG-4: Ref inv_freq buffers downcast from fp32: {ref_inv_freq_dtypes}"
        )

        assert ref_fsdp_ver == 2, f"BUG-2: Ref fell back to FSDP v{ref_fsdp_ver}!"
        assert ref_uses_cpu_offload is True, "BUG-2: Ref did not activate FSDP2 CPUOffloadPolicy!"
        assert first_ref_param.dtype == torch.bfloat16, f"BUG-2: Ref param dtype={ref_param_dtype} != bfloat16!"
        assert first_ref_param.device.type == "cpu", f"BUG-2: Ref param device={ref_param_device} != cpu!"
        assert hf_depth_after_ref == 1, f"HF wrapper depth after FSDP2 ref init={hf_depth_after_ref}"

        if rank == 0:
            print(
                f"[fsdp2-sp2] Ref initialized (FSDP v{ref_fsdp_ver}, cpu_offload={ref_uses_cpu_offload}, "
                f"param_dtype={ref_param_dtype}, param_device={ref_param_device}) in {time.time() - t1:.1f}s",
                flush=True,
            )

        ref_bf16_pv = eval_engine_on_trajs(ref_engine, "pixel_values_bf16")

        if rank == 0:
            torch.save(
                {
                    "meta": {
                        "world_size": world_size,
                        "sp_size": 2,
                        "actor_fsdp_version": actor_fsdp_ver,
                        "ref_fsdp_version": ref_fsdp_ver,
                        "ref_uses_fsdp2_cpu_offload_policy": ref_uses_cpu_offload,
                        "ref_param_dtype": ref_param_dtype,
                        "ref_param_device": ref_param_device,
                        "actor_inv_freq_dtypes": actor_inv_freq_dtypes,
                        "ref_inv_freq_dtypes": ref_inv_freq_dtypes,
                        "hf_wrapper_depth": hf_depth_after_ref,
                        "attn_implementation": "flash_attention_4",
                        "liger_rope_impl": os.environ.get("LIGER_KERNEL_IMPL_ROPE"),
                        "fused_lm_head_backend": "triton",
                    },
                    "actor_bf16_pv": actor_bf16_pv,
                    "actor_fp32_pv": actor_fp32_pv,
                    "ref_bf16_pv": ref_bf16_pv,
                },
                out_pt,
            )

        dist.barrier()
        del ref_engine
        del actor_engine
        gc.collect()
        torch.cuda.empty_cache()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


# ==============================================================================
# AGGREGATION & METRICS COMPUTATION (Exact verl formulas)
# ==============================================================================


def _aggregate_multiturn_metrics(fixtures_pt: str, vllm_on_pt: str, vllm_off_pt: str, fsdp_pt: str) -> dict[str, Any]:
    """Compute Gate 3, Gate 4, Gate 5a, Gate 5b metrics using exact verl helpers."""
    code = f"""
import json
import numpy as np
import torch
from verl.trainer.ppo.core_algos import kl_penalty
from verl.trainer.ppo.rollout_corr_helper import compute_offpolicy_metrics

fixtures = torch.load({fixtures_pt!r}, weights_only=False)
vllm_on = torch.load({vllm_on_pt!r}, weights_only=False)
vllm_off = torch.load({vllm_off_pt!r}, weights_only=False)
fsdp = torch.load({fsdp_pt!r}, weights_only=False)

def pair_stats(lp_a, lp_b, mask_bool):
    a = torch.tensor(lp_a, dtype=torch.float64)
    b = torch.tensor(lp_b, dtype=torch.float64)
    m = torch.tensor(mask_bool, dtype=torch.bool)
    diff = (a - b)[m]
    abs_diff = diff.abs()
    kl_mat = kl_penalty(a.unsqueeze(0), b.unsqueeze(0), "low_var_kl")
    kl_val = float(kl_mat[0][m].mean().item())
    offp = compute_offpolicy_metrics(
        old_log_prob=a.unsqueeze(0).float(),
        rollout_log_prob=b.unsqueeze(0).float(),
        response_mask=m.unsqueeze(0),
    )
    return {{
        "n_tokens": int(m.sum().item()),
        "mean_abs_dlp": float(abs_diff.mean().item()),
        "p95_abs_dlp": float(torch.quantile(abs_diff, 0.95).item()),
        "max_abs_dlp": float(abs_diff.max().item()),
        "kl_loss_low_var": kl_val,
        "ppo_kl": float(offp["kl"]),
        "k3_kl": float(offp["k3_kl"]),
        "chi2_token": float(offp["chi2_token"]),
        "ppl_ratio": float(offp["ppl_ratio"]),
        "training_ppl": float(offp["training_ppl"]),
        "rollout_ppl": float(offp["rollout_ppl"]),
    }}

out = {{
    "fsdp_meta": fsdp["meta"],
    "gate3_actor_vs_ref": {{}},
    "gate4_fsdp2_vs_vllm_decode": {{}},
    "gate4_fsdp2_vs_vllm_multiturn_tf": {{}},
    "gate5a_bf16_vs_fp32_pv": {{}},
    "gate5b_dflash_on_vs_off_tf": {{}},
    "gate5b_dflash_on_vs_off_greedy": {{}},
    "trajectories": {{}},
}}

for domain in ("mujoco", "libero"):
    fx = fixtures[domain]
    von = vllm_on[domain]
    voff = vllm_off[domain]
    p_len = von["prompt_len"]
    g_len = von["gen_len"]
    f_len = von["full_len"]

    # Mask 1: live generated response tokens [p_len : f_len]
    gen_mask = [False] * p_len + [True] * g_len
    # Mask 2: ALL multi-turn assistant tokens (prior turns + newly generated turn)
    all_asst_mask = [bool(x) for x in fx["prior_asst_mask"]] + [True] * g_len
    all_asst_mask[0] = False  # token 0 has no predecessor

    act_bf16 = fsdp["actor_bf16_pv"][domain]
    act_fp32 = fsdp["actor_fp32_pv"][domain]
    ref_bf16 = fsdp["ref_bf16_pv"][domain]
    v_on_tf = von["tf_logprobs"]
    v_off_tf = voff["tf_logprobs"]
    v_on_dec_full = [0.0] * p_len + list(von["decode_logprobs"])

    out["trajectories"][domain] = {{
        "source_tag": fx["source_tag"],
        "n_images": fx["n_images"],
        "img_sizes": fx["img_sizes"],
        "prompt_len": p_len,
        "gen_len": g_len,
        "full_len": f_len,
        "n_all_asst_tokens": int(sum(all_asst_mask)),
    }}

    # Gate 3: FSDP2 SP=2 Actor vs FSDP2 SP=2 Ref across ALL multi-turn assistant tokens
    out["gate3_actor_vs_ref"][domain] = pair_stats(act_bf16, ref_bf16, all_asst_mask)

    # Gate 4a: FSDP2 SP=2 Actor vs vLLM (DFlash-2 k=8) on live decode tokens (temp=1.0, top_p=1.0)
    out["gate4_fsdp2_vs_vllm_decode"][domain] = pair_stats(act_bf16, v_on_dec_full, gen_mask)

    # Gate 4b: FSDP2 SP=2 Actor vs vLLM (DFlash-2 k=8) across ALL multi-turn assistant tokens (teacher-forced)
    out["gate4_fsdp2_vs_vllm_multiturn_tf"][domain] = pair_stats(act_bf16, v_on_tf, all_asst_mask)

    # Gate 5a: bfloat16 pixel_values vs fp32 pixel_values in FSDP2 SP=2
    out["gate5a_bf16_vs_fp32_pv"][domain] = pair_stats(act_bf16, act_fp32, all_asst_mask)

    # Gate 5b: DFlash-2 k=8 ON vs OFF teacher-forced across ALL multi-turn assistant tokens
    out["gate5b_dflash_on_vs_off_tf"][domain] = pair_stats(v_on_tf, v_off_tf, all_asst_mask)

    # Gate 5b (live decode): Greedy decode DFlash-2 k=8 ON vs OFF on matching prefix
    g_on_ids, g_off_ids = von["greedy_ids"], voff["greedy_ids"]
    g_on_lp, g_off_lp = von["greedy_logprobs"], voff["greedy_logprobs"]
    min_g = min(len(g_on_ids), len(g_off_ids))
    match_len = 0
    for i in range(min_g):
        if g_on_ids[i] != g_off_ids[i]:
            break
        match_len += 1
    if match_len > 0:
        d_g = np.abs(np.array(g_on_lp[:match_len]) - np.array(g_off_lp[:match_len]))
        out["gate5b_dflash_on_vs_off_greedy"][domain] = {{
            "greedy_len_on": len(g_on_ids),
            "greedy_len_off": len(g_off_ids),
            "prefix_match_len": match_len,
            "exact_greedy_match": g_on_ids == g_off_ids,
            "mean_abs_dlp": float(np.mean(d_g)),
            "max_abs_dlp": float(np.max(d_g)),
        }}
    else:
        out["gate5b_dflash_on_vs_off_greedy"][domain] = {{
            "greedy_len_on": len(g_on_ids),
            "greedy_len_off": len(g_off_ids),
            "prefix_match_len": 0,
            "exact_greedy_match": False,
            "mean_abs_dlp": float("nan"),
            "max_abs_dlp": float("nan"),
        }}

print("AGG_JSON:" + json.dumps(out))
"""
    proc = subprocess.run([QWEN4_RL_PY, "-c", code], env=build_exact_rl_env(), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Aggregation failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    marker = [l for l in proc.stdout.splitlines() if l.startswith("AGG_JSON:")]
    assert marker, f"Missing AGG_JSON marker:\n{proc.stdout}"
    return json.loads(marker[-1][len("AGG_JSON:") :])


def _evaluate_multiturn_assertions(agg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Apply strict CI pass/fail thresholds for Gates 3, 4, 5a, 5b."""
    verdicts: dict[str, dict[str, Any]] = {}

    # Gate 3: Actor FSDP2 SP=2 vs Ref FSDP2 SP=2 -> exact 0.0000 (< 1e-5 max, kl_loss < 1e-6)
    g3_ok = True
    g3_reasons: list[str] = []
    meta = agg["fsdp_meta"]
    if meta["actor_fsdp_version"] != 2 or meta["ref_fsdp_version"] != 2:
        g3_ok = False
        g3_reasons.append(f"FSDP versions: actor={meta['actor_fsdp_version']} ref={meta['ref_fsdp_version']}")
    if not meta["ref_uses_fsdp2_cpu_offload_policy"] or meta["ref_param_dtype"] != "torch.bfloat16":
        g3_ok = False
        g3_reasons.append(f"Ref offload/dtype invalid: {meta}")
    for dom in ("mujoco", "libero"):
        s = agg["gate3_actor_vs_ref"][dom]
        if s["max_abs_dlp"] >= 1e-5:
            g3_ok = False
            g3_reasons.append(f"{dom} max|dlogp|={s['max_abs_dlp']:.2e} >= 1e-5")
        if abs(s["kl_loss_low_var"]) >= 1e-6:
            g3_ok = False
            g3_reasons.append(f"{dom} kl_loss={s['kl_loss_low_var']:.2e} >= 1e-6")
    verdicts["gate3"] = {"status": "PASS" if g3_ok else "FAIL", "reasons": g3_reasons}

    # Gate 4: FSDP2 SP=2 vs vLLM (TP=1, DFlash-2 k=8) on MuJoCo vs LIBERO
    g4_ok = True
    g4_reasons: list[str] = []
    # Thresholds reflect BF16 FA4+Liger+FSDP2 vs FlashInfer+vLLM numerical floor at 10k+ tokens:
    # - multiturn_tf (full ~1.7k-2.5k assistant tokens): tight bounds
    # - live_decode (256 temp=1.0 stochastic tokens): includes higher-entropy tail samples
    gate4_limits = {
        "gate4_fsdp2_vs_vllm_multiturn_tf": ("multiturn_tf", 0.06, 0.015, 0.08, 0.02),
        "gate4_fsdp2_vs_vllm_decode": ("live_decode", 0.12, 0.02, 0.25, 0.02),
    }
    for subkey, (label, max_mean_dlp, max_abs_kl, max_chi2, max_ppl_err) in gate4_limits.items():
        for dom in ("mujoco", "libero"):
            s = agg[subkey][dom]
            if s["mean_abs_dlp"] >= max_mean_dlp:
                g4_ok = False
                g4_reasons.append(f"{label}/{dom} mean|dlogp|={s['mean_abs_dlp']:.5f} >= {max_mean_dlp}")
            if abs(s["ppo_kl"]) >= max_abs_kl:
                g4_ok = False
                g4_reasons.append(f"{label}/{dom} |ppo_kl|={abs(s['ppo_kl']):.5f} >= {max_abs_kl}")
            if s["chi2_token"] >= max_chi2:
                g4_ok = False
                g4_reasons.append(f"{label}/{dom} chi2_token={s['chi2_token']:.5f} >= {max_chi2}")
            if abs(s["ppl_ratio"] - 1.0) >= max_ppl_err:
                g4_ok = False
                g4_reasons.append(f"{label}/{dom} |ppl_ratio-1|={abs(s['ppl_ratio']-1.0):.5f} >= {max_ppl_err}")
        # MuJoCo non-square parity must be as tight as LIBERO square parity (no BUG-1 blowup!)
        m_mean = agg[subkey]["mujoco"]["mean_abs_dlp"]
        l_mean = agg[subkey]["libero"]["mean_abs_dlp"]
        if m_mean > max(2.0 * l_mean, l_mean + 0.02):
            g4_ok = False
            g4_reasons.append(f"{label}: MuJoCo mean|dlogp| ({m_mean:.5f}) >> LIBERO ({l_mean:.5f})")
    verdicts["gate4"] = {"status": "PASS" if g4_ok else "FAIL", "reasons": g4_reasons}

    # Gate 5a: bfloat16 vs fp32 pixel_values lossless
    g5a_ok = True
    g5a_reasons: list[str] = []
    for dom in ("mujoco", "libero"):
        s = agg["gate5a_bf16_vs_fp32_pv"][dom]
        if s["mean_abs_dlp"] >= 1e-4 or s["max_abs_dlp"] >= 5e-3:
            g5a_ok = False
            g5a_reasons.append(
                f"{dom} bf16 vs fp32 pixel_values: mean={s['mean_abs_dlp']:.2e}, max={s['max_abs_dlp']:.2e}"
            )
    verdicts["gate5a"] = {"status": "PASS" if g5a_ok else "FAIL", "reasons": g5a_reasons}

    # Gate 5b: DFlash-2 k=8 ON vs OFF exact logprob parity (< 1e-3)
    g5b_ok = True
    g5b_reasons: list[str] = []
    for dom in ("mujoco", "libero"):
        s = agg["gate5b_dflash_on_vs_off_tf"][dom]
        if s["mean_abs_dlp"] >= 1e-3:
            g5b_ok = False
            g5b_reasons.append(f"{dom} DFlash ON vs OFF tf mean|dlogp|={s['mean_abs_dlp']:.6f} >= 1e-3")
    verdicts["gate5b"] = {"status": "PASS" if g5b_ok else "FAIL", "reasons": g5b_reasons}

    return verdicts


# ==============================================================================
# DRIVER (Ray Client strictly pinned to target node, or --local)
# ==============================================================================


def run_ci_driver(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.time()
    script_path = os.path.abspath(__file__)

    print("=" * 92)
    print(f"MUSE-1.5 RL PRE-FLIGHT CI SUITE | node={args.node_ip} | skip_gpu={args.skip_gpu}")
    print("=" * 92, flush=True)

    # ------------------------------------------------------------------
    # Phase 0: CPU Gates (Gate 1 CPU, Gate 2, Gate 6)
    # ------------------------------------------------------------------
    print("\n[Phase 0] Running CPU Gates (Gate 1 CPU, Gate 2 Hydra Config, Gate 6 BUG-3c & Sampler)...", flush=True)
    gate1_cpu = run_gate1_cpu()
    print(f"  [PASS] Gate 1 (CPU): sitecustomize sync + single-wrap depth=1 (vLLM & HF) ({gate1_cpu['wall_s']}s)", flush=True)

    gate2 = run_gate2_config_gate()
    print(f"  [PASS] Gate 2 (Hydra Config): ref FSDP2+BF16+no-compile & actor FSDP2 ({gate2['wall_s']}s)", flush=True)

    gate6 = run_gate6_score_centering_and_sampler_guard()
    print(
        f"  [PASS] Gate 6 (BUG-3c + Sampler): KL@top_p=0.95,top_k=64={gate6['bug3c_topp95_topk64']['kl_when_policy_eq_ref']:.2e} "
        f"| RStackSimpleSampler clean790+family5 ({gate6['wall_s']}s)",
        flush=True,
    )

    report: dict[str, Any] = {
        "node_ip": args.node_ip,
        "model_path": args.model_path,
        "dflash_model_path": args.dflash_model_path,
        "gate1_cpu": gate1_cpu,
        "gate2_config": gate2,
        "gate6_bug3c_and_sampler": gate6,
    }

    if args.skip_gpu:
        report["overall_status"] = "PASS_CPU_ONLY"
        report["total_wall_s"] = round(time.time() - t_start, 2)
        if args.json_out:
            os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
            Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("\nALL CPU PRE-FLIGHT GATES PASSED!")
        return report

    # ------------------------------------------------------------------
    # Connect to Ray Client strictly pinned to --node-ip (10.244.11.64)
    # ------------------------------------------------------------------
    import ray

    os.environ["RAY_AUTH_MODE"] = "disabled"
    os.environ["RAY_USE_UVLOOP"] = "0"
    ray.init(address=args.ray_address, ignore_reinit_error=True)

    node_ip = args.node_ip
    node_res = {f"node:{node_ip}": 0.01}
    run_id = f"muse15_preflight_{int(time.time())}"
    remote_tmp = f"/var/tmp/{run_id}"

    @ray.remote(num_cpus=1, num_gpus=0, resources=node_res)
    def check_gpu_mem_remote(expected_ip: str) -> dict[str, Any]:
        ip = socket.gethostbyname(socket.gethostname())
        assert ip == expected_ip, f"SAFETY VIOLATION: landed on {ip} instead of {expected_ip}!"
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"]
        ).decode().strip()
        used = _parse_nvidia_smi_used_mib(smi)
        return {"host": socket.gethostname(), "ip": ip, "smi": smi, "used_mib": used}

    @ray.remote(num_cpus=4, num_gpus=0, resources=node_res)
    def run_cpu_subproc_remote(expected_ip: str, worker_args: list[str], label: str) -> dict[str, Any]:
        ip = socket.gethostbyname(socket.gethostname())
        assert ip == expected_ip, f"SAFETY VIOLATION: landed on {ip} instead of {expected_ip}!"
        os.makedirs(remote_tmp, exist_ok=True)
        env = build_exact_rl_env()
        t0 = time.time()
        proc = subprocess.run([QWEN4_RL_PY, "-u", script_path] + worker_args, env=env, capture_output=True, text=True)
        dt = time.time() - t0
        if proc.returncode != 0:
            raise RuntimeError(
                f"Remote CPU worker [{label}] failed (rc={proc.returncode}, {dt:.1f}s)\n"
                f"--- STDOUT ---\n{proc.stdout[-3000:]}\n--- STDERR ---\n{proc.stderr[-3000:]}"
            )
        return {"label": label, "ip": ip, "wall_s": round(dt, 2), "stdout": proc.stdout[-1500:]}

    @ray.remote(num_cpus=8, num_gpus=1, resources=node_res)
    def run_1gpu_worker_remote(expected_ip: str, worker_args: list[str], label: str, extra_env: dict[str, str] | None = None) -> dict[str, Any]:
        ip = socket.gethostbyname(socket.gethostname())
        assert ip == expected_ip, f"SAFETY VIOLATION: landed on {ip} instead of {expected_ip}!"
        os.makedirs(remote_tmp, exist_ok=True)
        env = build_exact_rl_env(extra_env)
        t0 = time.time()
        proc = subprocess.run([QWEN4_RL_PY, "-u", script_path] + worker_args, env=env, capture_output=True, text=True)
        dt = time.time() - t0
        if proc.returncode != 0:
            raise RuntimeError(
                f"Remote 1-GPU worker [{label}] failed (rc={proc.returncode}, {dt:.1f}s)\n"
                f"--- STDOUT ---\n{proc.stdout[-3500:]}\n--- STDERR ---\n{proc.stderr[-3500:]}"
            )
        return {
            "label": label,
            "ip": ip,
            "gpus": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "wall_s": round(dt, 2),
            "stdout": proc.stdout[-1500:],
        }

    @ray.remote(num_cpus=16, num_gpus=2, resources=node_res)
    def run_2gpu_torchrun_remote(expected_ip: str, worker_args: list[str], label: str) -> dict[str, Any]:
        ip = socket.gethostbyname(socket.gethostname())
        assert ip == expected_ip, f"SAFETY VIOLATION: landed on {ip} instead of {expected_ip}!"
        os.makedirs(remote_tmp, exist_ok=True)
        env = build_exact_rl_env()
        port = _find_free_port()
        cmd = [
            QWEN4_RL_PY,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=2",
            f"--master_port={port}",
            script_path,
        ] + worker_args
        t0 = time.time()
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        dt = time.time() - t0
        if proc.returncode != 0:
            raise RuntimeError(
                f"Remote 2-GPU torchrun [{label}] failed (rc={proc.returncode}, {dt:.1f}s)\n"
                f"--- STDOUT ---\n{proc.stdout[-3500:]}\n--- STDERR ---\n{proc.stderr[-3500:]}"
            )
        return {
            "label": label,
            "ip": ip,
            "gpus": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "wall_s": round(dt, 2),
            "stdout": proc.stdout[-1500:],
        }

    @ray.remote(num_cpus=2, num_gpus=0, resources=node_res)
    def read_json_and_aggregate_remote(expected_ip: str, gate1_json: str, fixtures_pt: str, vllm_on_pt: str, vllm_off_pt: str, fsdp_pt: str) -> dict[str, Any]:
        ip = socket.gethostbyname(socket.gethostname())
        assert ip == expected_ip, f"SAFETY VIOLATION: landed on {ip} instead of {expected_ip}!"
        g1_gpu = json.loads(Path(gate1_json).read_text(encoding="utf-8"))
        agg = _aggregate_multiturn_metrics(fixtures_pt, vllm_on_pt, vllm_off_pt, fsdp_pt)
        return {"gate1_gpu": g1_gpu, "multiturn_agg": agg}

    @ray.remote(num_cpus=1, num_gpus=0, resources=node_res)
    def cleanup_remote_tmp(expected_ip: str, path: str) -> None:
        ip = socket.gethostbyname(socket.gethostname())
        assert ip == expected_ip, f"SAFETY VIOLATION: landed on {ip} instead of {expected_ip}!"
        shutil.rmtree(path, ignore_errors=True)

    try:
        # Pre-flight GPU cleanliness check
        pre_gpu = ray.get(check_gpu_mem_remote.remote(node_ip))
        print(f"\n[Pre-flight] {pre_gpu['host']} ({pre_gpu['ip']}) GPU memory MiB: {pre_gpu['used_mib']}", flush=True)
        assert all(m == 0 for m in pre_gpu["used_mib"]), f"Node {node_ip} GPUs not clean: {pre_gpu['used_mib']}"

        fixtures_pt = f"{remote_tmp}/multiturn_fixtures.pt"
        gate1_hf_pt = f"{remote_tmp}/gate1_hf.pt"
        gate1_json = f"{remote_tmp}/gate1_gpu.json"
        vllm_on_pt = f"{remote_tmp}/vllm_dflash_on.pt"
        vllm_off_pt = f"{remote_tmp}/vllm_dflash_off.pt"
        fsdp_pt = f"{remote_tmp}/fsdp2_sp2_actor_ref.pt"

        # ------------------------------------------------------------------
        # Phase 1: Build real multi-turn MuJoCo + LIBERO fixtures on node
        # ------------------------------------------------------------------
        print(f"\n[Phase 1] Building real multi-turn MuJoCo & LIBERO fixtures on {node_ip}...", flush=True)
        fx_meta = ray.get(
            run_cpu_subproc_remote.remote(
                node_ip,
                [
                    "--worker-mode", "build_fixtures",
                    "--model-path", args.model_path,
                    "--mujoco-run-dir", args.mujoco_run_dir,
                    "--out-path", fixtures_pt,
                ],
                "build_fixtures",
            )
        )
        print(fx_meta["stdout"].strip(), flush=True)

        # ------------------------------------------------------------------
        # Phase 2 (Parallel on 2 GPUs of 10.244.11.64):
        #   - GPU A: Gate 1 HF reference (1 GPU)
        #   - GPU B: vLLM (TP=1, DFlash-2 k=8 ON) multi-turn decode + TF (1 GPU)
        # ------------------------------------------------------------------
        print(f"\n[Phase 2] Launching Gate 1 HF ref + vLLM (DFlash-2 k=8 ON) in parallel on {node_ip}...", flush=True)
        fut_g1_hf = run_1gpu_worker_remote.remote(
            node_ip,
            ["--worker-mode", "gate1_hf", "--model-path", args.model_path, "--out-path", gate1_hf_pt],
            "gate1_hf",
        )
        fut_vllm_on = run_1gpu_worker_remote.remote(
            node_ip,
            [
                "--worker-mode", "vllm_multiturn",
                "--model-path", args.model_path,
                "--dflash-model-path", args.dflash_model_path,
                "--dflash-on",
                "--fixtures-pt", fixtures_pt,
                "--out-path", vllm_on_pt,
            ],
            "vllm_dflash_on",
            {"VLLM_ENABLE_V1_MULTIPROCESSING": "0"},
        )
        p2_res = ray.get([fut_g1_hf, fut_vllm_on])
        for r in p2_res:
            print(f"  [{r['label']}] finished on {r['ip']} GPU={r['gpus']} in {r['wall_s']}s", flush=True)
            if r["stdout"].strip():
                print("   ", r["stdout"].strip().replace("\n", "\n    "), flush=True)

        # ------------------------------------------------------------------
        # Phase 3 (Parallel on all 4 GPUs of 10.244.11.64!):
        #   - GPU A (1 GPU): Gate 1 vLLM full-stack vision parity
        #   - GPU B (1 GPU): vLLM (TP=1, DFlash-2 OFF) multi-turn parity
        #   - GPUs C+D (2 GPUs, torchrun SP=2): FSDP2 Actor (fp32/bf16 + bf16/fp32 pv) + Ref (bf16 + CPUOffload)
        # ------------------------------------------------------------------
        print(
            f"\n[Phase 3] Launching Gate 1 vLLM (1 GPU) + vLLM DFlash-OFF (1 GPU) + "
            f"FSDP2 SP=2 Actor+Ref (2 GPUs) in parallel on {node_ip}...",
            flush=True,
        )
        fut_g1_vllm = run_1gpu_worker_remote.remote(
            node_ip,
            [
                "--worker-mode", "gate1_vllm",
                "--model-path", args.model_path,
                "--hf-pt", gate1_hf_pt,
                "--out-path", gate1_json,
            ],
            "gate1_vllm",
            {"VLLM_ENABLE_V1_MULTIPROCESSING": "0"},
        )
        fut_vllm_off = run_1gpu_worker_remote.remote(
            node_ip,
            [
                "--worker-mode", "vllm_multiturn",
                "--model-path", args.model_path,
                "--dflash-model-path", args.dflash_model_path,
                "--fixtures-pt", fixtures_pt,
                "--ref-gen-pt", vllm_on_pt,
                "--out-path", vllm_off_pt,
            ],
            "vllm_dflash_off",
            {"VLLM_ENABLE_V1_MULTIPROCESSING": "0"},
        )
        fut_fsdp2 = run_2gpu_torchrun_remote.remote(
            node_ip,
            [
                "--worker-mode", "fsdp2_sp2",
                "--model-path", args.model_path,
                "--fixtures-pt", fixtures_pt,
                "--vllm-on-pt", vllm_on_pt,
                "--out-path", fsdp_pt,
            ],
            "fsdp2_sp2_actor_ref",
        )
        p3_res = ray.get([fut_g1_vllm, fut_vllm_off, fut_fsdp2])
        for r in p3_res:
            print(f"  [{r['label']}] finished on {r['ip']} GPU={r['gpus']} in {r['wall_s']}s", flush=True)
            if r["stdout"].strip():
                print("   ", r["stdout"].strip().replace("\n", "\n    "), flush=True)

        # ------------------------------------------------------------------
        # Phase 4: Aggregate, Assert All Gates, Cleanup & Verify [0,0,0,0] MiB
        # ------------------------------------------------------------------
        collected = ray.get(
            read_json_and_aggregate_remote.remote(
                node_ip, gate1_json, fixtures_pt, vllm_on_pt, vllm_off_pt, fsdp_pt
            )
        )
        ray.get(cleanup_remote_tmp.remote(node_ip, remote_tmp))

        # Allow CUDA driver a brief moment to reclaim memory if needed, then verify [0,0,0,0] MiB
        post_gpu = ray.get(check_gpu_mem_remote.remote(node_ip))
        if any(m != 0 for m in post_gpu["used_mib"]):
            time.sleep(3)
            post_gpu = ray.get(check_gpu_mem_remote.remote(node_ip))

        verdicts = _evaluate_multiturn_assertions(collected["multiturn_agg"])
        all_pass = (
            gate1_cpu["status"] == "PASS"
            and collected["gate1_gpu"]["status"] == "PASS"
            and gate2["status"] == "PASS"
            and gate6["status"] == "PASS"
            and all(v["status"] == "PASS" for v in verdicts.values())
            and all(m == 0 for m in post_gpu["used_mib"])
        )

        report.update({
            "pre_gpu_mib": pre_gpu["used_mib"],
            "post_gpu_mib": post_gpu["used_mib"],
            "post_gpu_smi": post_gpu["smi"],
            "gate1_gpu": collected["gate1_gpu"],
            "multiturn_metrics": collected["multiturn_agg"],
            "verdicts": {
                "gate1_bug1_vision_parity": "PASS" if (gate1_cpu["status"] == "PASS" and collected["gate1_gpu"]["status"] == "PASS") else "FAIL",
                "gate2_bug2_hydra_config": gate2["status"],
                "gate3_fsdp2_actor_vs_ref": verdicts["gate3"]["status"],
                "gate4_fsdp2_vs_vllm_multiturn": verdicts["gate4"]["status"],
                "gate5a_bf16_vs_fp32_pixel_values": verdicts["gate5a"]["status"],
                "gate5b_dflash_on_vs_off": verdicts["gate5b"]["status"],
                "gate6_bug3c_and_sampler": gate6["status"],
                "gpu_cleanup_zero_mib": "PASS" if all(m == 0 for m in post_gpu["used_mib"]) else "FAIL",
            },
            "failure_reasons": {k: v["reasons"] for k, v in verdicts.items() if v["reasons"]},
            "overall_status": "PASS" if all_pass else "FAIL",
            "total_wall_s": round(time.time() - t_start, 2),
        })

        if args.json_out:
            os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
            Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")

        _print_summary_report(report)
        if not all_pass:
            raise SystemExit(1)
        return report
    finally:
        try:
            ray.get(cleanup_remote_tmp.remote(node_ip, remote_tmp))
        except Exception:
            pass
        ray.shutdown()


def _print_summary_report(report: dict[str, Any]) -> None:
    print("\n" + "=" * 96)
    print(f"MUSE-1.5 PRE-FLIGHT CI SUMMARY | OVERALL: {report['overall_status']} | wall={report['total_wall_s']}s")
    print("=" * 96)
    for k, v in report["verdicts"].items():
        print(f"  {k:<40} : {v}")

    print("\n--- Gate 1 (GPU): vLLM vs HF Vision Parity (wrapper depth vLLM=1, HF=1) ---")
    for cname, m in report["gate1_gpu"]["cases"].items():
        print(
            f"  {cname:<28} | pos_relL2={m['pos_rel_l2']*100:.4f}% cos={m['pos_mean_cos']:.6f} | "
            f"50L-ViT cos={m['vis_mean_cos']:.5f} | KL={m['kl_vllm_hf']:.5f} | top1={m['top1_match']}"
        )

    mt = report["multiturn_metrics"]
    print("\n--- Gate 3: 2-GPU FSDP2 (SP=2) Actor vs FSDP2 (SP=2) Ref (CPUOffload BF16) ---")
    for dom in ("mujoco", "libero"):
        s = mt["gate3_actor_vs_ref"][dom]
        print(
            f"  {dom:<8} (n={s['n_tokens']:>4}) | mean|dlogp|={s['mean_abs_dlp']:.6f} | "
            f"max|dlogp|={s['max_abs_dlp']:.6f} | kl_loss={s['kl_loss_low_var']:.6f}"
        )

    print("\n--- Gate 4: FSDP2 (SP=2) vs vLLM (TP=1, DFlash-2 k=8) Multi-Turn Parity ---")
    for label, key in [("live_decode", "gate4_fsdp2_vs_vllm_decode"), ("multiturn_tf", "gate4_fsdp2_vs_vllm_multiturn_tf")]:
        for dom in ("mujoco", "libero"):
            s = mt[key][dom]
            print(
                f"  {label:<12} {dom:<7} (n={s['n_tokens']:>4}) | mean|dlogp|={s['mean_abs_dlp']:.5f} | "
                f"p95={s['p95_abs_dlp']:.5f} | ppo_kl={s['ppo_kl']:+.5f} | k3_kl={s['k3_kl']:.5f} | "
                f"chi2={s['chi2_token']:.5f} | ppl_ratio={s['ppl_ratio']:.5f}"
            )

    print("\n--- Gate 5a: bfloat16 vs fp32 pixel_values in FSDP2 (SP=2) ---")
    for dom in ("mujoco", "libero"):
        s = mt["gate5a_bf16_vs_fp32_pv"][dom]
        print(f"  {dom:<8} (n={s['n_tokens']:>4}) | mean|dlogp|={s['mean_abs_dlp']:.6f} | max|dlogp|={s['max_abs_dlp']:.6f}")

    print("\n--- Gate 5b: vLLM DFlash-2 k=8 ON vs OFF ---")
    for dom in ("mujoco", "libero"):
        s = mt["gate5b_dflash_on_vs_off_tf"][dom]
        g = mt["gate5b_dflash_on_vs_off_greedy"][dom]
        print(
            f"  {dom:<8} tf(n={s['n_tokens']:>4}): mean|dlogp|={s['mean_abs_dlp']:.6f} max={s['max_abs_dlp']:.6f} | "
            f"greedy: match={g['prefix_match_len']}/{g['greedy_len_on']} mean|dlogp|={g['mean_abs_dlp']:.6f}"
        )

    print(f"\n--- Post-Flight GPU Memory on {report['node_ip']}: {report['post_gpu_mib']} MiB ---")


def main() -> None:
    ap = argparse.ArgumentParser(description="Permanent End-to-End Muse-1.5 RL Pre-Flight CI Suite")
    ap.add_argument(
        "--worker-mode",
        choices=["driver", "build_fixtures", "gate1_hf", "gate1_vllm", "vllm_multiturn", "fsdp2_sp2"],
        default="driver",
    )
    ap.add_argument("--ray-address", default=DEFAULT_RAY_ADDR)
    ap.add_argument("--node-ip", default=DEFAULT_NODE_IP)
    ap.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    ap.add_argument("--dflash-model-path", default=DEFAULT_DFLASH_PATH)
    ap.add_argument("--mujoco-run-dir", default=DEFAULT_MUJOCO_RUN_DIR)
    ap.add_argument("--json-out", default=DEFAULT_JSON_OUT)
    ap.add_argument("--skip-gpu", action="store_true")
    # Internal worker args
    ap.add_argument("--out-path", default="", help=argparse.SUPPRESS)
    ap.add_argument("--hf-pt", default="", help=argparse.SUPPRESS)
    ap.add_argument("--fixtures-pt", default="", help=argparse.SUPPRESS)
    ap.add_argument("--ref-gen-pt", default="", help=argparse.SUPPRESS)
    ap.add_argument("--vllm-on-pt", default="", help=argparse.SUPPRESS)
    ap.add_argument("--dflash-on", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.worker_mode == "driver":
        run_ci_driver(args)
    elif args.worker_mode == "build_fixtures":
        _worker_build_multiturn_fixtures(args.model_path, args.mujoco_run_dir, args.out_path)
    elif args.worker_mode == "gate1_hf":
        _worker_gate1_hf(args.model_path, args.out_path)
    elif args.worker_mode == "gate1_vllm":
        _worker_gate1_vllm(args.model_path, args.hf_pt, args.out_path)
    elif args.worker_mode == "vllm_multiturn":
        _worker_vllm_multiturn(
            args.model_path, args.dflash_model_path, args.dflash_on, args.fixtures_pt, args.ref_gen_pt, args.out_path
        )
    elif args.worker_mode == "fsdp2_sp2":
        _worker_fsdp2_sp2_actor_ref(args.model_path, args.fixtures_pt, args.vllm_on_pt, args.out_path)


if __name__ == "__main__":
    main()
