#!/usr/bin/env python3
"""Permanent automated test suite for Muse-Glimmer-1.5 `use_ij_pos_encoding` vLLM <-> HF parity.

Covers:
1. CPU unit tests (run via `pytest`):
   - Forward import order (`sitecustomize` -> vLLM -> `patch_vllm_muse_glimmer_ij_pos_encoding()` x2)
   - Reverse import order (vLLM -> `patch_vllm_muse_glimmer_ij_pos_encoding()` -> `sitecustomize` -> patch again)
   - HF `MuseGlimmerVisionPatchEmbedder` forward & reverse import order
   - Double-wrap immunity (exact wrapper depth == 1, both `_muse15_ij_patched` & `_verl_ij_pos_patched` set)
   - Exact `ij` layout verification on non-square grids `(28, 38)`, `(54, 72)`, `(34, 46)`, `(52, 92)` and square `(38, 38)`
   - Sync check between standalone `sitecustomize.py` and `verl_v12_muse` copy

2. Live GPU numerical parity test on real `Muse-Glimmer-1.5-30B` (`--gpu-parity`):
   - Compares HuggingFace `MuseGlimmerForConditionalGeneration` (exact FSDP2 actor/ref init) vs
     vLLM `MuseGlimmerForCausalLM` (after `sitecustomize` + `patch_vllm_muse_glimmer_ij_pos_encoding()` x2,
     exact `vLLMColocateWorkerExtension` init) on BOTH vision embeddings AND full-model next-token
     logits/logprobs across:
       * 512x512 (LIBERO 1:1)
       * 512x384 (MuJoCo 4:3)
       * 1024x768 (MuJoCo HD 4:3)
       * 640x480 (RealSense 4:3)
       * 1280x720 (RealSense 16:9)
       * Multi-image mixed-resolution (512x384 + 1024x768)
   - Also reports BEFORE-FIX (double-wrap / `xy` pos-emb) vs AFTER-FIX (single-wrap / `ij` pos-emb) table.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

MUSE_PATCH_DIR = Path("/home/hal-shared/yuxuan-afd/shared/code/hal-shao/scripts/muse_glimmer_vllm_patch")
VERL_ROOT = Path("/home/hal-shared/yuxuan-afd/shared/code/hal-shao/verl_v12_muse")
VERL_PATCH_FILE = (
    VERL_ROOT
    / "examples"
    / "rstack_muse_glimmer_nvl72"
    / "scripts"
    / "muse_glimmer_vllm_patch"
    / "sitecustomize.py"
)
DEFAULT_MODEL_PATH = "/home/hal-shared/yuxuan-afd/shared/models/Muse-Glimmer-1.5-30B"

TEST_GRIDS = [
    (38, 38),  # LIBERO 512x512 (square)
    (28, 38),  # MuJoCo 512x384 (4:3)
    (54, 72),  # MuJoCo HD 1024x768 (4:3)
    (34, 46),  # RealSense 640x480 (4:3)
    (52, 92),  # RealSense 1280x720 (16:9)
]

GPU_PARITY_CASES: list[dict[str, Any]] = [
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


def _run_python_subprocess(code: str, pythonpath_entries: list[str]) -> str:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(pythonpath_entries)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Subprocess failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout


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


def test_sitecustomize_copies_in_sync() -> None:
    src = (MUSE_PATCH_DIR / "sitecustomize.py").read_text()
    dst = VERL_PATCH_FILE.read_text()
    assert src == dst, f"{MUSE_PATCH_DIR / 'sitecustomize.py'} and {VERL_PATCH_FILE} have diverged!"


def test_vllm_forward_import_order_double_wrap_immunity() -> None:
    """Import sitecustomize -> vLLM muse_glimmer -> patch_vllm_muse_glimmer_ij_pos_encoding() x2."""
    code = _REF_IJ_SNIPPET + r"""
import sitecustomize
from types import SimpleNamespace
from vllm.model_executor.models.muse_glimmer import MuseGlimmerVisionEncoder
from verl.workers.rollout.vllm.patch.model_patch import patch_vllm_muse_glimmer_ij_pos_encoding

assert patch_vllm_muse_glimmer_ij_pos_encoding() is True
assert patch_vllm_muse_glimmer_ij_pos_encoding() is True

fn = MuseGlimmerVisionEncoder._get_pos_emb_layout
assert getattr(fn, "_muse15_ij_patched", False) is True
assert getattr(fn, "_verl_ij_pos_patched", False) is True
assert wrapper_depth(fn) == 1, f"Expected wrapper depth 1, got {wrapper_depth(fn)}"

dummy = SimpleNamespace(pos_emb_height=16, pos_emb_width=16, use_ij_pos_encoding=True)
for gh, gw in [(38, 38), (28, 38), (54, 72), (34, 46), (52, 92)]:
    idx, w = fn(dummy, gh, gw)
    ref_idx, ref_w = ref_pos_emb_layout(16, 16, gh, gw, swap_hw=False)
    assert np.array_equal(idx, ref_idx), f"ij indices mismatch on {(gh, gw)}"
    assert np.allclose(w, ref_w, atol=1e-6), f"ij weights mismatch on {(gh, gw)}"
    if gh != gw:
        xy_idx, _ = ref_pos_emb_layout(16, 16, gh, gw, swap_hw=True)
        assert not np.array_equal(idx, xy_idx), f"Non-square {(gh, gw)} unexpectedly matched xy!"

# Muse 1.0 fallback (use_ij_pos_encoding=False) must still preserve xy behavior.
dummy_v10 = SimpleNamespace(pos_emb_height=16, pos_emb_width=16, use_ij_pos_encoding=False)
idx_v10, w_v10 = fn(dummy_v10, 28, 38)
xy_idx, xy_w = ref_pos_emb_layout(16, 16, 28, 38, swap_hw=True)
assert np.array_equal(idx_v10, xy_idx) and np.allclose(w_v10, xy_w, atol=1e-6)
print("OK_VLLM_FORWARD")
"""
    out = _run_python_subprocess(code, [str(MUSE_PATCH_DIR), str(VERL_ROOT)])
    assert "OK_VLLM_FORWARD" in out


def test_vllm_reverse_import_order_double_wrap_immunity() -> None:
    """Import vLLM muse_glimmer first -> model_patch -> sitecustomize -> model_patch."""
    code = _REF_IJ_SNIPPET + f"""
import sys
from types import SimpleNamespace
from vllm.model_executor.models.muse_glimmer import MuseGlimmerVisionEncoder
from verl.workers.rollout.vllm.patch.model_patch import patch_vllm_muse_glimmer_ij_pos_encoding

assert patch_vllm_muse_glimmer_ij_pos_encoding() is True
sys.path.insert(0, {str(MUSE_PATCH_DIR)!r})
import sitecustomize  # noqa: F401
assert patch_vllm_muse_glimmer_ij_pos_encoding() is True

fn = MuseGlimmerVisionEncoder._get_pos_emb_layout
assert getattr(fn, "_muse15_ij_patched", False) is True
assert getattr(fn, "_verl_ij_pos_patched", False) is True
assert wrapper_depth(fn) == 1, f"Expected wrapper depth 1, got {{wrapper_depth(fn)}}"

dummy = SimpleNamespace(pos_emb_height=16, pos_emb_width=16, use_ij_pos_encoding=True)
for gh, gw in [(38, 38), (28, 38), (54, 72), (34, 46), (52, 92)]:
    idx, w = fn(dummy, gh, gw)
    ref_idx, ref_w = ref_pos_emb_layout(16, 16, gh, gw, swap_hw=False)
    assert np.array_equal(idx, ref_idx), f"ij indices mismatch on {{(gh, gw)}}"
    assert np.allclose(w, ref_w, atol=1e-6), f"ij weights mismatch on {{(gh, gw)}}"
    if gh != gw:
        xy_idx, _ = ref_pos_emb_layout(16, 16, gh, gw, swap_hw=True)
        assert not np.array_equal(idx, xy_idx), f"Non-square {{(gh, gw)}} unexpectedly matched xy!"
print("OK_VLLM_REVERSE")
"""
    out = _run_python_subprocess(code, [str(VERL_ROOT)])
    assert "OK_VLLM_REVERSE" in out


def test_hf_forward_and_reverse_import_order_double_wrap_immunity() -> None:
    """Verify HF MuseGlimmerVisionPatchEmbedder is wrapped exactly once in both import orders and matches vLLM ij."""
    verify_hf_body = _REF_IJ_SNIPPET + r"""
import torch
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerVisionConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerVisionPatchEmbedder

fwd = MuseGlimmerVisionPatchEmbedder.forward
assert getattr(fwd, "_muse15_ij_patched", False) is True
assert getattr(fwd, "_verl_ij_pos_patched", False) is True
assert wrapper_depth(fwd) == 1, f"Expected HF wrapper depth 1, got {wrapper_depth(fwd)}"

# Instantiate a tiny vision patch embedder with use_ij_pos_encoding=True and zero conv weights
# so forward output equals pure interpolated 2D positional embedding.
cfg = MuseGlimmerVisionConfig(
    hidden_size=16,
    num_attention_heads=2,
    num_hidden_layers=1,
    intermediate_size=32,
    patch_size=2,
    patch_temporal=1,
    spatial_merge_size=2,
    pos_emb_height=16,
    pos_emb_width=16,
    use_ij_pos_encoding=True,
)
embedder = MuseGlimmerVisionPatchEmbedder(cfg)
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
        rel_l2 = np.linalg.norm(out - ref) / (np.linalg.norm(ref) + 1e-12)
        assert rel_l2 < 1e-5, f"HF pos emb mismatch vs ij ref on {(gh, gw)}: rel_l2={rel_l2}"
        if gh != gw:
            xy_idx, xy_w = ref_pos_emb_layout(16, 16, gh, gw, swap_hw=True)
            xy_ref = (table[xy_idx] * xy_w[..., None]).sum(axis=0)
            xy_rel = np.linalg.norm(out - xy_ref) / (np.linalg.norm(xy_ref) + 1e-12)
            assert xy_rel > 0.5, f"HF pos emb unexpectedly close to xy on {(gh, gw)}: xy_rel={xy_rel}"
print("OK_HF")
"""
    forward_code = (
        "import sitecustomize\n"
        "import transformers.models.muse_glimmer.modeling_muse_glimmer as hf_mod\n"
        "from verl.workers.engine.fsdp.models.vlm import _patch_muse_glimmer_ij_pos_encoding\n"
        "_patch_muse_glimmer_ij_pos_encoding(hf_mod)\n"
        "_patch_muse_glimmer_ij_pos_encoding(hf_mod)\n"
        + verify_hf_body
    )
    out_fwd = _run_python_subprocess(forward_code, [str(MUSE_PATCH_DIR), str(VERL_ROOT)])
    assert "OK_HF" in out_fwd

    reverse_code = (
        "import sys\n"
        "import transformers.models.muse_glimmer.modeling_muse_glimmer as hf_mod\n"
        "from verl.workers.engine.fsdp.models.vlm import _patch_muse_glimmer_ij_pos_encoding\n"
        "_patch_muse_glimmer_ij_pos_encoding(hf_mod)\n"
        f"sys.path.insert(0, {str(MUSE_PATCH_DIR)!r})\n"
        "import sitecustomize\n"
        "_patch_muse_glimmer_ij_pos_encoding(hf_mod)\n"
        + verify_hf_body
    )
    out_rev = _run_python_subprocess(reverse_code, [str(VERL_ROOT)])
    assert "OK_HF" in out_rev


def make_synthetic_robot_image(width: int, height: int, seed: int = 0):
    """Create a deterministic, spatially asymmetric RGB image with strong H vs W structure."""
    from PIL import Image

    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    xn = xx / max(width - 1, 1)
    yn = yy / max(height - 1, 1)
    r = (180.0 * xn + 50.0 * np.sin(8.0 * np.pi * xn) + rng.normal(0, 4, (height, width))).clip(0, 255)
    g = (180.0 * yn + 50.0 * np.cos(6.0 * np.pi * yn) + rng.normal(0, 4, (height, width))).clip(0, 255)
    b = (220.0 * ((xn > 0.65) & (yn < 0.35)).astype(np.float32) + 40.0 * (1.0 - xn * yn)).clip(0, 255)
    # Place distinct asymmetric colored blocks (red top-left, green bottom-right, yellow mid-right)
    r[int(0.1 * height) : int(0.3 * height), int(0.05 * width) : int(0.2 * width)] = 245
    g[int(0.1 * height) : int(0.3 * height), int(0.05 * width) : int(0.2 * width)] = 20
    b[int(0.1 * height) : int(0.3 * height), int(0.05 * width) : int(0.2 * width)] = 20

    r[int(0.65 * height) : int(0.9 * height), int(0.75 * width) : int(0.95 * width)] = 20
    g[int(0.65 * height) : int(0.9 * height), int(0.75 * width) : int(0.95 * width)] = 240
    b[int(0.65 * height) : int(0.9 * height), int(0.75 * width) : int(0.95 * width)] = 40

    img = np.stack([r, g, b], axis=-1).astype(np.uint8)
    return Image.fromarray(img, mode="RGB")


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


def _hf_worker_main(model_path: str, out_path: str) -> None:
    import gc
    import sitecustomize  # noqa: F401
    import torch
    import transformers.models.muse_glimmer.modeling_muse_glimmer as hf_mod
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from verl.workers.engine.fsdp.models.vlm import _patch_muse_glimmer_ij_pos_encoding

    torch.backends.cuda.enable_cudnn_sdp(False)

    _patch_muse_glimmer_ij_pos_encoding(hf_mod)
    _patch_muse_glimmer_ij_pos_encoding(hf_mod)
    fwd = hf_mod.MuseGlimmerVisionPatchEmbedder.forward
    assert getattr(fwd, "_muse15_ij_patched", False) and getattr(fwd, "_verl_ij_pos_patched", False)

    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        trust_remote_code=True,
    )
    model.eval()
    assert bool(getattr(model.config.vision_config, "use_ij_pos_encoding", False)) is True

    results: dict[str, Any] = {}
    with torch.no_grad():
        for case_idx, case in enumerate(GPU_PARITY_CASES):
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

            # Level 1: exact 2D positional embedding + patch_embedder output
            zero_px = torch.zeros_like(pixel_values)
            hf_pos_emb = model.model.vision_tower.patch_embedder(zero_px, image_grid_thw).float().cpu().numpy()
            hf_patch_emb = model.model.vision_tower.patch_embedder(pixel_values, image_grid_thw).float().cpu().numpy()

            # Level 2: full 50-layer ViT + adapter + projection + perception_emb_norm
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

    torch.save(results, out_path)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def _vllm_worker_main(model_path: str, hf_path: str, out_json: str) -> None:
    import gc
    import sitecustomize  # noqa: F401
    import torch
    from vllm import LLM, SamplingParams
    from vllm.model_executor.models.muse_glimmer import MuseGlimmerVisionEncoder
    from verl.workers.rollout.vllm.patch.model_patch import patch_vllm_muse_glimmer_ij_pos_encoding

    # Reproduce exact vLLMColocateWorkerExtension.__new__ sequence after sitecustomize!
    assert patch_vllm_muse_glimmer_ij_pos_encoding() is True
    assert patch_vllm_muse_glimmer_ij_pos_encoding() is True

    fn = MuseGlimmerVisionEncoder._get_pos_emb_layout
    assert getattr(fn, "_muse15_ij_patched", False) is True
    assert getattr(fn, "_verl_ij_pos_patched", False) is True
    depth = 0
    cur = fn
    while hasattr(cur, "__wrapped__"):
        depth += 1
        cur = cur.__wrapped__
    assert depth == 1, f"Expected vLLM _get_pos_emb_layout wrapper depth 1, got {depth}"

    hf_results = torch.load(hf_path, weights_only=False)

    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        tensor_parallel_size=1,
        enforce_eager=True,
        enable_prefix_caching=False,
        mm_processor_cache_gb=0,
        max_model_len=4096,
        gpu_memory_utilization=0.80,
        limit_mm_per_prompt={"image": 4},
        trust_remote_code=True,
    )

    # Locate underlying model inside V1 in-process engine (VLLM_ENABLE_V1_MULTIPROCESSING=0)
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

    def _eval_mode(mode_name: str, use_ij: bool) -> dict[str, Any]:
        vllm_model.vision_encoder.use_ij_pos_encoding = use_ij
        mode_metrics: dict[str, Any] = {}
        sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20)
        for case_idx, case in enumerate(GPU_PARITY_CASES):
            name = case["name"]
            ref = hf_results[name]
            imgs = [make_synthetic_robot_image(w, h, seed=100 * case_idx + i) for i, (w, h) in enumerate(case["sizes"])]
            grid_thw = torch.tensor(ref["image_grid_thw"], dtype=torch.long)
            pv_gpu = ref["pixel_values_bf16"].to("cuda:0", dtype=torch.bfloat16)

            with torch.no_grad():
                # Level 1: exact 2D pos_emb & patch_embedder output from vLLM VisionEncoder
                vllm_pos_parts = [
                    vllm_model.vision_encoder._get_pos_emb(int(gh), int(gw), pv_gpu.device).to(torch.bfloat16)
                    for gt, gh, gw in ref["image_grid_thw"]
                    for _ in range(int(gt))
                ]
                vllm_pos = torch.cat(vllm_pos_parts, dim=0)
                vllm_patch = vllm_model.vision_encoder.conv1_linear(pv_gpu) + vllm_pos
                pos_m = _compute_tensor_metrics(vllm_pos.float().cpu().numpy(), ref["pos_emb"])
                patch_m = _compute_tensor_metrics(vllm_patch.float().cpu().numpy(), ref["patch_emb"])

                # Level 2: full 50-layer ViT + adapter + projection + perception_emb_norm
                vllm_vis_list = vllm_model.embed_multimodal(pixel_values=pv_gpu, image_grid_thw=grid_thw)
                vllm_vis = torch.cat(list(vllm_vis_list), dim=0).float().cpu().numpy()

            vis_m = _compute_tensor_metrics(vllm_vis, ref["vis_emb"])

            captured_logits.clear()
            mm_data = {"image": imgs[0] if len(imgs) == 1 else imgs}
            # Pass raw prompt text (which already starts with <|begin_of_text|> and contains <|patch|>);
            # vLLM expands <|patch|> identically to HF with add_special_tokens=False.
            prompt_text_vllm = ref["text"]

            outs = llm.generate([{"prompt": prompt_text_vllm, "multi_modal_data": mm_data}], sampling_params=sp, use_tqdm=False)
            out0 = outs[0]
            prompt_ids_match = list(out0.prompt_token_ids) == list(ref["input_ids"])
            if not prompt_ids_match:
                raise AssertionError(
                    f"[{name}] Prompt token IDs mismatch! vLLM len={len(out0.prompt_token_ids)} vs HF len={len(ref['input_ids'])}; "
                    f"vLLM[:8]={out0.prompt_token_ids[:8]} vs HF[:8]={ref['input_ids'][:8]}"
                )

            assert len(captured_logits) >= 1, f"[{name}] Failed to capture vLLM logits!"
            vllm_logits = captured_logits[-1]
            # Full-vocab logits & logprobs parity
            hf_logits = ref["next_logits"]
            logits_m = _compute_tensor_metrics(vllm_logits, hf_logits)

            vllm_lp = torch.log_softmax(torch.from_numpy(vllm_logits), dim=-1).numpy()
            hf_lp = ref["next_logprobs"]
            # Logprobs parity on HF's top-20 tokens (most relevant for RL/logprob parity; full-vocab tail has huge negative values)
            top20_ids = ref["top20_ids"]
            lp_top20_m = _compute_tensor_metrics(vllm_lp[top20_ids], hf_lp[top20_ids])
            # Full-vocab KL(HF || vLLM) and KL(vLLM || HF)
            p_hf = np.exp(hf_lp.astype(np.float64))
            p_vllm = np.exp(vllm_lp.astype(np.float64))
            kl_hf_vllm = float(np.sum(p_hf * (hf_lp.astype(np.float64) - vllm_lp.astype(np.float64))))
            kl_vllm_hf = float(np.sum(p_vllm * (vllm_lp.astype(np.float64) - hf_lp.astype(np.float64))))

            vllm_top1 = int(out0.outputs[0].token_ids[0])
            hf_top1 = int(top20_ids[0])
            # Also check SamplingParams logprob for sampled token matches our captured log_softmax
            sp_top1_lp = float(out0.outputs[0].logprobs[0][vllm_top1].logprob)
            assert abs(sp_top1_lp - float(vllm_lp[vllm_top1])) < 1e-3, (
                f"SamplingParams logprob {sp_top1_lp} != captured {vllm_lp[vllm_top1]}"
            )

            mode_metrics[name] = {
                "grid_thw": ref["image_grid_thw"],
                "prompt_ids_match": prompt_ids_match,
                "pos_rel_l2": pos_m["rel_l2"],
                "pos_max_abs": pos_m["max_abs"],
                "pos_mean_cos": pos_m["mean_cos"],
                "patch_rel_l2": patch_m["rel_l2"],
                "patch_max_abs": patch_m["max_abs"],
                "patch_mean_cos": patch_m["mean_cos"],
                "vis_rel_l2": vis_m["rel_l2"],
                "vis_max_abs": vis_m["max_abs"],
                "vis_mean_cos": vis_m["mean_cos"],
                "logits_rel_l2": logits_m["rel_l2"],
                "logits_max_abs": logits_m["max_abs"],
                "logits_mean_cos": logits_m["mean_cos"],
                "top20_lp_rel_l2": lp_top20_m["rel_l2"],
                "top20_lp_max_abs": lp_top20_m["max_abs"],
                "top20_lp_mean_cos": lp_top20_m["mean_cos"],
                "kl_vllm_hf": kl_vllm_hf,
                "kl_hf_vllm": kl_hf_vllm,
                "top1_match": vllm_top1 == hf_top1,
                "vllm_top1": vllm_top1,
                "hf_top1": hf_top1,
            }
        return mode_metrics

    after_metrics = _eval_mode("after_fix_ij", use_ij=True)
    before_metrics = _eval_mode("before_fix_double_wrap_xy", use_ij=False)

    report = {
        "vllm_wrapper_depth": depth,
        "after_fix": after_metrics,
        "before_fix": before_metrics,
    }
    Path(out_json).write_text(json.dumps(report, indent=2))

    # Clean teardown so GPU memory returns strictly to 0 MiB
    del llm
    gc.collect()
    torch.cuda.empty_cache()


def run_gpu_parity(model_path: str = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="muse15_parity_") as tmpdir:
        hf_path = os.path.join(tmpdir, "hf_ref.pt")
        out_json = os.path.join(tmpdir, "parity_report.json")
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join([str(MUSE_PATCH_DIR), str(VERL_ROOT)])
        env["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        env["TOKENIZERS_PARALLELISM"] = "false"
        env["HF_HUB_OFFLINE"] = "1"
        env["VLLM_ALLREDUCE_USE_FLASHINFER"] = "0"
        # Force clean system/CUDA-13.0 toolchain (override any inherited Ray worker conda env vars)
        env["CC"] = "/usr/bin/gcc"
        env["CXX"] = "/usr/bin/g++"
        env["CUDA_HOME"] = "/home/hal-shared/AFD/cuda-13.0"
        env["CUDA_PATH"] = "/home/hal-shared/AFD/cuda-13.0"
        env["CUDACXX"] = "/home/hal-shared/AFD/cuda-13.0/bin/nvcc"
        venv_bin = str(Path(sys.executable).parent)
        env["PATH"] = f"{venv_bin}:/home/hal-shared/AFD/cuda-13.0/bin:/usr/bin:/bin"
        env["LIBRARY_PATH"] = "/var/tmp/hal-shao-driver-lib:/home/hal-shared/AFD/cuda-13.0/lib64:/home/hal-shared/AFD/cuda-13.0/lib64/stubs"
        env["TRITON_CACHE_DIR"] = "/var/tmp/hal-shao-triton"
        env["FLASHINFER_WORKSPACE_BASE"] = "/var/tmp/hal-shao-flashinfer"
        os.makedirs(env["TRITON_CACHE_DIR"], exist_ok=True)
        os.makedirs(env["FLASHINFER_WORKSPACE_BASE"], exist_ok=True)

        print("[1/2] Running HuggingFace Muse-Glimmer-1.5-30B reference subprocess...", flush=True)
        p_hf = subprocess.run(
            [sys.executable, __file__, "--_hf-worker", "--model-path", model_path, "--hf-out", hf_path],
            env=env,
            check=False,
        )
        if p_hf.returncode != 0:
            raise RuntimeError(f"HF worker failed with exit code {p_hf.returncode}")

        print("[2/2] Running vLLM Muse-Glimmer-1.5-30B (sitecustomize + model_patch x2) subprocess...", flush=True)
        p_vllm = subprocess.run(
            [
                sys.executable,
                __file__,
                "--_vllm-worker",
                "--model-path",
                model_path,
                "--hf-out",
                hf_path,
                "--json-out",
                out_json,
            ],
            env=env,
            check=False,
        )
        if p_vllm.returncode != 0:
            raise RuntimeError(f"vLLM worker failed with exit code {p_vllm.returncode}")

        report = json.loads(Path(out_json).read_text())

    # Print formatted before/after table
    print("\n=== Muse-Glimmer-1.5-30B LIVE GPU PARITY REPORT (vLLM vs HF) ===")
    header = (
        f"{'Case':<28} | {'Grid':<24} | "
        f"{'BEFORE PosEmb relL2/cos':<24} | {'AFTER PosEmb relL2/cos':<24} | "
        f"{'BEFORE 50L-ViT relL2/cos':<25} | {'AFTER 50L-ViT relL2/cos':<25} | "
        f"{'BEFORE KL/Top20Max':<20} | {'AFTER KL/Top20Max':<20} | {'Top1'}"
    )
    print(header)
    print("-" * len(header))
    for case in GPU_PARITY_CASES:
        name = case["name"]
        b = report["before_fix"][name]
        a = report["after_fix"][name]
        print(
            f"{name:<28} | {str(a['grid_thw']):<24} | "
            f"{b['pos_rel_l2']*100:6.2f}% / {b['pos_mean_cos']:.5f}     | "
            f"{a['pos_rel_l2']*100:6.4f}% / {a['pos_mean_cos']:.6f}   | "
            f"{b['vis_rel_l2']*100:6.2f}% / {b['vis_mean_cos']:.5f}      | "
            f"{a['vis_rel_l2']*100:6.2f}% / {a['vis_mean_cos']:.5f}      | "
            f"{b['kl_vllm_hf']:.5f} / {b['top20_lp_max_abs']:.3f}   | "
            f"{a['kl_vllm_hf']:.5f} / {a['top20_lp_max_abs']:.3f}   | "
            f"B:{int(b['top1_match'])} A:{int(a['top1_match'])}"
        )

    # Strict assertions on AFTER FIX
    for case in GPU_PARITY_CASES:
        name = case["name"]
        a = report["after_fix"][name]
        assert a["prompt_ids_match"], f"{name}: prompt token IDs mismatch!"
        # Level 1: 2D Pos-Emb & Patch-Embedder must match to bf16 machine precision (< 0.5%, cos > 0.9999)
        assert a["pos_rel_l2"] < 0.005, f"{name}: AFTER pos_emb rel_L2={a['pos_rel_l2']:.6f} >= 0.5%!"
        assert a["pos_mean_cos"] > 0.9999, f"{name}: AFTER pos_emb mean_cos={a['pos_mean_cos']:.6f} <= 0.9999!"
        assert a["patch_rel_l2"] < 0.005, f"{name}: AFTER patch_emb rel_L2={a['patch_rel_l2']:.6f} >= 0.5%!"
        assert a["patch_mean_cos"] > 0.9999, f"{name}: AFTER patch_emb mean_cos={a['patch_mean_cos']:.6f} <= 0.9999!"
        # Level 2: Full 50-layer bf16 ViT + adapter + projection (HF bf16 vs HF fp32 floor is ~19.5%)
        assert a["vis_rel_l2"] < 0.20, f"{name}: AFTER 50L-ViT rel_L2={a['vis_rel_l2']:.6f} >= 20%!"
        assert a["vis_mean_cos"] > 0.98, f"{name}: AFTER 50L-ViT mean_cos={a['vis_mean_cos']:.6f} <= 0.98!"
        # Level 3: Full 30B model next-token logits & logprobs
        assert a["logits_mean_cos"] > 0.995, f"{name}: AFTER logits mean_cos={a['logits_mean_cos']:.6f} <= 0.995!"
        assert a["kl_vllm_hf"] < 0.05, f"{name}: AFTER KL(vLLM||HF)={a['kl_vllm_hf']:.6f} >= 0.05!"
        assert a["top1_match"], f"{name}: AFTER top-1 mismatch (vLLM={a['vllm_top1']} vs HF={a['hf_top1']})!"
        # Confirm BEFORE FIX genuinely reproduces BUG-1 on all non-square cases
        if name != "LIBERO_512x512":
            b = report["before_fix"][name]
            assert b["pos_rel_l2"] > 0.90, f"{name}: expected BEFORE pos_emb rel_L2 > 90%, got {b['pos_rel_l2']}"
            assert b["vis_rel_l2"] > 0.50, f"{name}: expected BEFORE 50L-ViT rel_L2 > 50%, got {b['vis_rel_l2']}"

    print("\nALL LIVE GPU PARITY ASSERTIONS PASSED!")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Muse-Glimmer-1.5 vLLM <-> HF ViT & full-model parity test")
    parser.add_argument("--gpu-parity", action="store_true", help="Run live GPU parity test on real Muse-Glimmer-1.5-30B")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--json-out", default="")
    parser.add_argument("--_hf-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_vllm-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--hf-out", default="", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args._hf_worker:
        _hf_worker_main(args.model_path, args.hf_out)
        return
    if args._vllm_worker:
        _vllm_worker_main(args.model_path, args.hf_out, args.json_out)
        return

    # Always run CPU import-order & double-wrap immunity tests
    test_sitecustomize_copies_in_sync()
    test_vllm_forward_import_order_double_wrap_immunity()
    test_vllm_reverse_import_order_double_wrap_immunity()
    test_hf_forward_and_reverse_import_order_double_wrap_immunity()
    print("ALL CPU IMPORT-ORDER & DOUBLE-WRAP IMMUNITY TESTS PASSED!")

    if args.gpu_parity:
        report = run_gpu_parity(model_path=args.model_path)
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
