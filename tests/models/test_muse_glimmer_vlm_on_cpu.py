# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CPU unit tests for Muse-Glimmer (1.0 & 1.5) VLM FSDP/Ulysses/fused-head/vLLM patches."""

from importlib import import_module

import torch
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerForConditionalGeneration

from verl.workers.engine.fsdp.models.vlm import VLM_MODEL_SPECS, _run_dummy_visual_muse_glimmer, patch_vlm_model
from verl.workers.engine.fused_lm_head import resolve_effective_lce_params, resolve_hf_lm_head_postprocess


def _build_tiny_muse_glimmer(*, use_ij_pos_encoding: bool = True) -> MuseGlimmerForConditionalGeneration:
    torch.manual_seed(0)
    cfg = MuseGlimmerConfig(
        image_token_id=99,
        video_token_id=98,
        out_hidden_size=128,  # vision hidden_size (32) * merge_size^2 (4)
        projector_hidden_size=64,
        projector_hidden_act="gelu",
        text_config={
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "vocab_size": 200,
            "layer_types": ["sliding_attention", "full_attention"],
            "layer_rope_theta": [500000.0, 0],
            "sliding_window": 32,
            "output_multiplier": 0.19611613513818404,
            "final_logit_softcapping": 20.0,
            "qk_scale_factor": 3.87,
            "tie_word_embeddings": False,
            "pad_token_id": 0,
        },
        vision_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "layer_types": ["window_attention", "full_attention"],
            "patch_size": 4,
            "patch_temporal": 2,
            "merge_size": 2,
            "pos_emb_height": 8,
            "pos_emb_width": 8,
            "max_position_embeddings": 64,
            "use_ij_pos_encoding": use_ij_pos_encoding,
        },
    )
    return MuseGlimmerForConditionalGeneration(cfg)


def test_muse_glimmer_vlm_mixed_batch_dummy_visual_and_kwarg_isolation():
    spec = VLM_MODEL_SPECS["muse_glimmer"]
    hf_mod = import_module(spec.module_path)
    base_cls = getattr(hf_mod, spec.base_model_cls)
    embedder_cls = getattr(hf_mod, "MuseGlimmerVisionPatchEmbedder")

    orig_forward = base_cls.forward
    orig_get_img = base_cls.get_image_features
    orig_get_vid = base_cls.get_video_features
    orig_emb_fwd = embedder_cls.forward

    try:
        model = _build_tiny_muse_glimmer(use_ij_pos_encoding=False).eval()
        vc = model.config.vision_config
        patch_dim = vc.patch_temporal * 3 * vc.patch_size**2
        # 4x4 patches with merge_size=2 -> 4 image tokens (id=99)
        input_ids_img = torch.tensor([[1, 2, 99, 99, 99, 99, 3, 4]], dtype=torch.long)
        input_ids_txt = torch.tensor([[1, 2, 5, 6, 7, 8, 3, 4]], dtype=torch.long)
        pos_ids = torch.arange(8, dtype=torch.long).unsqueeze(0)
        pixel_values = torch.randn(16, patch_dim)
        image_grid_thw = torch.tensor([[1, 4, 4]], dtype=torch.long)

        with torch.no_grad():
            ref_img = model(
                input_ids=input_ids_img,
                position_ids=pos_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
            ).logits
            ref_txt = model(input_ids=input_ids_txt, position_ids=pos_ids).logits

        patch_vlm_model("muse_glimmer", ulysses_sp_size=1)

        order_img: list[str] = []
        order_txt: list[str] = []
        vision_seen_kwargs: list[set[str]] = []

        def _rec_vis(_m, _a, kw):
            order_img.append("vision")
            vision_seen_kwargs.append(set(kw.keys()))

        h1 = model.model.get_input_embeddings().register_forward_pre_hook(lambda *_: order_img.append("embed"))
        h2 = model.model.vision_tower.register_forward_pre_hook(_rec_vis, with_kwargs=True)
        h3 = model.model.language_model.register_forward_pre_hook(lambda *_: order_img.append("lm"))

        with torch.no_grad():
            patched_img = model(
                input_ids=input_ids_img,
                position_ids=pos_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                cu_seqlens=torch.tensor([0, 8], dtype=torch.int32),
                max_seqlen=8,
            ).logits
        h1.remove()
        h2.remove()
        h3.remove()

        assert torch.allclose(patched_img, ref_img, atol=1e-5)
        assert order_img == ["embed", "vision", "lm"]
        assert vision_seen_kwargs and "cu_seqlens" not in vision_seen_kwargs[0]
        assert "max_seqlen" not in vision_seen_kwargs[0]

        h1 = model.model.get_input_embeddings().register_forward_pre_hook(lambda *_: order_txt.append("embed"))
        h2 = model.model.vision_tower.register_forward_pre_hook(lambda *_: order_txt.append("vision"))
        h3 = model.model.language_model.register_forward_pre_hook(lambda *_: order_txt.append("lm"))
        with torch.no_grad():
            patched_txt = model(input_ids=input_ids_txt, position_ids=pos_ids).logits
        h1.remove()
        h2.remove()
        h3.remove()

        # Pure-text microbatch executes embed -> vision (dummy) -> lm with zero numerical drift.
        assert order_txt == ["embed", "vision", "lm"]
        assert torch.allclose(patched_txt, ref_txt, atol=1e-5)

        # Verify dummy visual forward propagates zero-weighted grad graph cleanly.
        model.train()
        dummy_embeds = torch.randn(1, 4, model.config.text_config.hidden_size, requires_grad=True)
        out = _run_dummy_visual_muse_glimmer(model.model, dummy_embeds)
        out.sum().backward()
        assert model.model.vision_projection.weight.grad is not None
        assert torch.all(model.model.vision_projection.weight.grad == 0)
    finally:
        base_cls.forward = orig_forward
        base_cls.get_image_features = orig_get_img
        base_cls.get_video_features = orig_get_vid
        embedder_cls.forward = orig_emb_fwd


def test_muse_glimmer_1_5_use_ij_pos_encoding_matches_vllm():
    """Verify HF patched patch_embedder and vLLM patched _get_pos_emb_layout agree on non-square grids."""
    spec = VLM_MODEL_SPECS["muse_glimmer"]
    hf_mod = import_module(spec.module_path)
    base_cls = getattr(hf_mod, spec.base_model_cls)
    embedder_cls = getattr(hf_mod, "MuseGlimmerVisionPatchEmbedder")

    orig_forward = base_cls.forward
    orig_get_img = base_cls.get_image_features
    orig_get_vid = base_cls.get_video_features
    orig_emb_fwd = embedder_cls.forward

    try:
        model_v10 = _build_tiny_muse_glimmer(use_ij_pos_encoding=False).eval()
        model_v15 = _build_tiny_muse_glimmer(use_ij_pos_encoding=True).eval()
        model_v15.load_state_dict(model_v10.state_dict())

        # Non-square grid (H=4, W=6 -> 24 patches) differentiates xy vs ij pos encoding!
        patch_dim = model_v15.config.vision_config.patch_temporal * 3 * model_v15.config.vision_config.patch_size**2
        zeros_px = torch.zeros(24, patch_dim)
        grid_thw = torch.tensor([[1, 4, 6]], dtype=torch.long)

        patch_vlm_model("muse_glimmer", ulysses_sp_size=1)

        with torch.no_grad():
            pos_v10 = model_v10.model.vision_tower.patch_embedder(zeros_px, grid_thw=grid_thw)
            pos_v15 = model_v15.model.vision_tower.patch_embedder(zeros_px, grid_thw=grid_thw)

        assert not torch.allclose(pos_v10, pos_v15, atol=1e-4), "Non-square (4, 6) grid must differ between xy and ij"

        # Compare against vLLM patched _get_pos_emb_layout for both v1.0 and v1.5!
        from verl.workers.rollout.vllm.patch.model_patch import patch_vllm_muse_glimmer_ij_pos_encoding
        from vllm.model_executor.models.muse_glimmer import MuseGlimmerVisionEncoder

        patch_vllm_muse_glimmer_ij_pos_encoding()
        table = model_v15.model.vision_tower.patch_embedder.position_embedding_table.weight.detach()

        class _DummyEnc:
            pos_emb_height = 8
            pos_emb_width = 8

        for flag, expected in [(False, pos_v10), (True, pos_v15)]:
            enc = _DummyEnc()
            enc.use_ij_pos_encoding = flag
            indices, weights = MuseGlimmerVisionEncoder._get_pos_emb_layout(enc, 4, 6)
            vllm_pos = (table[torch.as_tensor(indices)] * torch.as_tensor(weights)[..., None]).sum(0)
            assert torch.allclose(vllm_pos, expected, atol=1e-5), f"HF vs vLLM pos_emb mismatch for use_ij={flag}"
    finally:
        base_cls.forward = orig_forward
        base_cls.get_image_features = orig_get_img
        base_cls.get_video_features = orig_get_vid
        embedder_cls.forward = orig_emb_fwd


def test_muse_glimmer_fused_lm_head_postprocess_exact_parity():
    """Verify resolve_hf_lm_head_postprocess folds output_multiplier + final_logit_softcapping exactly."""
    model = _build_tiny_muse_glimmer(use_ij_pos_encoding=True).eval()
    spec = resolve_hf_lm_head_postprocess(model)
    assert abs(spec.pre_logit_scale - 0.19611613513818404) < 1e-12
    assert abs(spec.softcap - 20.0) < 1e-12

    temp = 1.0
    eff_temp, eff_softcap = resolve_effective_lce_params(temp, spec)
    hidden = torch.randn(2, 5, model.config.text_config.hidden_size)
    raw = model.lm_head(hidden)

    # Eager MuseGlimmer formula: cap * tanh((raw * mult) / cap) / temp
    eager = 20.0 * torch.tanh((raw * 0.19611613513818404) / 20.0) / temp
    # Folded LCE formula: eff_softcap * tanh(raw / eff_softcap) / eff_temp
    folded = eff_softcap * torch.tanh(raw / eff_softcap) / eff_temp
    assert torch.allclose(eager, folded, atol=1e-6)
