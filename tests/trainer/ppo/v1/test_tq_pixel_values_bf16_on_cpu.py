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
"""CPU unit tests and TransferQueue serialization benchmark for pixel_values bf16 casting."""

from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

import verl.trainer.ppo.v1.agent_loop_tq as agent_loop_tq
from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopOutput, AgentLoopWorker
from verl.trainer.ppo.v1.agent_loop_tq import (
    TQ_PIXEL_VALUES_DTYPE_ENV,
    AgentLoopWorkerTQ,
    cast_multi_modal_pixel_values,
    parse_tq_pixel_values_dtype,
    resolve_tq_pixel_values_dtype,
)
from verl.utils.tensor.model import extract_multi_modal_inputs
from verl.workers.config.rollout import AgentLoopConfig

_WorkerTQ = AgentLoopWorkerTQ.__ray_metadata__.modified_class


class _DummyMMWorker:
    _compute_position_ids = AgentLoopWorker._compute_position_ids
    _compute_score = AgentLoopWorker._compute_score
    _compute_teacher_logprobs = AgentLoopWorker._compute_teacher_logprobs
    distillation_enabled = False

    def __init__(self, mm_inputs: dict, rollout_config=None):
        self._mm_inputs = mm_inputs
        self.rollout_config = rollout_config if rollout_config is not None else OmegaConf.create({"topk_log_probs": 0})
        self.processor = None
        self.reward_loop_worker_handles = None

    def _compute_multi_modal_inputs(self, output, input_ids):
        return {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in self._mm_inputs.items()}


def _sample_mm_inputs(num_patches: int = 1024, patch_dim: int = 1536, with_video: bool = True) -> dict:
    mmi = {
        "pixel_values": torch.randn((num_patches, patch_dim), dtype=torch.float32),
        "image_grid_thw": torch.tensor([[1, 32, 32]], dtype=torch.int64),
        "images_seqlens": torch.tensor([num_patches], dtype=torch.int64),
    }
    if with_video:
        mmi["pixel_values_videos"] = torch.randn((256, patch_dim), dtype=torch.float32)
        mmi["video_grid_thw"] = torch.tensor([[1, 16, 16]], dtype=torch.int64)
    return mmi


def _sample_output(prompt_len: int = 16, resp_len: int = 8) -> AgentLoopOutput:
    return AgentLoopOutput(
        prompt_ids=list(range(100, 100 + prompt_len)),
        response_ids=list(range(200, 200 + resp_len)),
        response_mask=[1] * resp_len,
        num_turns=2,
        metrics=AgentLoopMetrics(),
        extra_fields={},
    )


async def _run_postprocess(monkeypatch, worker: _DummyMMWorker, output: AgentLoopOutput) -> TensorDict:
    captured = {}

    async def fake_async_kv_batch_put(*, keys, fields, tags, partition_id):
        captured["keys"] = keys
        captured["fields"] = fields
        captured["tags"] = tags
        captured["partition_id"] = partition_id

    monkeypatch.setattr(agent_loop_tq.tq, "async_kv_batch_put", fake_async_kv_batch_put)
    await _WorkerTQ._agent_loop_postprocess(
        worker,
        output,
        validate=False,
        uid="u0",
        session_id=0,
        global_steps=1,
        raw_prompt=[{"role": "user", "content": "hi"}],
    )
    return captured["fields"]


def test_parse_and_resolve_tq_pixel_values_dtype(monkeypatch):
    monkeypatch.delenv(TQ_PIXEL_VALUES_DTYPE_ENV, raising=False)

    assert AgentLoopConfig().tq_pixel_values_dtype == "bfloat16"
    assert parse_tq_pixel_values_dtype("bfloat16") is torch.bfloat16
    assert parse_tq_pixel_values_dtype("bf16") is torch.bfloat16
    assert parse_tq_pixel_values_dtype("torch.bfloat16") is torch.bfloat16
    assert parse_tq_pixel_values_dtype("float16") is torch.float16
    assert parse_tq_pixel_values_dtype("fp32") is torch.float32
    assert parse_tq_pixel_values_dtype("keep") is None
    assert parse_tq_pixel_values_dtype("none") is None
    assert parse_tq_pixel_values_dtype(None) is None
    assert parse_tq_pixel_values_dtype(torch.bfloat16) is torch.bfloat16

    with pytest.raises(ValueError, match="Unsupported tq_pixel_values_dtype"):
        parse_tq_pixel_values_dtype("int8")
    with pytest.raises(ValueError, match="floating-point"):
        parse_tq_pixel_values_dtype(torch.int64)

    # Default resolves to bfloat16 when neither env nor config overrides it.
    assert resolve_tq_pixel_values_dtype(None) is torch.bfloat16
    assert resolve_tq_pixel_values_dtype(OmegaConf.create({"topk_log_probs": 0})) is torch.bfloat16

    # Config toggle works.
    cfg_fp32 = OmegaConf.create({"agent": {"tq_pixel_values_dtype": "float32"}})
    cfg_keep = OmegaConf.create({"agent": {"tq_pixel_values_dtype": None}})
    assert resolve_tq_pixel_values_dtype(cfg_fp32) is torch.float32
    assert resolve_tq_pixel_values_dtype(cfg_keep) is None

    # Environment variable takes precedence over config.
    monkeypatch.setenv(TQ_PIXEL_VALUES_DTYPE_ENV, "bfloat16")
    assert resolve_tq_pixel_values_dtype(cfg_fp32) is torch.bfloat16
    monkeypatch.setenv(TQ_PIXEL_VALUES_DTYPE_ENV, "keep")
    assert resolve_tq_pixel_values_dtype(OmegaConf.create({"agent": {"tq_pixel_values_dtype": "bfloat16"}})) is None


def test_rollout_yaml_exposes_tq_pixel_values_dtype():
    cfg = OmegaConf.load("verl/trainer/config/rollout/rollout.yaml")
    assert cfg.agent.tq_pixel_values_dtype == "bfloat16"


def test_cast_multi_modal_pixel_values_preserves_non_pixel_tensors():
    mmi = _sample_mm_inputs(num_patches=128, patch_dim=64, with_video=True)
    mmi["int_pixels"] = torch.zeros((4, 4), dtype=torch.int32)

    casted = cast_multi_modal_pixel_values(mmi, torch.bfloat16)
    assert casted["pixel_values"].dtype == torch.bfloat16
    assert casted["pixel_values_videos"].dtype == torch.bfloat16
    assert casted["image_grid_thw"].dtype == torch.int64
    assert casted["video_grid_thw"].dtype == torch.int64
    assert casted["images_seqlens"].dtype == torch.int64
    assert casted["int_pixels"].dtype == torch.int32
    # Input dict must not be mutated in place.
    assert mmi["pixel_values"].dtype == torch.float32

    # None target leaves tensors untouched.
    untouched = cast_multi_modal_pixel_values(mmi, None)
    assert untouched["pixel_values"].dtype == torch.float32


@pytest.mark.asyncio
async def test_agent_loop_tq_postprocess_casts_pixel_values_to_bf16_by_default(monkeypatch):
    monkeypatch.delenv(TQ_PIXEL_VALUES_DTYPE_ENV, raising=False)
    worker = _DummyMMWorker(_sample_mm_inputs(num_patches=256, patch_dim=64, with_video=True))

    fields = await _run_postprocess(monkeypatch, worker, _sample_output())
    stored_mmi = fields["multi_modal_inputs"][0]

    assert stored_mmi["pixel_values"].dtype == torch.bfloat16
    assert stored_mmi["pixel_values_videos"].dtype == torch.bfloat16
    assert stored_mmi["image_grid_thw"].dtype == torch.int64
    assert stored_mmi["images_seqlens"].dtype == torch.int64


@pytest.mark.asyncio
async def test_agent_loop_tq_postprocess_respects_config_and_env_toggle(monkeypatch):
    monkeypatch.delenv(TQ_PIXEL_VALUES_DTYPE_ENV, raising=False)
    mmi = _sample_mm_inputs(num_patches=64, patch_dim=32, with_video=False)

    cfg_fp32 = OmegaConf.create({"topk_log_probs": 0, "agent": {"tq_pixel_values_dtype": "float32"}})
    fields_fp32 = await _run_postprocess(monkeypatch, _DummyMMWorker(mmi, cfg_fp32), _sample_output())
    assert fields_fp32["multi_modal_inputs"][0]["pixel_values"].dtype == torch.float32

    monkeypatch.setenv(TQ_PIXEL_VALUES_DTYPE_ENV, "bf16")
    fields_env_bf16 = await _run_postprocess(monkeypatch, _DummyMMWorker(mmi, cfg_fp32), _sample_output())
    assert fields_env_bf16["multi_modal_inputs"][0]["pixel_values"].dtype == torch.bfloat16


def test_extract_multi_modal_inputs_and_sp_collator_accept_bf16():
    mmi0 = cast_multi_modal_pixel_values(_sample_mm_inputs(num_patches=1024, patch_dim=64, with_video=False), torch.bfloat16)
    mmi1 = cast_multi_modal_pixel_values(_sample_mm_inputs(num_patches=512, patch_dim=64, with_video=False), torch.bfloat16)

    merged = extract_multi_modal_inputs([mmi0, mmi1])
    assert merged["pixel_values"].shape == (1536, 64)
    assert merged["pixel_values"].dtype == torch.bfloat16
    assert merged["image_grid_thw"].shape == (2, 3)

    # Test OmniSequenceShardCollator sp_padding + sp_slice with sp_size=2 without distributed init.
    from verl.workers.engine.veomni.transformer_impl import OmniSequenceShardCollator

    collator = object.__new__(OmniSequenceShardCollator)
    collator.sp_slice_features = {"input_ids": -1, "pixel_values": 0}
    collator.padding_features = {"pixel_values": 0}
    collator.padding_scale = {"pixel_values": 4}
    collator.sp_size = 2
    collator.sp_rank = 1

    # Deliberately choose a patch count not divisible by sp_size * pad_scale = 8 to exercise padding.
    batch = {
        "input_ids": torch.arange(16, dtype=torch.int64).unsqueeze(0),
        "pixel_values": torch.randn((1026, 64), dtype=torch.bfloat16),
    }
    collated = collator(batch)
    assert collated["pixel_values"].dtype == torch.bfloat16
    # 1026 padded to multiple of 8 -> 1032, split across sp_size=2 -> 516 local rows.
    assert collated["pixel_values"].shape == (516, 64)
    assert collated["input_ids"].shape == (1, 8)


def test_transfer_queue_wire_serialization_bf16_roundtrip_and_mb_savings():
    """Measure exact TransferQueue ZMQMessage serialized_mb savings on a realistic Qwen4 episode."""
    from transfer_queue.utils.zmq_utils import ZMQMessage, ZMQRequestType

    from verl.utils.tensor.tensordict_utils import list_of_dict_to_tensordict

    def _frame_nbytes(frame) -> int:
        if isinstance(frame, (bytes, bytearray)):
            return len(frame)
        return memoryview(frame).nbytes

    # Realistic 56-image 512x512 Qwen4 episode: 56 * 1024 = 57,344 patches x 1,536 patch_dim
    # (~336 MiB in fp32 -> ~168 MiB in bf16) plus 60k-token trajectory with topk=64.
    num_patches = 56 * 1024
    patch_dim = 1536
    seq_len = 60_000
    topk = 64

    pv_fp32 = torch.randn((num_patches, patch_dim), dtype=torch.float32)
    pv_bf16 = pv_fp32.to(torch.bfloat16)

    def _build_storage_data(pixel_values: torch.Tensor) -> dict[str, list]:
        td = list_of_dict_to_tensordict(
            [
                {
                    "input_ids": torch.zeros((seq_len,), dtype=torch.int64),
                    "position_ids": torch.zeros((4, seq_len), dtype=torch.int64),
                    "response_mask": torch.ones((seq_len,), dtype=torch.int64),
                    "rollout_log_probs": torch.zeros((seq_len,), dtype=torch.float32),
                    "rollout_topk_ids": torch.zeros((seq_len, topk), dtype=torch.int32),
                    "rollout_topk_log_probs": torch.zeros((seq_len, topk), dtype=torch.float32),
                    "multi_modal_inputs": {
                        "pixel_values": pixel_values,
                        "image_grid_thw": torch.tensor([[1, 32, 32]] * 56, dtype=torch.int64),
                        "images_seqlens": torch.full((56,), 1024, dtype=torch.int64),
                    },
                }
            ]
        )
        # Mirror SimpleStorageManager._put_to_single_storage_unit: unpack per-field values
        # into a plain dict[str, list] sent inside ZMQMessage(PUT_DATA).
        return {k: [td[k][0]] for k in td.keys()}

    def _serialize_mb(storage_data: dict[str, list]) -> tuple[float, dict[str, list]]:
        msg = ZMQMessage.create(
            request_type=ZMQRequestType.PUT_DATA,
            sender_id="test_worker",
            receiver_id="test_storage_unit",
            body={"global_indexes": [0], "data": storage_data, "data_parser": None},
        )
        frames = msg.serialize()
        total_bytes = sum(_frame_nbytes(f) for f in frames)
        decoded = ZMQMessage.deserialize(frames).body["data"]
        return total_bytes / (2**20), decoded

    fp32_mb, _ = _serialize_mb(_build_storage_data(pv_fp32))
    bf16_mb, decoded_bf16 = _serialize_mb(_build_storage_data(pv_bf16))

    saved_mb = fp32_mb - bf16_mb
    expected_pv_saved_mb = (pv_fp32.numel() * (4 - 2)) / (2**20)

    # Exact bit-for-bit bf16 roundtrip through TransferQueue Msgpack zero-copy frames.
    rt_mmi = decoded_bf16["multi_modal_inputs"][0]
    rt_pv = rt_mmi["pixel_values"]
    assert rt_pv.dtype == torch.bfloat16
    assert rt_pv.shape == pv_bf16.shape
    assert torch.equal(rt_pv, pv_bf16)

    # Verify exact ~168 MiB (50% of pixel_values) reduction in serialized TransferQueue payload.
    assert saved_mb == pytest.approx(expected_pv_saved_mb, abs=0.5)
    assert fp32_mb > 350.0
    assert bf16_mb < fp32_mb - 165.0
    print(
        f"\n[TQ pixel_values benchmark] 56x(512x512) + 60k tok (topk=64): "
        f"fp32={fp32_mb:.2f} MiB -> bf16={bf16_mb:.2f} MiB "
        f"(saved={saved_mb:.2f} MiB, {100.0 * saved_mb / fp32_mb:.1f}% total payload reduction)"
    )


def test_qwen4_vision_patch_embed_bf16_zero_diff():
    """Verify Qwen4ExpVisionPatchEmbed produces bit-identical output for fp32 vs bf16 pixel_values."""
    veomni_mod = pytest.importorskip("veomni.models.transformers.qwen4_exp.modeling_qwen4_exp")
    Qwen4ExpVisionPatchEmbed = veomni_mod.Qwen4ExpVisionPatchEmbed

    vision_cfg = SimpleNamespace(
        patch_size=16,
        temporal_patch_size=2,
        in_channels=3,
        hidden_size=1152,
    )
    patch_embed = Qwen4ExpVisionPatchEmbed(vision_cfg).to(torch.bfloat16)
    pv_fp32 = torch.randn((512, 3 * 2 * 16 * 16), dtype=torch.float32)
    pv_bf16 = pv_fp32.to(torch.bfloat16)

    with torch.no_grad():
        out_fp32_in = patch_embed(pv_fp32)
        out_bf16_in = patch_embed(pv_bf16)

    assert out_bf16_in.dtype == torch.bfloat16
    assert torch.equal(out_fp32_in, out_bf16_in)
