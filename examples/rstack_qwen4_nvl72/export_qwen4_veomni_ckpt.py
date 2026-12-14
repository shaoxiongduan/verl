#!/usr/bin/env python3
"""Export a VeOmni Qwen4-35B-A3B (qwen4_moe / qwen4_exp) sharded checkpoint to HF safetensors.

Subclasses verl's VeOmniModelMerger to:
1. Keep fused MoE expert tensors (`mlp.experts.gate_up_proj`, `mlp.experts.down_proj`)
   unchanged so they match the base Qwen4-35B-A3B safetensors layout 1:1.
2. Support 2-D DTensor meshes such as `('ple_fsdp', 'ple')` with `(Shard(dim=1), Shard(dim=0))`.
Every exported tensor's name, shape, and dtype are asserted against `--base_model_path`,
and unexported base tensors (e.g. `mtp.*`) are carried over intact.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from typing import Generator, Iterable

import torch
from torch.distributed.tensor import DTensor, Replicate, Shard

from verl.model_merger.base_model_merger import ModelMergerConfig
from verl.model_merger.veomni_model_merger import VeOmniModelMerger
from verl.utils.tensor.model import convert_weight_keys


class Qwen4VeOmniModelMerger(VeOmniModelMerger):
    def _merge_dtensor(self, key: str, shards: list[DTensor]) -> torch.Tensor:
        mesh = shards[0].device_mesh
        if mesh.ndim == 1:
            return super()._merge_dtensor(key, shards)
        if mesh.ndim != 2:
            raise NotImplementedError(f"{key}: unsupported {mesh.ndim}-D mesh {mesh.mesh_dim_names}")
        p0, p1 = shards[0].placements
        # Deduplicate by (c0, c1) mesh coordinates
        grid: dict[tuple[int, int], torch.Tensor] = {}
        for sh in shards:
            c0, c1 = sh.device_mesh.get_coordinate()
            k0 = 0 if isinstance(p0, Replicate) else int(c0)
            k1 = 0 if isinstance(p1, Replicate) else int(c1)
            if (k0, k1) not in grid:
                grid[(k0, k1)] = sh.to_local()
        rows_by_k1: dict[int, list[tuple[int, torch.Tensor]]] = defaultdict(list)
        for (k0, k1), t in grid.items():
            rows_by_k1[k1].append((k0, t))
        merged_dim0: list[tuple[int, torch.Tensor]] = []
        for k1 in sorted(rows_by_k1):
            parts = [t for _, t in sorted(rows_by_k1[k1], key=lambda x: x[0])]
            if isinstance(p0, Shard) and len(parts) > 1:
                merged_dim0.append((k1, torch.cat(parts, dim=p0.dim)))
            else:
                merged_dim0.append((k1, parts[0]))
        parts1 = [t for _, t in sorted(merged_dim0, key=lambda x: x[0])]
        if isinstance(p1, Shard) and len(parts1) > 1:
            out = torch.cat(parts1, dim=p1.dim)
        else:
            out = parts1[0]
        assert tuple(out.shape) == tuple(shards[0].shape), (
            f"{key}: 2-D merged shape {tuple(out.shape)} != expected {tuple(shards[0].shape)}"
        )
        return out

    def _iter_hf_weights(
        self, module: torch.nn.Module, tensors: Iterable[tuple[str, torch.Tensor]]
    ) -> Generator[tuple[str, torch.Tensor], None, None]:
        names = {name: name for name in module.state_dict()}
        hf_names = {name: hf_name for hf_name, name in convert_weight_keys(names, module).items()}
        for name, tensor in tensors:
            hf_name = hf_names[name]
            # Frozen PLE ngram_embedding tables are padded to a multiple of PLE world size
            # (1250304 vs base 1250028) and never updated (freeze_ple_embeddings=True);
            # skip here so _carry_over_base_tensors copies exact unpadded base weights.
            if "ngram_embedding" in hf_name:
                continue
            yield hf_name, tensor


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--local_dir", required=True)
    p.add_argument("--base_model_path", required=True)
    p.add_argument("--target_dir", required=True)
    args = p.parse_args()

    cfg = ModelMergerConfig(
        operation="merge",
        backend="veomni",
        local_dir=args.local_dir,
        hf_model_config_path=f"{args.local_dir}/huggingface",
        base_model_path=args.base_model_path,
        target_dir=args.target_dir,
    )
    merger = Qwen4VeOmniModelMerger(cfg)
    merger.merge_and_save()
    print(f"SUCCESS: exported HF checkpoint to {args.target_dir}")


if __name__ == "__main__":
    main()
