"""Lightweight import-hook patch for Muse-Glimmer 1.5 `use_ij_pos_encoding` in vLLM / Transformers.

Zero overhead unless `vllm.model_executor.models.muse_glimmer` or
`transformers.models.muse_glimmer.modeling_muse_glimmer` is actually imported.
No-op if the installed version already implements `use_ij_pos_encoding`.
"""
from __future__ import annotations

import importlib.abc
import importlib.util
import inspect
import sys
from functools import wraps


def _patch_vllm_muse_glimmer(mod) -> None:
    enc_cls = getattr(mod, "MuseGlimmerVisionEncoder", None)
    if enc_cls is None:
        return
    orig_layout = getattr(enc_cls, "_get_pos_emb_layout", None)
    orig_init = getattr(enc_cls, "__init__", None)
    if (
        orig_layout is None
        or orig_init is None
        or getattr(orig_layout, "_muse15_ij_patched", False)
        or getattr(orig_layout, "_verl_ij_pos_patched", False)
    ):
        return
    try:
        if "use_ij_pos_encoding" in inspect.getsource(orig_layout):
            return
    except (OSError, TypeError):
        pass

    @wraps(orig_init)
    def patched_init(self, config, *args, **kwargs):
        orig_init(self, config, *args, **kwargs)
        vision_cfg = getattr(config, "vision_config", config)
        self.use_ij_pos_encoding = bool(getattr(vision_cfg, "use_ij_pos_encoding", False))

    @wraps(orig_layout)
    def patched_layout(self, grid_height: int, grid_width: int):
        if getattr(self, "use_ij_pos_encoding", False):
            return orig_layout(self, grid_width, grid_height)
        return orig_layout(self, grid_height, grid_width)

    patched_layout._muse15_ij_patched = True
    patched_layout._verl_ij_pos_patched = True
    enc_cls.__init__ = patched_init
    enc_cls._get_pos_emb_layout = patched_layout


def _patch_hf_muse_glimmer(mod) -> None:
    emb_cls = getattr(mod, "MuseGlimmerVisionPatchEmbedder", None)
    if emb_cls is None:
        return
    orig_fwd = getattr(emb_cls, "forward", None)
    if orig_fwd is None or getattr(orig_fwd, "_muse15_ij_patched", False) or getattr(orig_fwd, "_verl_ij_pos_patched", False):
        return
    try:
        if "use_ij_pos_encoding" in inspect.getsource(orig_fwd):
            return
    except (OSError, TypeError):
        pass

    @wraps(orig_fwd)
    def patched_fwd(self, pixel_values, grid_thw=None, **kwargs):
        if getattr(self.config, "use_ij_pos_encoding", False) and grid_thw is not None:
            return orig_fwd(self, pixel_values, grid_thw=grid_thw[:, [0, 2, 1]], **kwargs)
        return orig_fwd(self, pixel_values, grid_thw=grid_thw, **kwargs)

    patched_fwd._muse15_ij_patched = True
    patched_fwd._verl_ij_pos_patched = True
    emb_cls.forward = patched_fwd


_TARGETS = {
    "vllm.model_executor.models.muse_glimmer": _patch_vllm_muse_glimmer,
    "transformers.models.muse_glimmer.modeling_muse_glimmer": _patch_hf_muse_glimmer,
}


class _Muse15PatchFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname not in _TARGETS:
            return None
        # Temporarily remove self to find the real spec cleanly.
        try:
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec(fullname)
        finally:
            if self not in sys.meta_path:
                sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return None
        orig_loader = spec.loader
        patch_fn = _TARGETS[fullname]

        class _PatchingLoader(importlib.abc.Loader):
            def create_module(self, s):
                return orig_loader.create_module(s) if hasattr(orig_loader, "create_module") else None

            def exec_module(self, module):
                orig_loader.exec_module(module)
                patch_fn(module)

        spec.loader = _PatchingLoader()
        return spec


if not any(isinstance(f, _Muse15PatchFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _Muse15PatchFinder())
for _name, _fn in _TARGETS.items():
    if _name in sys.modules:
        _fn(sys.modules[_name])
