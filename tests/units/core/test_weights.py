"""core.state.weights: declaration reconciliation, rollback refill, and refit source preservation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import safetensors.torch
import torch

from core.contracts.model import WeightDecl
from core.state.weights.unit import Refit, WeightStore
from platforms.torch_eager import TorchEagerPlatform


def _save_ckpt(path: Path, tensors: dict[str, torch.Tensor]) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    safetensors.torch.save_file(tensors, str(path / "model.safetensors"))
    return path


def _copy_all(it: Any, params: Any) -> set[str]:
    loaded: set[str] = set()
    for name, tensor in it:
        if name in params:
            params[name].copy_(tensor)
            loaded.add(name)
    return loaded


def test_declare_drops_removed_weights_and_supports_in_place_fusion(tmp_path: Path) -> None:
    w1, w2 = torch.ones(4, 4), torch.full((4, 4), 2.0)
    ckpt = _save_ckpt(tmp_path / "ckpt", {"w1": w1, "w2": w2})
    store = WeightStore(TorchEagerPlatform(cuda=False), str(ckpt), 0)
    d1, d2, d12 = WeightDecl("w1", (4, 4), "f32"), WeightDecl("w2", (4, 4), "f32"), WeightDecl("w12", (8, 4), "f32")

    unreg1 = store.register(_copy_all)
    store.declare([d1, d2])
    store.load()
    unreg1()
    assert store.generation == 0 and set(store.decls) == {"w1", "w2"}

    def load_fused(it: Any, params: Any) -> set[str]:
        raw = dict(it)
        params["w12"].copy_(torch.cat([raw["w1"], raw["w2"]], dim=0))
        return {"w12"}

    unreg2 = store.register(load_fused)
    store.declare([d12])
    store.load()
    unreg2()
    assert store.generation == 1 and set(store.decls) == {"w12"} and set(store.buffers_) == {"w12"}
    assert torch.equal(store.tensors["w12"], torch.cat([w1, w2], dim=0))


def test_partial_write_failure_and_refit_source_survive_rollback(tmp_path: Path) -> None:
    ckpt = _save_ckpt(tmp_path / "v2", {"w1": torch.ones(4) * 10, "w2": torch.ones(4) * 20})
    store = WeightStore(TorchEagerPlatform(cuda=False), "", 1234)
    d1, d2 = WeightDecl("w1", (4,), "f32"), WeightDecl("w2", (4,), "f32")
    unreg = store.register(_copy_all)
    store.declare([d1, d2])
    store.load()

    refit = Refit(store)
    refit.prepare({"path": str(ckpt)})
    refit.execute({})
    refit.commit()
    unreg()

    def corrupting_loader(it: Any, params: Any) -> set[str]:
        _ = list(it)
        params["w1"].fill_(-1.0)
        return {"w1", "w2"}

    unreg_bad = store.register(corrupting_loader)
    store.declare([d1, d2, WeightDecl("w_missing", (4,), "f32")])
    with pytest.raises(RuntimeError, match="no weights for"):
        store.load()
    unreg_bad()

    unreg_rb = store.register(_copy_all)
    store.declare([d1, d2])
    store.load()
    unreg_rb()
    assert set(store.decls) == {"w1", "w2"} and store.loaded_from == str(ckpt)
    assert torch.all(store.tensors["w1"] == 10.0) and torch.all(store.tensors["w2"] == 20.0)
    store.free()
