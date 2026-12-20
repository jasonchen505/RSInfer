"""``deploy/rsinfer.py`` worker ``OMP_NUM_THREADS`` default."""

from __future__ import annotations

import types
from typing import Any

import pytest

from deploy.rsinfer import worker_env


def _recipe(**attrs: Any) -> types.ModuleType:
    mod = types.ModuleType("dummy_recipe")
    for key, value in attrs.items():
        setattr(mod, key, value)
    return mod


@pytest.mark.parametrize(
    ("cuda", "recipe_env", "caller_omp", "expected"),
    [
        (True, {"CUDA_SCALE_LAUNCH_QUEUES": "4x"}, None, {"CUDA_SCALE_LAUNCH_QUEUES": "4x", "OMP_NUM_THREADS": "1"}),
        (True, {"CUDA_SCALE_LAUNCH_QUEUES": "4x"}, "", {"CUDA_SCALE_LAUNCH_QUEUES": "4x", "OMP_NUM_THREADS": "1"}),
        (True, {"CUDA_SCALE_LAUNCH_QUEUES": "4x"}, "4", {"CUDA_SCALE_LAUNCH_QUEUES": "4x"}),
        (True, {"OMP_NUM_THREADS": "2"}, None, {"OMP_NUM_THREADS": "2"}),
        (True, {"OMP_NUM_THREADS": "2"}, "6", {}),
        (False, {"CUDA_SCALE_LAUNCH_QUEUES": "4x"}, None, {}),
    ],
)
def test_worker_env_defaults_omp_on_cuda_and_respects_overrides(
    monkeypatch: pytest.MonkeyPatch,
    cuda: bool,
    recipe_env: dict[str, str],
    caller_omp: str | None,
    expected: dict[str, str],
) -> None:
    if caller_omp is None:
        monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    else:
        monkeypatch.setenv("OMP_NUM_THREADS", caller_omp)
    assert worker_env(_recipe(WORKER_ENV=recipe_env), cuda) == expected
