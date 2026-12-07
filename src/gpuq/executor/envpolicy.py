"""Environment policy for jobs (PLAN section 2.2 / 12.2).

* ``capture_env`` is what the CLI sends at submit time: everything except GPU-selection
  variables and gpuq's own ``GPUQ_*`` variables.
* ``build_launch_env`` is applied at launch: GPU-selection variables are stripped again
  (defence in depth) and the forced variables are set.

Env *values* are never logged here; use ``mask_env`` for any output.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from gpuq.contracts.jobdir import JOB_ID_ENV
from gpuq.contracts.secrets import is_secret_name, mask_env
from gpuq.executor.shim import GPU_SELECTION_VARS

__all__ = [
    "GPU_SELECTION_VARS",
    "build_launch_env",
    "capture_env",
    "is_secret_name",
    "mask_env",
]

GPUQ_PREFIX = "GPUQ_"


def capture_env(environ: Mapping[str, str]) -> dict[str, str]:
    """Env to store with a submitted job: drop GPU selection vars and ``GPUQ_*``."""
    return {
        k: v
        for k, v in environ.items()
        if k not in GPU_SELECTION_VARS and not k.startswith(GPUQ_PREFIX)
    }


def build_launch_env(
    captured: Mapping[str, str], job_id: int, gpu_indices: Sequence[int]
) -> dict[str, str]:
    """Final job environment (the shim enforces the same forced variables again)."""
    env = {k: v for k, v in captured.items() if k not in GPU_SELECTION_VARS}
    env[JOB_ID_ENV] = str(job_id)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(int(i)) for i in gpu_indices)
    env["PYTHONUNBUFFERED"] = "1"
    return env
