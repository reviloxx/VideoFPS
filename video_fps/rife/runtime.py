"""Safe PyTorch bootstrap for RIFE workers (never import torch in the Qt GUI)."""

from __future__ import annotations

import os
import sys
from typing import Any


_torch: Any | None = None
_functional: Any | None = None
_cuda_ok: bool = False
_device_label: str = "CPU"


def recommended_cpu_threads() -> int:
    """Leave headroom for the desktop; RIFE on CPU saturates the machine otherwise."""
    cpu = os.cpu_count() or 4
    return max(1, min(8, cpu // 2))


def configure_compute_threads(threads: int | None = None) -> int:
    """Cap BLAS/OpenMP/Torch threads before heavy imports when possible."""
    count = recommended_cpu_threads() if threads is None else max(1, int(threads))
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ.setdefault(key, str(count))
    return count


def lower_process_priority() -> None:
    """Prefer interactive desktop responsiveness over max throughput."""
    try:
        os.nice(10)
    except OSError:
        pass


def cuda_is_usable() -> bool:
    """True after ensure_torch() when a working CUDA device was probed."""
    return _cuda_ok


def describe_torch_device() -> str:
    """Human-readable compute device, e.g. 'CUDA · NVIDIA GeForce RTX 5060 Ti'."""
    return _device_label


def ensure_torch(*, threads: int | None = None) -> tuple[Any, Any]:
    """Import torch once with compile/dynamo disabled and bounded CPU threads."""
    global _torch, _functional, _cuda_ok, _device_label
    if _torch is not None and _functional is not None:
        return _torch, _functional

    thread_count = configure_compute_threads(threads)
    os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
    os.environ.setdefault("TORCH_CUDA_ALLOC_CONF", "expandable_segments:False")

    try:
        import torch
        from torch.nn import functional as F
    except ImportError as exc:
        raise RuntimeError(
            "RIFE interpolation requires PyTorch. Install with: pip install torch"
        ) from exc

    _cuda_ok = False
    _device_label = "CPU"
    if torch.cuda.is_available():
        try:
            probe = torch.zeros(1, device="cuda")
            probe += 1
            _ = probe.item()
            del probe
            torch.cuda.synchronize()
            _cuda_ok = True
            try:
                name = torch.cuda.get_device_name(0)
            except Exception:
                name = "GPU"
            _device_label = f"CUDA · {name}"
            # Faster matmul on Ampere / Ada / Blackwell without changing numerics much.
            if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
                torch.backends.cuda.matmul.allow_tf32 = True
            if hasattr(torch.backends, "cudnn"):
                torch.backends.cudnn.allow_tf32 = True
        except Exception:
            # Broken CUDA runtime — force CPU for the rest of this process.
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            _cuda_ok = False
            _device_label = "CPU (CUDA unavailable)"

    torch.set_grad_enabled(False)
    torch.set_num_threads(thread_count)
    try:
        torch.set_num_interop_threads(max(1, thread_count // 2))
    except RuntimeError:
        # Interop thread count can only be set once per process.
        pass

    _torch = torch
    _functional = F
    return torch, F
