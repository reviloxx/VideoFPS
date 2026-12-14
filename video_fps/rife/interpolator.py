"""Thin Practical-RIFE inference wrapper for BGR numpy frames."""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from .runtime import cuda_is_usable, describe_torch_device, ensure_torch
from .weights import DEFAULT_RIFE_MODEL, ensure_rife_model

ProgressCallback = Callable[[str], None]


def _practical_rife_root() -> Path:
    return Path(__file__).resolve().parent / "practical_rife"


def _import_model_class(train_log_dir: Path) -> type:
    """Import Model from a downloaded train_log directory."""
    train_log_dir = train_log_dir.resolve()
    parent = train_log_dir.parent
    parent_str = str(parent)
    train_log_str = str(train_log_dir)
    support_root = str(_practical_rife_root())

    # Upstream train_log imports `model.warplayer` / `model.loss` from Practical-RIFE.
    if support_root not in sys.path:
        sys.path.insert(0, support_root)

    # Upstream packages expect `train_log` on sys.path via the parent directory.
    if parent_str not in sys.path:
        sys.path.insert(0, parent_str)

    # Prefer a fresh load when a different train_log is already imported.
    existing = sys.modules.get("train_log")
    existing_file = getattr(existing, "__file__", "") if existing is not None else ""
    if existing is not None and existing_file and not str(existing_file).startswith(train_log_str):
        for key in list(sys.modules):
            if key == "train_log" or key.startswith("train_log."):
                del sys.modules[key]

    try:
        module = importlib.import_module("train_log.RIFE_HDv3")
        importlib.reload(module)
        return module.Model
    except Exception:
        pass

    if train_log_str not in sys.path:
        sys.path.insert(0, train_log_str)

    module_name = f"_video_fps_rife_{parent.name.replace('.', '_')}_RIFE_HDv3"
    if module_name in sys.modules:
        return sys.modules[module_name].Model

    spec = importlib.util.spec_from_file_location(
        module_name, train_log_dir / "RIFE_HDv3.py"
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load RIFE model from {train_log_dir}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module.Model


class RifeInterpolator:
    """Load a Practical-RIFE checkpoint and synthesize intermediate frames."""

    def __init__(
        self,
        version: str = DEFAULT_RIFE_MODEL,
        *,
        scale: float | None = None,
        fp16: bool | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> None:
        # Download weights before importing/initializing torch when possible.
        train_log = ensure_rife_model(version, progress_callback=progress_callback)

        torch, F = ensure_torch()
        self._torch = torch
        self._F = F
        self.version_name = version
        use_cuda = cuda_is_usable()
        self.device = torch.device("cuda" if use_cuda else "cpu")
        # FP16 is the fast path on NVIDIA; model weights are converted below.
        self.fp16 = bool(fp16) if fp16 is not None else use_cuda
        self.scale = 1.0 if scale is None else float(scale)

        if self.scale not in (0.25, 0.5, 1.0, 2.0, 4.0):
            raise ValueError("RIFE scale must be one of: 0.25, 0.5, 1.0, 2.0, 4.0")

        if progress_callback is not None:
            precision = "FP16" if self.fp16 and use_cuda else "FP32"
            progress_callback(
                f"Loading RIFE {version} on {describe_torch_device()} ({precision})…"
            )

        model_cls = _import_model_class(train_log)
        self._model = model_cls()
        if not hasattr(self._model, "version"):
            self._model.version = 0
        self._model.load_model(str(train_log), -1)
        self._model.eval()
        self._model.device()

        if self.device.type == "cuda":
            torch.backends.cudnn.enabled = True
            torch.backends.cudnn.benchmark = True
            if self.fp16 and hasattr(self._model, "flownet"):
                self._model.flownet = self._model.flownet.half()

    @staticmethod
    def auto_scale(width: int, height: int) -> float:
        return 0.5 if max(width, height) >= 1920 else 1.0

    def _pad(self, tensor: Any) -> Any:
        height = int(tensor.shape[2])
        width = int(tensor.shape[3])
        tmp = max(128, int(128 / self.scale))
        ph = ((height - 1) // tmp + 1) * tmp
        pw = ((width - 1) // tmp + 1) * tmp
        padding = (0, pw - width, 0, ph - height)
        if self.fp16 and self.device.type == "cuda":
            return self._F.pad(tensor, padding).half()
        return self._F.pad(tensor, padding)

    def prepare(self, frame_bgr: np.ndarray) -> Any:
        """Convert a BGR frame to a padded model tensor (reusable across timesteps)."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        tensor = (
            self._torch.from_numpy(np.transpose(rgb, (2, 0, 1)))
            .to(self.device, non_blocking=True)
            .unsqueeze(0)
            .float()
            / 255.0
        )
        return self._pad(tensor)

    def infer_prepared(
        self,
        prepared0: Any,
        prepared1: Any,
        timestep: float,
        *,
        height: int,
        width: int,
    ) -> np.ndarray:
        """Run RIFE on already-prepared tensors and return a BGR frame."""
        t = float(np.clip(timestep, 0.0, 1.0))
        with self._torch.inference_mode():
            if getattr(self._model, "version", 0) >= 3.9:
                mid = self._model.inference(prepared0, prepared1, t, self.scale)
            else:
                mid = self._model.inference(prepared0, prepared1, self.scale)

        rgb = (
            (mid[0].float() * 255.0)
            .clamp(0, 255)
            .byte()
            .cpu()
            .numpy()
            .transpose(1, 2, 0)[:height, :width]
            .copy()
        )
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def interpolate(
        self,
        frame0_bgr: np.ndarray,
        frame1_bgr: np.ndarray,
        timestep: float,
    ) -> np.ndarray:
        """Return an intermediate BGR frame at timestep in (0, 1)."""
        if frame0_bgr.shape != frame1_bgr.shape:
            raise ValueError("RIFE input frames must share the same shape")

        t = float(np.clip(timestep, 0.0, 1.0))
        if t <= 0.0:
            return frame0_bgr.copy()
        if t >= 1.0:
            return frame1_bgr.copy()

        height, width = frame0_bgr.shape[:2]
        return self.infer_prepared(
            self.prepare(frame0_bgr),
            self.prepare(frame1_bgr),
            t,
            height=height,
            width=width,
        )
