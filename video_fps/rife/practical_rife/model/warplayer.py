"""Optical-flow warping helper from Practical-RIFE (MIT)."""

from __future__ import annotations

import torch

if torch.cuda.is_available():
    device = torch.device("cuda")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

backwarp_tenGrid: dict[tuple[str, str, str], torch.Tensor] = {}


def warp(tenInput: torch.Tensor, tenFlow: torch.Tensor) -> torch.Tensor:
    flow_device = tenFlow.device
    flow_dtype = tenFlow.dtype
    key = (str(flow_device), str(flow_dtype), str(tenFlow.size()))
    if key not in backwarp_tenGrid:
        tenHorizontal = (
            torch.linspace(
                -1.0, 1.0, tenFlow.shape[3], device=flow_device, dtype=flow_dtype
            )
            .view(1, 1, 1, tenFlow.shape[3])
            .expand(tenFlow.shape[0], -1, tenFlow.shape[2], -1)
        )
        tenVertical = (
            torch.linspace(
                -1.0, 1.0, tenFlow.shape[2], device=flow_device, dtype=flow_dtype
            )
            .view(1, 1, tenFlow.shape[2], 1)
            .expand(tenFlow.shape[0], -1, -1, tenFlow.shape[3])
        )
        backwarp_tenGrid[key] = torch.cat([tenHorizontal, tenVertical], 1)

    tenFlow = torch.cat(
        [
            tenFlow[:, 0:1, :, :] / ((tenInput.shape[3] - 1.0) / 2.0),
            tenFlow[:, 1:2, :, :] / ((tenInput.shape[2] - 1.0) / 2.0),
        ],
        1,
    )

    grid = (backwarp_tenGrid[key] + tenFlow).permute(0, 2, 3, 1)
    return torch.nn.functional.grid_sample(
        input=tenInput,
        grid=grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
