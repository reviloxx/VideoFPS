"""Inference-only loss modules from Practical-RIFE (MIT).

Training-only VGG perceptual loss is omitted to avoid a torchvision dependency.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class EPE(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, flow, gt, loss_mask):
        loss_map = (flow - gt.detach()) ** 2
        loss_map = (loss_map.sum(1, True) + 1e-6) ** 0.5
        return loss_map * loss_mask


class SOBEL(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.kernelX = torch.tensor(
            [
                [1, 0, -1],
                [2, 0, -2],
                [1, 0, -1],
            ]
        ).float()
        self.kernelY = self.kernelX.clone().T
        self.kernelX = self.kernelX.unsqueeze(0).unsqueeze(0).to(device)
        self.kernelY = self.kernelY.unsqueeze(0).unsqueeze(0).to(device)

    def forward(self, pred, gt):
        n, c, h, w = pred.shape[0], pred.shape[1], pred.shape[2], pred.shape[3]
        img_stack = torch.cat(
            [pred.reshape(n * c, 1, h, w), gt.reshape(n * c, 1, h, w)], 0
        )
        sobel_stack_x = F.conv2d(img_stack, self.kernelX, padding=1)
        sobel_stack_y = F.conv2d(img_stack, self.kernelY, padding=1)
        pred_x, gt_x = sobel_stack_x[: n * c], sobel_stack_x[n * c :]
        pred_y, gt_y = sobel_stack_y[: n * c], sobel_stack_y[n * c :]
        return torch.abs(pred_x - gt_x) + torch.abs(pred_y - gt_y)
