from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

VARIABLES = ("msl", "t2m", "u10", "v10")
LATITUDE = np.arange(90.0, -2.5, -2.5, dtype=np.float64)
LONGITUDE = np.arange(0.0, 360.0, 2.5, dtype=np.float64)
N_LATITUDE = 37
N_LONGITUDE = 144


def position_channels(device=None, dtype=torch.float32) -> torch.Tensor:
    lat = torch.as_tensor(LATITUDE, dtype=dtype, device=device)
    lon = torch.deg2rad(torch.as_tensor(LONGITUDE, dtype=dtype, device=device))
    latitude = (lat / 90.0).view(1, N_LATITUDE, 1).expand(1, N_LATITUDE, N_LONGITUDE)
    sin_lon = torch.sin(lon).view(1, 1, N_LONGITUDE).expand(1, N_LATITUDE, N_LONGITUDE)
    cos_lon = torch.cos(lon).view(1, 1, N_LONGITUDE).expand(1, N_LATITUDE, N_LONGITUDE)
    return torch.cat((latitude, sin_lon, cos_lon), dim=0)


def pad_wrap(x: torch.Tensor) -> torch.Tensor:
    x = torch.cat((x[..., -1:], x, x[..., :1]), dim=-1)
    x = torch.cat((x[..., :1, :], x, x[..., -1:, :]), dim=-2)
    return x


class ResidualBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.conv1 = nn.Conv2d(width, width, 3, padding=0)
        self.conv2 = nn.Conv2d(width, width, 3, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.gelu(self.conv1(pad_wrap(x)))
        y = self.conv2(pad_wrap(y))
        return F.gelu(y + x)


class SurfaceToZ500(nn.Module):
    def __init__(self, width: int = 32, blocks: int = 4):
        super().__init__()
        self.width = int(width)
        self.blocks = int(blocks)
        self.conv_in = nn.Conv2d(7, self.width, 3, padding=0)
        self.residual = nn.Sequential(
            *[ResidualBlock(self.width) for _ in range(self.blocks)]
        )
        self.conv_out = nn.Conv2d(self.width, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.gelu(self.conv_in(pad_wrap(x)))
        y = self.residual(y)
        return self.conv_out(y)


class Z500ToMask(nn.Module):
    def __init__(self, width: int = 32, blocks: int = 3):
        super().__init__()
        self.width = int(width)
        self.blocks = int(blocks)
        self.conv_in = nn.Conv2d(10, self.width, 3, padding=0)
        self.residual = nn.Sequential(
            *[ResidualBlock(self.width) for _ in range(self.blocks)]
        )
        self.conv_out = nn.Conv2d(self.width, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.gelu(self.conv_in(pad_wrap(x)))
        y = self.residual(y)
        return self.conv_out(y)


class SurfaceToMask(nn.Module):
    def __init__(self, backbone: SurfaceToZ500, head: Z500ToMask):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(
        self, surface: torch.Tensor, freeze_backbone: bool = False
    ) -> torch.Tensor:
        if surface.ndim != 5:
            raise ValueError(
                f"surface must have shape (N, 7, 4, 37, 144), got {tuple(surface.shape)}"
            )
        n, days, channels, height, width = surface.shape
        if days != 7 or channels != 4:
            raise ValueError(
                f"surface must have shape (N, 7, 4, 37, 144), got {tuple(surface.shape)}"
            )

        pos = position_channels(device=surface.device, dtype=surface.dtype)
        pos = pos.unsqueeze(0).expand(n, -1, -1, -1)

        maps = []
        if freeze_backbone:
            self.backbone.eval()
            with torch.no_grad():
                for day in range(days):
                    maps.append(self.backbone(torch.cat((surface[:, day], pos), dim=1)))
            z500 = torch.cat(maps, dim=1).detach()
        else:
            for day in range(days):
                maps.append(self.backbone(torch.cat((surface[:, day], pos), dim=1)))
            z500 = torch.cat(maps, dim=1)

        return self.head(torch.cat((z500, pos), dim=1))


def standardize(values, mean, std):
    if isinstance(values, torch.Tensor):
        m = torch.as_tensor(mean, dtype=values.dtype, device=values.device)
        s = torch.as_tensor(std, dtype=values.dtype, device=values.device)
        return (values - m.reshape(1, -1, 1, 1)) / s.reshape(1, -1, 1, 1)
    array = np.asarray(values)
    m = np.asarray(mean, dtype=np.float64).reshape(1, -1, 1, 1)
    s = np.asarray(std, dtype=np.float64).reshape(1, -1, 1, 1)
    return ((array.astype(np.float64) - m) / s).astype(array.dtype)


def unstandardize(values, mean, std):
    if isinstance(values, torch.Tensor):
        m = torch.as_tensor(mean, dtype=values.dtype, device=values.device)
        s = torch.as_tensor(std, dtype=values.dtype, device=values.device)
        return values * s.reshape(1, -1, 1, 1) + m.reshape(1, -1, 1, 1)
    array = np.asarray(values)
    m = np.asarray(mean, dtype=np.float64).reshape(1, -1, 1, 1)
    s = np.asarray(std, dtype=np.float64).reshape(1, -1, 1, 1)
    return (array.astype(np.float64) * s + m).astype(array.dtype)


def area_weights(latitude, cell_mask=None) -> np.ndarray:
    weights = np.cos(np.deg2rad(np.asarray(latitude, dtype=np.float64)))
    weights = weights[None, :, None]
    if cell_mask is not None:
        weights = weights * np.asarray(cell_mask, dtype=np.float64)[None, :, :]
    return weights


def area_weighted_f1(pred, truth, latitude, cell_mask=None):
    weights = area_weights(latitude, cell_mask)
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(truth, dtype=np.float64)
    tp = float(np.sum(weights * p * t))
    fp = float(np.sum(weights * p * (1.0 - t)))
    fn = float(np.sum(weights * (1.0 - p) * t))

    f1_denom = 2.0 * tp + fp + fn
    precision_denom = tp + fp
    recall_denom = tp + fn
    f1 = 0.0 if f1_denom == 0 else 2.0 * tp / f1_denom
    precision = 0.0 if precision_denom == 0 else tp / precision_denom
    recall = 0.0 if recall_denom == 0 else tp / recall_denom
    return f1, precision, recall


def area_weighted_mse(pred, truth, latitude, cell_mask=None) -> float:
    weights = area_weights(latitude, cell_mask)
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(truth, dtype=np.float64)
    squared = (p - t) ** 2
    weight_sum = float(np.sum(np.broadcast_to(weights, squared.shape)))
    if weight_sum == 0:
        return float("nan")
    return float(np.sum(weights * squared) / weight_sum)


def area_weighted_rmse(pred, truth, latitude, cell_mask=None) -> float:
    mse = area_weighted_mse(pred, truth, latitude, cell_mask)
    return float(np.sqrt(mse))


def eddy_correlation(pred, truth, latitude, cell_mask=None) -> float:
    weights = area_weights(latitude, cell_mask)
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(truth, dtype=np.float64)
    p = p - p.mean(axis=-1, keepdims=True)
    t = t - t.mean(axis=-1, keepdims=True)
    numerator = float(np.sum(weights * p * t))
    denom = float(np.sqrt(np.sum(weights * p * p) * np.sum(weights * t * t)))
    return 0.0 if denom == 0 else numerator / denom


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if (
            hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        ):
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def save_checkpoint(path, backbone, norm, config) -> None:
    path = Path(path)
    payload = {
        "backbone": {
            name: value.detach().cpu()
            for name, value in backbone.state_dict().items()
        },
        "norm": norm,
        "config": config,
    }
    torch.save(payload, path)


def load_checkpoint(path, map_location="cpu"):
    payload = torch.load(path, map_location=map_location, weights_only=True)
    config = payload["config"]
    backbone = SurfaceToZ500(
        width=int(config["width"]),
        blocks=int(config["blocks"]),
    )
    backbone.load_state_dict(payload["backbone"])
    return backbone, payload["norm"], config


write_checkpoint = save_checkpoint
read_checkpoint = load_checkpoint
pick_device = resolve_device
