"""Shared tensor-cached DataLoader-compatible batch iterator for CIFAR-10 and Fashion-MNIST."""

from __future__ import annotations

import math
from typing import Iterator, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


class TensorVisionLoader:
    """Drop-in DataLoader replacement caching vision tensors with vectorized crop/flip/norm."""

    def __init__(
        self,
        images_u8: torch.Tensor,
        labels: torch.Tensor,
        batch_size: int,
        mean: Sequence[float],
        std: Sequence[float],
        *,
        shuffle: bool = False,
        pad: int = 0,
        hflip: bool = False,
        device: Optional[torch.device] = None,
    ) -> None:
        target_dev = device if (device is not None and device.type == "cuda") else torch.device("cpu")
        self.device = target_dev
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.pad = int(pad)
        self.hflip = bool(hflip)

        self.images_u8 = images_u8.to(target_dev, non_blocking=False)
        self.labels = labels.long().to(target_dev, non_blocking=False)
        n_ch = self.images_u8.shape[1]
        self.mean = torch.tensor(mean, dtype=torch.float32, device=target_dev).view(1, n_ch, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32, device=target_dev).view(1, n_ch, 1, 1)
        self.n = int(self.images_u8.shape[0])

    def __len__(self) -> int:
        return max(1, math.ceil(self.n / self.batch_size))

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        if self.shuffle:
            perm = torch.randperm(self.n, device=self.device)
        else:
            perm = None

        _, _, h, w = self.images_u8.shape
        for start in range(0, self.n, self.batch_size):
            end = min(start + self.batch_size, self.n)
            if perm is not None:
                idx = perm[start:end]
                x = self.images_u8[idx]
                y = self.labels[idx]
            else:
                x = self.images_u8[start:end]
                y = self.labels[start:end]

            x = x.float().div_(255.0)
            bsz = x.shape[0]
            if self.pad > 0:
                padded = F.pad(x, (self.pad, self.pad, self.pad, self.pad))
                unfolded = padded.unfold(2, h, 1).unfold(3, w, 1)  # (B, C, 2p+1, 2p+1, H, W)
                max_off = 2 * self.pad + 1
                tops = torch.randint(0, max_off, (bsz,), device=self.device)
                lefts = torch.randint(0, max_off, (bsz,), device=self.device)
                b_idx = torch.arange(bsz, device=self.device)
                x = unfolded[b_idx, :, tops, lefts]

            if self.hflip:
                flip_mask = torch.rand((bsz, 1, 1, 1), device=self.device) < 0.5
                x = torch.where(flip_mask, x.flip(-1), x)

            x = (x - self.mean) / self.std
            yield x, y


def _extract_u8_nchw(dataset: Dataset) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Extract (N, C, H, W) uint8 images and int64 labels from CIFAR10 / FashionMNIST."""
    raw = getattr(dataset, "data", None)
    targets = getattr(dataset, "targets", None)
    if raw is None or targets is None:
        return None
    if isinstance(raw, np.ndarray):
        arr = torch.from_numpy(np.ascontiguousarray(raw))
    elif isinstance(raw, torch.Tensor):
        arr = raw
    else:
        return None

    if arr.ndim == 3:
        arr = arr.unsqueeze(1)
    elif arr.ndim == 4 and arr.shape[-1] in (1, 3):
        arr = arr.permute(0, 3, 1, 2).contiguous()
    else:
        return None

    if isinstance(targets, torch.Tensor):
        lbl = targets.long()
    else:
        lbl = torch.as_tensor(targets, dtype=torch.long)
    return arr.to(torch.uint8), lbl


def make_vision_loader(
    dataset: Dataset,
    *,
    indices: Optional[Sequence[int]] = None,
    batch_size: int = 128,
    mean: Sequence[float],
    std: Sequence[float],
    shuffle: bool = False,
    pad: int = 0,
    hflip: bool = False,
    device: Optional[torch.device] = None,
    num_workers: int = 0,
) -> TensorVisionLoader | DataLoader:
    """Use GPU-cached TensorVisionLoader when dataset exposes raw images, else DataLoader."""
    extracted = _extract_u8_nchw(dataset)
    if extracted is not None:
        imgs, lbls = extracted
        if indices is not None:
            idx_t = torch.as_tensor(indices, dtype=torch.long)
            imgs = imgs[idx_t]
            lbls = lbls[idx_t]
        return TensorVisionLoader(
            imgs,
            lbls,
            batch_size=batch_size,
            mean=mean,
            std=std,
            shuffle=shuffle,
            pad=pad,
            hflip=hflip,
            device=device,
        )
    sub = torch.utils.data.Subset(dataset, indices) if indices is not None else dataset
    return DataLoader(sub, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
