"""Tiled, overlap-averaged inference shared by validation, testing and whole-area fusion."""
import math
import numpy as np
import torch


def lcm(a, b):
    return abs(a * b) // math.gcd(a, b)


def tile_starts(length, tile, stride):
    if tile >= length:
        return [0]
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


@torch.no_grad()
def predict_full(model, lr_t, hr_t, scale_ratio, tile=600, overlap=120, on_gpu=False):
    """lr_t (1,C_lr,h,w) and hr_t (1,C_hr,H,W) on the model's device, H = h*scale.
    Returns the fused cube (C_out, H, W) as a float32 tensor on the requested device."""
    sr = int(scale_ratio)
    div = lcm(8, sr)
    tile = max(div, (tile // div) * div)
    stride = max(div, ((tile - overlap) // div) * div)
    _, _, H, W = hr_t.shape
    model.eval()
    device = next(model.parameters()).device
    out = None
    store = next(model.parameters()).device if on_gpu else torch.device("cpu")
    count = torch.zeros((1, H, W), dtype=torch.float32, device=store)
    for i in tile_starts(H, tile, stride):
        for j in tile_starts(W, tile, stride):
            hr_p = hr_t[:, :, i:i + tile, j:j + tile]
            lr_p = lr_t[:, :, i // sr:(i + tile) // sr, j // sr:(j + tile) // sr]
            pred = model(lr_p.to(device), hr_p.to(device))[0].float().to(store)
            if out is None:
                out = torch.zeros((pred.shape[0], H, W), dtype=torch.float32, device=store)
            out[:, i:i + tile, j:j + tile] += pred
            count[:, i:i + tile, j:j + tile] += 1
    return out / count


def crop_divisible(ref, lr, hr, scale_ratio):
    """Crop (1,C,H,W) tensors so H and W are multiples of lcm(8, scale)."""
    sr = int(scale_ratio); div = lcm(8, sr)
    H, W = hr.shape[2], hr.shape[3]
    nh, nw = (H // div) * div, (W // div) * div
    ref_c = ref[:, :, :nh, :nw] if ref is not None else None
    return ref_c, lr[:, :, :nh // sr, :nw // sr], hr[:, :, :nh, :nw]


def per_band_rmse(pred, ref):
    """pred, ref: (C,H,W) tensors -> numpy (C,) RMSE per band over finite reference pixels."""
    d = (pred - ref) ** 2
    ok = torch.isfinite(ref)
    d = torch.where(ok, d, torch.zeros_like(d))
    n = ok.sum(dim=(1, 2)).clamp(min=1)
    return torch.sqrt(d.sum(dim=(1, 2)) / n).cpu().numpy()
