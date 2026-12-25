import torch
import torch.nn as nn
import torch.nn.functional as F


class SAMLoss(nn.Module):
    def __init__(self, eps=1e-8):
        super(SAMLoss, self).__init__()
        self.eps = eps

    def forward(self, pred, target):
        B, C, H, W = pred.shape
        pred_flat = pred.reshape(B, C, -1)
        target_flat = target.reshape(B, C, -1)
        dot_product = torch.sum(pred_flat * target_flat, dim=1)
        pred_norm = torch.norm(pred_flat, dim=1)
        target_norm = torch.norm(target_flat, dim=1)
        cos_sim = dot_product / (pred_norm * target_norm + self.eps)
        sam_angle = torch.acos(torch.clamp(cos_sim, -1, 1))
        return sam_angle.mean()


class FusionLoss(nn.Module):
    """Published MSAHFNet loss: 0.2 SAM + 0.6 MSE + 0.2 SmoothL1 (kept for reference)."""
    def __init__(self, lambda_sam=0.2, lambda_mse=0.6, lambda_smooth=0.2):
        super(FusionLoss, self).__init__()
        self.sam_loss = SAMLoss()
        self.mse_loss = nn.MSELoss()
        self.smooth_loss = nn.SmoothL1Loss()
        self.lambda_sam = lambda_sam
        self.lambda_mse = lambda_mse
        self.lambda_smooth = lambda_smooth

    def forward(self, pred, target):
        return (self.lambda_sam * self.sam_loss(pred, target) + self.lambda_mse * self.mse_loss(pred, target)
                + self.lambda_smooth * self.smooth_loss(pred, target))


class WeightedFusionLoss(nn.Module):
    """FusionLoss with per-band weights on the MSE and SmoothL1 terms.

    band_weights : 1-D array of length n_bands, normalized to mean 1 (see band_weights.py).
                   None or all-ones reproduces FusionLoss exactly, so the baseline and the
                   trait-guided model share this one implementation.
    The SAM term is an angle over the whole spectrum and stays unweighted.
    """
    def __init__(self, band_weights=None, lambda_sam=0.2, lambda_mse=0.6, lambda_smooth=0.2):
        super(WeightedFusionLoss, self).__init__()
        self.sam_loss = SAMLoss()
        self.lambda_sam = lambda_sam
        self.lambda_mse = lambda_mse
        self.lambda_smooth = lambda_smooth
        if band_weights is None:
            self.register_buffer("w", None)
        else:
            w = torch.as_tensor(band_weights, dtype=torch.float32).reshape(1, -1, 1, 1)
            self.register_buffer("w", w / w.mean())

    def forward(self, pred, target):
        loss_sam = self.sam_loss(pred, target)
        if self.w is None:
            loss_mse = F.mse_loss(pred, target)
            loss_smooth = F.smooth_l1_loss(pred, target)
        else:
            loss_mse = (self.w * (pred - target) ** 2).mean()
            loss_smooth = (self.w * F.smooth_l1_loss(pred, target, reduction="none")).mean()
        return self.lambda_sam * loss_sam + self.lambda_mse * loss_mse + self.lambda_smooth * loss_smooth
