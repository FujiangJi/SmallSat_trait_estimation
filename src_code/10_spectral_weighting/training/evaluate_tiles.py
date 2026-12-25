import os
import numpy as np
import pandas as pd
import torch
from infer import predict_full, crop_divisible, per_band_rmse
from metrics import calc_psnr, calc_rmse, calc_ergas, calc_sam
from data_preparation import array_to_geotiff


def model_testing(model, criterion, test_list, scale_ratio, report_mask, exclude_indices, out_wvl,
                  geotrans, proj, out_dir, tag, split_name="test", write_tile=True):
    """Score the held-out tile against AVIRIS-NG. The grid experiment also writes
    a 201-band GeoTIFF with NaN values at excluded wavelengths."""
    ref, lr, hr = test_list
    ref_c, lr_c, hr_c = crop_divisible(ref, lr, hr, scale_ratio)
    out = predict_full(model, lr_c, hr_c, scale_ratio)                  # (C,H,W) cpu
    ref_cpu = ref_c[0].float().cpu()
    with torch.no_grad():
        dev = criterion.w.device if getattr(criterion, "w", None) is not None else "cpu"
        loss = criterion(out.unsqueeze(0).to(dev), ref_cpu.unsqueeze(0).to(dev)).item()
    o, r = out.numpy(), ref_cpu.numpy()
    rm = per_band_rmse(out, ref_cpu)
    metric = dict(split=split_name, tag=tag, loss=float(loss), RMSE=float(calc_rmse(r, o)), PSNR=float(calc_psnr(r, o)),
                  ERGAS=float(calc_ergas(r, o)), SAM=float(calc_sam(r, o)),
                  RMSE_in_window=float(rm[report_mask].mean()), RMSE_out_window=float(rm[~report_mask].mean()),
                  n_window_bands=int(report_mask.sum()))
    print(f"[{split_name}] " + ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in metric.items()))
    pd.DataFrame([metric]).to_csv(os.path.join(out_dir, f"{tag}_{split_name}_metrics.csv"), index=False)
    pd.DataFrame({"band": np.arange(len(rm)), "rmse": rm, "in_window": report_mask}).to_csv(
        os.path.join(out_dir, f"{tag}_{split_name}_rmse_per_band.csv"), index=False)

    if not write_tile:
        return metric

    # 201-band GeoTIFF with the excluded bands as NaN
    H, W = o.shape[1], o.shape[2]
    keep = np.setdiff1d(np.arange(len(out_wvl)), exclude_indices)
    full = np.full((H, W, len(out_wvl)), np.nan, dtype=np.float32)
    full[:, :, keep] = np.moveaxis(o, 0, -1)
    array_to_geotiff(full, os.path.join(out_dir, f"{tag}_{split_name}_tile_fused.tif"), geotrans, proj,
                     band_names=[f"{w} nm" for w in out_wvl])
    return metric
