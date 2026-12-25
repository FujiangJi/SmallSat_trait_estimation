"""
Apply a trained fusion model to the WHOLE research area (EMIT 60 m + PlanetScope 5 m of
2023-04-22). Two outputs are possible:
    * a 201-band 5 m GeoTIFF on the PlanetScope grid (write_tif), and/or
    * the fused spectra sampled at the clean sample points, written as a companion table
      (sample_points) -- this is all the trait evaluation needs, and it avoids 8.6 GB per run.

Alignment: the clipped EMIT raster's origin sits 40.6 m north of the PlanetScope origin, so
EMIT is first warped (bilinear) onto a 60 m grid anchored on the PlanetScope origin whose
extent is the PlanetScope extent cropped to whole 60 m cells. Every 60 m cell then maps
exactly onto a 12 x 12 block of 5 m pixels.
"""
import study_paths as study
import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from osgeo import gdal, gdalconst
from data_preparation import read_tif
from infer import predict_full

EMIT_TIF = str(study.WORK / '1_imagery_data/EMIT_L2A_RFL_20230422_clipped_resampled.tif')
PLANET_TIF = str(study.WORK / '1_imagery_data/PlanetScope_RFL_20230422_clipped_resampled.tif')
TABLE = str(study.WORK / 'redo_experiments/4_sample_table_clean/sample_table.csv')


def load_full_area(exclude_indices, scale=12, emit_tif=EMIT_TIF, planet_tif=PLANET_TIF):
    hr, hr_gt, hr_proj, rows, cols = read_tif(planet_tif)                  # (rows, cols, 8)
    nr, nc = (rows // scale) * scale, (cols // scale) * scale
    hr = hr[:nr, :nc, :].astype(np.float32)
    xmin, ymax = hr_gt[0], hr_gt[3]
    xmax, ymin = xmin + nc * hr_gt[1], ymax + nr * hr_gt[5]
    ds = gdal.Warp("", emit_tif, format="MEM", outputBounds=(xmin, ymin, xmax, ymax),
                   xRes=abs(hr_gt[1]) * scale, yRes=abs(hr_gt[5]) * scale,
                   resampleAlg=gdalconst.GRA_Bilinear, dstNodata=np.nan)
    lr = np.moveaxis(ds.ReadAsArray(), 0, -1).astype(np.float32)          # (nr/12, nc/12, 201)
    ds = None
    lr = np.delete(lr, exclude_indices, axis=-1)
    valid_lr = np.isfinite(lr).all(axis=-1) & (np.abs(np.nan_to_num(lr)).sum(axis=-1) > 0)
    valid_hr = np.isfinite(hr).all(axis=-1)
    lr = np.nan_to_num(lr); hr = np.nan_to_num(hr)
    print(f"full area: PlanetScope {hr.shape}, EMIT aligned {lr.shape}; valid EMIT cells {valid_lr.mean():.1%}, "
          f"valid PlanetScope pixels {valid_hr.mean():.1%}; HR origin ({xmin:.1f}, {ymax:.1f})")
    return hr, lr, valid_lr, valid_hr, hr_gt, hr_proj


def fuse_area(model, exclude_indices, scale_ratio=12, tile=600, overlap=120):
    """Fused cube for the whole research area: returns (out (C,H,W) float32, invalid (H,W) bool, gt, proj)."""
    device = next(model.parameters()).device
    hr, lr, valid_lr, valid_hr, gt, proj = load_full_area(exclude_indices, int(scale_ratio))
    hr_t = torch.from_numpy(hr).permute(2, 0, 1).unsqueeze(0)          # CPU; tiles are moved by predict_full
    lr_t = torch.from_numpy(lr).permute(2, 0, 1).unsqueeze(0)
    out = predict_full(model, lr_t, hr_t, scale_ratio, tile=tile, overlap=overlap).numpy()
    del hr_t, lr_t; torch.cuda.empty_cache()
    H, W = out.shape[1], out.shape[2]
    invalid = ~valid_hr | ~np.kron(valid_lr, np.ones((int(scale_ratio), int(scale_ratio)), bool))[:H, :W]
    return out, invalid, gt, proj


def write_tif(out, invalid, gt, proj, exclude_indices, out_wvl, out_tif):
    H, W = out.shape[1], out.shape[2]
    keep = np.setdiff1d(np.arange(len(out_wvl)), exclude_indices)
    kpos = {int(k): i for i, k in enumerate(keep)}
    drv = gdal.GetDriverByName("GTiff")
    os.makedirs(os.path.dirname(out_tif), exist_ok=True)
    ds = drv.Create(out_tif, W, H, len(out_wvl), gdal.GDT_Float32,
                    options=["COMPRESS=DEFLATE", "PREDICTOR=3", "TILED=YES", "BLOCKXSIZE=256", "BLOCKYSIZE=256",
                             "INTERLEAVE=BAND", "BIGTIFF=YES"])
    ds.SetGeoTransform(gt); ds.SetProjection(proj)
    nan_band = np.full((H, W), np.nan, np.float32)
    for b in range(len(out_wvl)):
        band = ds.GetRasterBand(b + 1)
        if b in kpos:
            arr = out[kpos[b]].copy(); arr[invalid] = np.nan; band.WriteArray(arr)
        else:
            band.WriteArray(nan_band)
        band.SetDescription(f"{out_wvl[b]} nm"); band.SetNoDataValue(float("nan"))
    ds.FlushCache(); ds = None
    print(f"wrote {out_tif}: {W}x{H} px, {len(out_wvl)} bands ({len(keep)} fused), {invalid.mean():.1%} pixels masked")
    return out_tif


def sample_points(out, invalid, gt, exclude_indices, out_wvl, tag, out_csv, table=TABLE):
    """Companion table (point_id + <TAG>_model_<wvl>_nm, 201 columns, excluded bands NaN) sampled
    from the in-memory fused cube at the clean sample points."""
    pts = pd.read_csv(table, usecols=["point_id", "x", "y"])
    px = np.floor((pts.x.values - gt[0]) / gt[1]).astype(int)
    py = np.floor((pts.y.values - gt[3]) / gt[5]).astype(int)
    H, W = out.shape[1], out.shape[2]
    ok = (px >= 0) & (py >= 0) & (px < W) & (py < H)
    keep = np.setdiff1d(np.arange(len(out_wvl)), exclude_indices)
    vals = np.full((len(pts), len(out_wvl)), np.nan, np.float32)
    sub = out[:, py[ok], px[ok]].T                                          # (n_ok, 162)
    sub[invalid[py[ok], px[ok]]] = np.nan
    vals[np.ix_(ok, keep)] = sub
    df = pd.concat([pts[["point_id"]], pd.DataFrame(vals, columns=[f"{tag}_model_{w}_nm" for w in out_wvl])], axis=1)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df.to_csv(out_csv, index=False)
    n_fin = int(np.isfinite(vals[:, keep]).all(axis=1).sum())
    print(f"sampled {len(df)} points ({ok.sum()} inside, {n_fin} with finite fused spectra) -> {out_csv}")
    return out_csv
