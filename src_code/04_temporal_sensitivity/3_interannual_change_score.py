#!/usr/bin/env python3
"""
Per-pixel interannual change score between the two acquisition states
(AVIRIS-NG 2022-04-20 vs EMIT/PlanetScope 2023-04-22), computed from a sensor that is
NOT part of the evaluation (HLS L30+S30, optionally Sentinel-2 as corroboration).

Purpose
    Step 1 of the stratified temporal-mismatch analysis: give every vegetated pixel a
    score describing how much its canopy state changed between the two years, using
    only independent data. Step 2 (separate script) joins this score to the trait
    validation samples and reports EMIT / PlanetScope / fused performance per stratum.

Method
    For each index i in INDICES, on the two dates of a pair:
        d_i  = idx_i(2023) - idx_i(2022)                       raw change
        z_i  = d_i / s_i                                        standardized change
    where s_i is the POOLED SPATIAL SD of index i over the common valid vegetated
    pixels on the two dates (mean of the two per-date SDs). The change is thus
    expressed relative to the within-scene variability a spatial trait model has to
    resolve -- the same convention as 2_hls_year_comparison.py.

    Combined scores per pixel:
        mean_abs_z   = mean_i |z_i|                              (simple, robust)
        mahalanobis  = sqrt(d' S^-1 d), S = pooled within-date spatial covariance of
                       the indices; distance of the change vector from ZERO change
                       (not from the landscape-mean change), so it measures absolute
                       stability while accounting for index correlation
        mean_z       = mean_i z_i                                (sign: + = greener/
                       wetter in 2023)
    Strata:
        tertile_class   1 stable | 2 moderate | 3 changed, tertiles of mean_abs_z over
                        all valid vegetated pixels
        fixed_class     1: mean_abs_z < 0.5 | 2: 0.5-1.0 | 3: > 1.0 spatial SD

    Missing indices on a date (NDRE is absent on Landsat-only HLS dates) fall back to
    the nearest clear date within FALLBACK_WINDOW_DAYS of the same year that carries
    that index; the dates actually used are written to the JSON summary.

Inputs   per-date index rasters from 1_temporal_comparison.py / 1_temporal_comparison_S2.py
Outputs  <OUT>/<src>_change_components_<d22>_<d23>.tif  bands: <idx>_d, <idx>_z per index
         <OUT>/<src>_change_score_<d22>_<d23>.tif       bands: mean_abs_z, mahalanobis,
                                                        mean_z, tertile_class, fixed_class
         <OUT>/<src>_change_summary.json                dates used, SDs, covariance,
                                                        breaks, pixel counts, percentiles
         <OUT>/<src>_change_score_distribution.csv      percentiles of the scores
         <OUT>/Fig_<src>_change_score.png               maps + histograms
         <OUT>/hls_vs_s2_change_score.csv/.png          (--source both) cross-sensor check

Usage
    python 3_interannual_change_score.py                 # HLS only
    python 3_interannual_change_score.py --source both   # HLS + Sentinel-2 + cross-check
"""
import study_paths as study
import os
from pathlib import Path
# Prefer the projection database shipped with Rasterio when using binary wheels.
from importlib.util import find_spec
import pyproj
_bundle = Path(find_spec("rasterio").origin).parent / "proj_data"
if (_bundle / "proj.db").is_file():
    os.environ.pop("PROJ_LIB", None)
    os.environ["PROJ_DATA"] = str(_bundle)
else:
    os.environ.setdefault("PROJ_DATA", pyproj.datadir.get_data_dir())
import glob
import json
import argparse
import datetime as dt
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import Affine
from rasterio.warp import reproject, Resampling
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

# --------------------------------------------------------------------------- config
ROOT = str(study.RESULTS)
OUT = os.path.join(ROOT, "2_date_comparison")
SOURCES = {
    "hls": {"dir": os.path.join(ROOT, "1_Temporal_mismatch/HLS_timeseries/indices"),
            "prefix": "HLS_indices_", "label": "HLS L30+S30 (30 m)",
            "pair": ("2022-04-19", "2023-04-22")},
    "s2":  {"dir": os.path.join(ROOT, "1_Temporal_mismatch/S2_timeseries/indices"),
            "prefix": "S2_indices_", "label": "Sentinel-2 (20 m)",
            "pair": ("2022-04-11", "2023-04-21")},
}
INDICES = ["NDVI", "NDMI", "NDRE", "DMCI"]     # change components
ALL_BANDS = ["NDVI", "EVI", "NDWI", "NDMI", "NDRE", "DMCI"]   # raster band order
FALLBACK_WINDOW_DAYS = 10     # for an index missing on the pair date (NDRE on Landsat)
MIN_BAND_VALID = 0.50         # a fallback date must have >= this share of the AOI's
                              # vegetated pixels valid for that index
FIXED_BREAKS = (0.5, 1.0)     # mean_abs_z thresholds for fixed_class
# -----------------------------------------------------------------------------------


def doy(d):
    return dt.date.fromisoformat(d).timetuple().tm_yday


def list_dates(src):
    files = sorted(glob.glob(os.path.join(src["dir"], src["prefix"] + "*.tif")))
    p = len(src["prefix"])
    return {os.path.basename(f)[p:p + 10]: f for f in files}


def read_band(path, band):
    with rasterio.open(path) as ds:
        return ds.read(ALL_BANDS.index(band) + 1)


def aoi_share(files):
    """Max finite share of NDVI across all dates = share of grid that is vegetated AOI."""
    best = 0.0
    for f in list(files.values())[::7]:          # subsample for speed
        best = max(best, float(np.isfinite(read_band(f, "NDVI")).mean()))
    return best


def pick_date(files, target, band, share, log):
    """The target date if it carries `band`; else the nearest clear date within the
    fallback window (same year) that does."""
    def ok(d):
        arr = read_band(files[d], band)
        return float(np.isfinite(arr).mean()) / share >= MIN_BAND_VALID
    if target in files and ok(target):
        return target
    cands = sorted((abs(doy(d) - doy(target)), d) for d in files
                   if d[:4] == target[:4] and 0 < abs(doy(d) - doy(target)) <= FALLBACK_WINDOW_DAYS)
    for _, d in cands:
        if ok(d):
            log.append(f"{band}: {target} lacks the band; using {d} instead")
            return d
    raise SystemExit(f"no clear date with {band} within {FALLBACK_WINDOW_DAYS} d of {target}")


def compute(src_key, out_dir, indices=None, tag_suffix=""):
    global INDICES
    if indices:
        INDICES = list(indices)
    src = SOURCES[src_key]
    files = list_dates(src)
    d22, d23 = src["pair"]
    if d22 not in files or d23 not in files:
        raise SystemExit(f"{src_key}: pair dates not in {src['dir']}")
    share = aoi_share(files)
    notes = []
    with rasterio.open(files[d22]) as ds:
        profile = ds.profile.copy(); transform = ds.transform; crs = ds.crs; H, W = ds.shape

    used, d_raw, z, sds = {}, {}, {}, {}
    stack22, stack23 = {}, {}
    for b in INDICES:
        u22, u23 = pick_date(files, d22, b, share, notes), pick_date(files, d23, b, share, notes)
        used[b] = (u22, u23)
        a, c = read_band(files[u22], b), read_band(files[u23], b)
        stack22[b], stack23[b] = a, c
    common = np.ones((H, W), bool)
    for b in INDICES:
        common &= np.isfinite(stack22[b]) & np.isfinite(stack23[b])
    n_common = int(common.sum())
    print(f"[{src_key}] pair {d22} -> {d23}; common valid vegetated pixels: {n_common:,} "
          f"({n_common / (share * H * W):.1%} of vegetated AOI)")
    for n in notes:
        print("   ", n)

    # standardized components
    for b in INDICES:
        a, c = stack22[b], stack23[b]
        sd = 0.5 * (np.nanstd(a[common]) + np.nanstd(c[common]))
        sds[b] = float(sd)
        d = np.where(common, c - a, np.nan).astype(np.float32)
        d_raw[b] = d
        z[b] = (d / sd).astype(np.float32)

    # pooled within-date covariance (mean of the two dates' spatial covariances)
    X22 = np.vstack([stack22[b][common] for b in INDICES]).T
    X23 = np.vstack([stack23[b][common] for b in INDICES]).T
    S = 0.5 * (np.cov(X22, rowvar=False) + np.cov(X23, rowvar=False))
    Sinv = np.linalg.inv(S)
    D = np.vstack([d_raw[b][common] for b in INDICES]).T          # n x k
    maha_v = np.sqrt(np.einsum("ij,jk,ik->i", D, Sinv, D))
    Z = np.vstack([z[b][common] for b in INDICES]).T
    mean_abs_v = np.abs(Z).mean(axis=1)
    mean_z_v = Z.mean(axis=1)

    def to_map(v):
        m = np.full((H, W), np.nan, np.float32); m[common] = v; return m
    mean_abs = to_map(mean_abs_v); maha = to_map(maha_v); mean_z = to_map(mean_z_v)

    # strata
    t1, t2 = np.nanpercentile(mean_abs_v, [100 / 3, 200 / 3])
    tert = np.full((H, W), np.nan, np.float32)
    tert[common] = np.digitize(mean_abs_v, [t1, t2]) + 1
    fixed = np.full((H, W), np.nan, np.float32)
    fixed[common] = np.digitize(mean_abs_v, list(FIXED_BREAKS)) + 1

    # ---- write rasters
    tag = f"{d22}_{d23}" + (f"_{tag_suffix}" if tag_suffix else "")
    profile.update(dtype="float32", nodata=np.nan, compress="deflate", predictor=3,
                   tiled=True, blockxsize=256, blockysize=256)
    comp_bands = [f"{b}_d" for b in INDICES] + [f"{b}_z" for b in INDICES]
    comp_path = os.path.join(out_dir, f"{src_key}_change_components_{tag}.tif")
    profile.update(count=len(comp_bands))
    with rasterio.open(comp_path, "w", **profile) as dst:
        for i, b in enumerate(INDICES):
            dst.write(d_raw[b], i + 1)
        for i, b in enumerate(INDICES):
            dst.write(z[b], len(INDICES) + i + 1)
        dst.descriptions = tuple(comp_bands)
    score_bands = ["mean_abs_z", "mahalanobis", "mean_z", "tertile_class", "fixed_class"]
    score_path = os.path.join(out_dir, f"{src_key}_change_score_{tag}.tif")
    profile.update(count=len(score_bands))
    with rasterio.open(score_path, "w", **profile) as dst:
        for i, arr in enumerate([mean_abs, maha, mean_z, tert, fixed]):
            dst.write(arr, i + 1)
        dst.descriptions = tuple(score_bands)

    # ---- summary
    pct = [1, 5, 10, 25, 33.3, 50, 66.7, 75, 90, 95, 99]
    dist = pd.DataFrame({"percentile": pct,
                         "mean_abs_z": np.nanpercentile(mean_abs_v, pct),
                         "mahalanobis": np.nanpercentile(maha_v, pct),
                         "mean_z": np.nanpercentile(mean_z_v, pct)})
    for b in INDICES:
        dist[f"{b}_z"] = np.nanpercentile(z[b][common], pct)
    dist.to_csv(os.path.join(out_dir, f"{src_key}_change_score_distribution{('_' + tag_suffix) if tag_suffix else ''}.csv"), index=False)
    summary = {
        "source": src_key, "label": src["label"], "pair_nominal": [d22, d23],
        "dates_used_per_index": used, "notes": notes, "indices": INDICES,
        "grid": {"crs": str(crs), "transform": list(transform)[:6], "height": H, "width": W,
                 "pixel_m": transform.a},
        "n_common_valid": n_common, "vegetated_aoi_share_of_grid": share,
        "pooled_spatial_sd": sds,
        "pooled_within_date_covariance": {"indices": INDICES, "matrix": S.tolist()},
        "landscape_mean_change": {b: float(np.nanmean(d_raw[b][common])) for b in INDICES},
        "landscape_mean_z": {b: float(np.nanmean(z[b][common])) for b in INDICES},
        "tertile_breaks_mean_abs_z": [float(t1), float(t2)],
        "fixed_breaks_mean_abs_z": list(FIXED_BREAKS),
        "class_counts": {
            "tertile": {str(k): int((tert[common] == k).sum()) for k in (1, 2, 3)},
            "fixed": {str(k): int((fixed[common] == k).sum()) for k in (1, 2, 3)}},
        "corr_mean_abs_z_vs_mahalanobis": float(np.corrcoef(mean_abs_v, maha_v)[0, 1]),
        "files": {"components": comp_path, "score": score_path},
    }
    with open(os.path.join(out_dir, f"{src_key}_change_summary{('_' + tag_suffix) if tag_suffix else ''}.json"), "w") as fh:
        json.dump(summary, fh, indent=2)

    # ---- figure
    fig = plt.figure(figsize=(15, 9))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.35, 1])
    extent = (transform.c, transform.c + W * transform.a, transform.f + H * transform.e, transform.f)
    ax = fig.add_subplot(gs[0, 0]); im = ax.imshow(mean_abs, vmin=0, vmax=2, cmap="magma_r", extent=extent)
    ax.set_title("mean |z| change (spatial SD units)", fontsize=9); plt.colorbar(im, ax=ax, fraction=0.04)
    ax = fig.add_subplot(gs[0, 1]); im = ax.imshow(maha, vmin=0, vmax=4, cmap="magma_r", extent=extent)
    ax.set_title("Mahalanobis change distance", fontsize=9); plt.colorbar(im, ax=ax, fraction=0.04)
    ax = fig.add_subplot(gs[0, 2]); im = ax.imshow(mean_z, vmin=-2, vmax=2, cmap="RdBu", extent=extent)
    ax.set_title("mean signed z (+ = greener/wetter in 2023)", fontsize=9); plt.colorbar(im, ax=ax, fraction=0.04)
    ax = fig.add_subplot(gs[0, 3])
    cmap = ListedColormap(["#1a9850", "#fee08b", "#d73027"]); norm = BoundaryNorm([0.5, 1.5, 2.5, 3.5], 3)
    im = ax.imshow(tert, cmap=cmap, norm=norm, extent=extent)
    cb = plt.colorbar(im, ax=ax, fraction=0.04, ticks=[1, 2, 3]); cb.ax.set_yticklabels(["stable", "moderate", "changed"])
    ax.set_title(f"tertiles of mean |z| (breaks {t1:.2f}, {t2:.2f})", fontsize=9)
    for a_ in fig.axes[:8]:
        a_.tick_params(labelsize=6)
    ax = fig.add_subplot(gs[1, 0:2])
    for b in INDICES:
        ax.hist(z[b][common], bins=200, range=(-4, 4), histtype="step", lw=1.3, label=f"{b} (mean {np.nanmean(z[b][common]):+.2f})")
    ax.axvline(0, color="k", lw=0.8); ax.set_xlabel("standardized change z = (2023 - 2022) / spatial SD"); ax.set_ylabel("pixels")
    ax.legend(fontsize=8, frameon=False); ax.set_title("per-index change distributions", fontsize=9)
    ax = fig.add_subplot(gs[1, 2])
    ax.hist(mean_abs_v, bins=200, range=(0, 3), color="0.4"); ax.axvline(t1, color="#fee08b", lw=2); ax.axvline(t2, color="#d73027", lw=2)
    for fb in FIXED_BREAKS:
        ax.axvline(fb, color="k", ls=":", lw=1)
    ax.set_xlabel("mean |z|"); ax.set_title("score distribution (solid = tertiles, dotted = 0.5/1.0)", fontsize=9)
    ax = fig.add_subplot(gs[1, 3])
    sel = np.random.default_rng(0).choice(len(mean_abs_v), min(60000, len(mean_abs_v)), replace=False)
    ax.hexbin(mean_abs_v[sel], maha_v[sel], gridsize=60, bins="log", cmap="viridis", mincnt=1)
    ax.set_xlabel("mean |z|"); ax.set_ylabel("Mahalanobis"); ax.set_title(f"r = {summary['corr_mean_abs_z_vs_mahalanobis']:.2f}", fontsize=9)
    fig.suptitle(f"{src['label']}: interannual change {d22} -> {d23}  |  n = {n_common:,} vegetated pixels  |  "
                 + "; ".join(f"{b}: {used[b][0]}/{used[b][1]}" for b in INDICES if used[b] != (d22, d23)), fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(out_dir, f"Fig_{src_key}_change_score{('_' + tag_suffix) if tag_suffix else ''}.png"), dpi=200); plt.close(fig)

    print(f"   pooled SD: " + ", ".join(f"{b} {sds[b]:.3f}" for b in INDICES))
    print(f"   landscape mean z: " + ", ".join(f"{b} {summary['landscape_mean_z'][b]:+.2f}" for b in INDICES))
    print(f"   mean|z| percentiles 10/50/90: {np.nanpercentile(mean_abs_v, [10, 50, 90]).round(2)}; "
          f"tertile breaks {t1:.2f}, {t2:.2f}; fixed-class counts {summary['class_counts']['fixed']}")
    print(f"   wrote {os.path.basename(comp_path)}, {os.path.basename(score_path)}")
    return score_path, summary


def cross_check(hls_score, s2_score, out_dir):
    """Resample the S2 score onto the HLS grid (area average) and compare."""
    with rasterio.open(hls_score) as h, rasterio.open(s2_score) as s:
        H = h.read(1); Hm = h.read(3); tH = h.transform; cH = h.crs
        S = s.read(1); Sm = s.read(3); tS = s.transform; cS = s.crs
        Sr = np.full(H.shape, np.nan, np.float32); Smr = np.full(H.shape, np.nan, np.float32)
        for srcarr, dst in ((S, Sr), (Sm, Smr)):
            reproject(srcarr, dst, src_transform=tS, src_crs=cS, dst_transform=tH, dst_crs=cH,
                      resampling=Resampling.average, src_nodata=np.nan, dst_nodata=np.nan)
    m = np.isfinite(H) & np.isfinite(Sr)
    r_abs = np.corrcoef(H[m], Sr[m])[0, 1]; rho_abs = pd.Series(H[m]).corr(pd.Series(Sr[m]), method="spearman")
    r_sgn = np.corrcoef(Hm[m], Smr[m])[0, 1]
    # tertile agreement
    th = np.nanpercentile(H[m], [100 / 3, 200 / 3]); ts = np.nanpercentile(Sr[m], [100 / 3, 200 / 3])
    ch = np.digitize(H[m], th); cs = np.digitize(Sr[m], ts)
    agree = float((ch == cs).mean()); opposite = float(((ch == 0) & (cs == 2)).mean() + ((ch == 2) & (cs == 0)).mean())
    res = pd.DataFrame([{"n_pixels": int(m.sum()), "pearson_r_mean_abs_z": r_abs, "spearman_rho_mean_abs_z": rho_abs,
                         "pearson_r_mean_z": r_sgn, "tertile_agreement": agree, "tertile_opposite": opposite}])
    res.to_csv(os.path.join(out_dir, "hls_vs_s2_change_score.csv"), index=False)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    axes[0].hexbin(H[m], Sr[m], gridsize=60, bins="log", cmap="viridis", mincnt=1, extent=(0, 2.5, 0, 2.5))
    axes[0].plot([0, 2.5], [0, 2.5], "k--", lw=1); axes[0].set_xlabel("HLS mean |z|"); axes[0].set_ylabel("Sentinel-2 mean |z| (30 m avg)")
    axes[0].set_title(f"r = {r_abs:.2f}, rho = {rho_abs:.2f}, tertile agreement {agree:.0%}", fontsize=9)
    axes[1].hexbin(Hm[m], Smr[m], gridsize=60, bins="log", cmap="viridis", mincnt=1, extent=(-3, 3, -3, 3))
    axes[1].plot([-3, 3], [-3, 3], "k--", lw=1); axes[1].set_xlabel("HLS mean z"); axes[1].set_ylabel("Sentinel-2 mean z")
    axes[1].set_title(f"signed change, r = {r_sgn:.2f}", fontsize=9)
    fig.suptitle("Cross-sensor check of the interannual change score", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "Fig_hls_vs_s2_change_score.png"), dpi=200); plt.close(fig)
    print("[cross-check] " + res.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Interannual change score from an independent sensor.")
    ap.add_argument("--source", choices=["hls", "s2", "both"], default="hls")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--indices", default=None, help="comma list, e.g. NDVI,NDMI,DMCI (default NDVI,NDMI,NDRE,DMCI)")
    ap.add_argument("--tag", default="", help="suffix added to output names for variants")
    a = ap.parse_args()
    idx = [x.strip() for x in a.indices.split(",")] if a.indices else None
    os.makedirs(a.out, exist_ok=True)
    paths = {}
    for k in (["hls", "s2"] if a.source == "both" else [a.source]):
        paths[k], _ = compute(k, a.out, idx, a.tag)
    if a.source == "both":
        cross_check(paths["hls"], paths["s2"], a.out)
    print("Outputs in", a.out)
