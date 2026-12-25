#!/usr/bin/env python3
"""
Phase 1 of the clean rerun: rebuild the sample table from the sample-design shapefile.

Sample design
    2_extracted_points_filter.shp : 21,209 unique points, one per 60 m cell of the
    2022-04-20 vegetation-fraction grid, thinned to >= 100 m spacing (120 m effective).
    Every point is kept in the table; quality is expressed as FLAG columns plus one
    `keep_main` column, so the modeling script decides what to use and every count is
    reproducible.

Columns
    point_id, x, y                 EPSG:32611
    vege_frac                      60 m vegetation fraction (shapefile Z)
    in_fusion_train_area           point inside the original fusion training polygon
                                   (1_imagery_data/shp/2_whole_training_shp.shp)
    HR_<trait>, HR_<trait>_sd      5 m AVIRIS-NG trait maps, vegetation-masked versions
                                   (*_clipped_exclude_vege.tif, NDVI > 0.3); band 2 = per-pixel
                                   SD over the 200 permutation models
    upscaled_<trait>               60 m aggregated trait maps (EMIT reference)
    EMIT_<wvl>_nm                  EMIT 60 m reflectance at the point (201 bands)
    Planet_<wvl>_nm                PlanetScope 5 m reflectance (8 bands)
    <MODEL>_model_<wvl>_nm         nine fused HR-HSI products (201 bands each);
                                   Fusion3 -> MSHFNET, Fusion5 -> MSAHFNET
    hls_*, s2_*                    interannual change score columns from
                                   3_interannual_change_score.py (evaluation metadata ONLY,
                                   never predictors): mean_abs_z, mahalanobis, mean_z,
                                   tertile_class, fixed_class, and per-index z (NDVI, NDMI,
                                   DMCI; S2 also NDRE)
    flags                          veg5_ok    5 m reference pixel is vegetated (masked map valid)
                                   veg60_ok   vege_frac >= VEG60_MIN
                                   trait_ok   the 13 paper traits are finite and >= 0 at 5 m and 60 m
                                   outlier_ok all 13 HR traits inside [P_LO, P_HI] percentiles of
                                              their masked map over the research area
                                   refl_ok    all reflectance columns finite
                                   keep_main  veg5_ok & trait_ok & outlier_ok & refl_ok
Outputs -> redo_experiments/4_sample_table_clean/
    sample_table.csv, sample_table_summary.json,
    Fig_sample_points.png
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
import re
import glob
import json
import time
import numpy as np
import pandas as pd
import fiona
import rasterio
from shapely.geometry import shape, Point
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --------------------------------------------------------------------------- config
ROOT = str(study.WORK)
SHP = f"{ROOT}/2_high_resolution_trait_maps/5_extract_training_samples/2_extracted_points_filter.shp"
FUSION_AREA_SHP = f"{ROOT}/1_imagery_data/shp/2_whole_training_shp.shp"
HR_DIR = f"{ROOT}/2_high_resolution_trait_maps/3_clipped_trait_maps"
UP_DIR = f"{ROOT}/2_high_resolution_trait_maps/4_upscaling_trait_maps"
EMIT_TIF = f"{ROOT}/1_imagery_data/EMIT_L2A_RFL_20230422_clipped_resampled.tif"
PLANET_TIF = f"{ROOT}/1_imagery_data/PlanetScope_RFL_20230422_clipped_resampled.tif"
FUSED_DIR = f"{ROOT}/1_imagery_data/1_fused_imagery"
FUSED_RENAME = {"Fusion3": "MSHFNET", "Fusion5": "MSAHFNET"}
SCORE_DIR = f"{ROOT}/redo_experiments/2_date_comparison"
SCORE_FILES = {
    "hls": [f"{SCORE_DIR}/hls_change_score_2022-04-19_2023-04-22_3idx.tif",
            f"{SCORE_DIR}/hls_change_components_2022-04-19_2023-04-22_3idx.tif"],
    "s2": [f"{SCORE_DIR}/s2_change_score_2022-04-11_2023-04-21.tif",
           f"{SCORE_DIR}/s2_change_components_2022-04-11_2023-04-21.tif"],
}
OUT = f"{ROOT}/redo_experiments/4_sample_table_clean"

PLANET_WVL = [443, 490, 531, 565, 610, 665, 705, 865]
PAPER_TRAITS = ["chl_area", "LWC_area", "LWC", "LMA", "lignin", "cellulose", "hemicellulose", "%C",
                "nitrogen", "phenolics_mg_g", "phosphorus", "potassium", "sulfur"]
VEG60_MIN = 0.5
P_LO, P_HI = 0.5, 99.5          # percentile bounds of the masked trait map -> outlier_ok
# -----------------------------------------------------------------------------------


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def pixel_index(xy, ds):
    """Integer pixel indices with the same convention as the original notebook."""
    gt = ds.transform
    px = np.floor((xy[:, 0] - gt.c) / gt.a).astype(int)
    py = np.floor((xy[:, 1] - gt.f) / gt.e).astype(int)
    ok = (px >= 0) & (py >= 0) & (px < ds.width) & (py < ds.height)
    return px, py, ok


def sample_band(ds, band, px, py, ok):
    arr = ds.read(band)
    v = np.full(len(px), np.nan, np.float64)
    v[ok] = arr[py[ok], px[ok]]
    nod = ds.nodatavals[band - 1] if ds.nodatavals else None
    if nod is not None and np.isfinite(nod):
        v[v == nod] = np.nan
    return v


def sample_all_bands(path, xy, names=None):
    """Sample every band of a raster at the points.

    The fused cubes are 16 GB, pixel-interleaved and striped one row at a time, so a
    band-by-band read would re-read the whole file 201 times. The sample points sit on
    only ~225 distinct raster rows, so instead read a full-width, all-band window for each
    row that contains points (a few MB each) and index the columns."""
    from rasterio.windows import Window
    with rasterio.open(path) as ds:
        px, py, ok = pixel_index(xy, ds)
        n_bands = ds.count
        out = np.full((len(xy), n_bands), np.nan, np.float64)
        nod = ds.nodata
        for r in np.unique(py[ok]):
            sel = np.where(ok & (py == r))[0]
            block = ds.read(window=Window(0, int(r), ds.width, 1))      # (bands, 1, width)
            out[sel, :] = block[:, 0, px[sel]].T
        if nod is not None and np.isfinite(nod):
            out[out == nod] = np.nan
        cols = names if names else [(ds.descriptions[b] or f"band{b + 1}") for b in range(n_bands)]
        return pd.DataFrame(out, columns=cols), int(ok.sum())


def wvl_from_desc(desc):
    m = re.match(r"\s*(\d+)\s*nm", desc or "")
    return int(m.group(1)) if m else None


def trait_from_filename(fn):
    base = os.path.basename(fn)
    base = re.sub(r"^\d{8}_", "", base)
    return re.sub(r"_clipped(_exclude_vege)?(_60m)?\.tif$", "", base)


def main():
    os.makedirs(OUT, exist_ok=True)
    summary = {"config": {"VEG60_MIN": VEG60_MIN, "P_LO": P_LO, "P_HI": P_HI, "paper_traits": PAPER_TRAITS}}

    # ---- points ---------------------------------------------------------------------
    with fiona.open(SHP) as c:
        recs = [(shape(f["geometry"]).coords[0][:2], float(f["properties"]["Z"])) for f in c]
        crs = c.crs
    xy = np.array([r[0] for r in recs]); z = np.array([r[1] for r in recs])
    assert len(np.unique(np.round(xy, 2), axis=0)) == len(xy), "duplicate coordinates in the shapefile"
    with fiona.open(FUSION_AREA_SHP) as c:
        fusion_poly = shape(next(iter(c))["geometry"])
    in_fusion = np.array([fusion_poly.contains(Point(*p)) for p in xy])
    tab = pd.DataFrame({"point_id": np.arange(len(xy)), "x": xy[:, 0], "y": xy[:, 1],
                        "vege_frac": z, "in_fusion_train_area": in_fusion.astype(int)})
    log(f"{len(tab)} points from {os.path.basename(SHP)} ({crs}); inside fusion footprint {in_fusion.sum()}, "
        f"outside {(~in_fusion).sum()}")
    summary["n_points"] = int(len(tab)); summary["n_in_fusion_area"] = int(in_fusion.sum())

    # ---- 5 m traits (vegetation-masked maps) + SD; percentile bounds --------------------
    hr_files = sorted(glob.glob(f"{HR_DIR}/20220420_*_clipped_exclude_vege.tif"))
    hr_all = sorted(glob.glob(f"{HR_DIR}/20220420_*_clipped.tif"))
    masked_traits = {trait_from_filename(f): f for f in hr_files}
    unmasked_traits = {trait_from_filename(f): f for f in hr_all}
    veg5_ok = None
    bounds = {}
    band_desc = None
    for tr, f in sorted(unmasked_traits.items()):
        path = masked_traits.get(tr, f)
        with rasterio.open(path) as ds:
            if band_desc is None:
                band_desc = ds.descriptions; log(f"trait-map bands: {band_desc}")
            px, py, ok = pixel_index(xy, ds)
            v = sample_band(ds, 1, px, py, ok)
            sd = sample_band(ds, 2, px, py, ok) if ds.count >= 2 else np.full(len(xy), np.nan)
            if tr in PAPER_TRAITS and tr in masked_traits:
                a = ds.read(1); a = a[np.isfinite(a) & (a > 0)]
                bounds[tr] = [float(np.percentile(a, P_LO)), float(np.percentile(a, P_HI))]
        tab[f"HR_{tr}"] = v; tab[f"HR_{tr}_sd"] = sd
        if tr == "LMA":
            veg5_ok = np.isfinite(v)     # LMA masked map defines the 5 m vegetation criterion
        if tr not in masked_traits:
            log(f"  {tr}: no vegetation-masked version, using {os.path.basename(f)}")
    # traits without a masked version: apply the LMA-derived mask
    for tr in unmasked_traits:
        if tr not in masked_traits:
            tab.loc[~veg5_ok, [f"HR_{tr}", f"HR_{tr}_sd"]] = np.nan
    log(f"5 m traits: {len(unmasked_traits)} traits; vegetated 5 m pixels (veg5_ok): {int(veg5_ok.sum())}")
    summary["hr_traits"] = sorted(unmasked_traits); summary["outlier_bounds"] = bounds

    # ---- 60 m upscaled traits ---------------------------------------------------------
    up_files = sorted(glob.glob(f"{UP_DIR}/20220420_*_clipped_60m.tif"))
    for f in up_files:
        tr = trait_from_filename(f)
        with rasterio.open(f) as ds:
            px, py, ok = pixel_index(xy, ds)
            tab[f"upscaled_{tr}"] = sample_band(ds, 1, px, py, ok)
    log(f"60 m traits: {len(up_files)} maps")

    # ---- reflectance ------------------------------------------------------------------
    with rasterio.open(EMIT_TIF) as ds:
        wv = [wvl_from_desc(d) for d in ds.descriptions]
    emit, n_in = sample_all_bands(EMIT_TIF, xy, [f"EMIT_{w}_nm" for w in wv])
    log(f"EMIT: {emit.shape[1]} bands, {n_in} points inside raster, rows finite on all bands {int(np.isfinite(emit).all(axis=1).sum())}")
    planet, n_in = sample_all_bands(PLANET_TIF, xy, [f"Planet_{w}_nm" for w in PLANET_WVL])
    log(f"PlanetScope: {planet.shape[1]} bands, rows finite on all bands {int(np.isfinite(planet).all(axis=1).sum())}")
    fused_frames = []
    for f in sorted(glob.glob(f"{FUSED_DIR}/*_model_fused_imagery.tif")):
        model = os.path.basename(f).split("_")[0]; model = FUSED_RENAME.get(model, model)
        with rasterio.open(f) as ds:
            wv = [wvl_from_desc(d) for d in ds.descriptions]
        fr, n_in = sample_all_bands(f, xy, [f"{model}_model_{w}_nm" for w in wv])
        log(f"fused {model}: {fr.shape[1]} bands, rows finite on all bands {int(np.isfinite(fr).all(axis=1).sum())} (masked water bands are NaN, see summary)")
        fused_frames.append(fr)
    refl = pd.concat([emit, planet] + fused_frames, axis=1)
    tab = pd.concat([tab, refl], axis=1)
    summary["fused_models"] = [c.split("_model_")[0] for c in refl.columns if "_model_" in c and c.endswith("_400_nm")]

    # ---- change-score columns ----------------------------------------------------------
    score_cols = {}
    for key, files in SCORE_FILES.items():
        for f in files:
            with rasterio.open(f) as ds:
                px, py, ok = pixel_index(xy, ds)
                for b in range(1, ds.count + 1):
                    score_cols[f"{key}_{ds.descriptions[b - 1]}"] = sample_band(ds, b, px, py, ok)
    tab = pd.concat([tab, pd.DataFrame(score_cols)], axis=1)
    log(f"change scores: HLS scored {int(np.isfinite(tab['hls_mean_abs_z']).sum())} points, "
        f"S2 scored {int(np.isfinite(tab['s2_mean_abs_z']).sum())}")

    # ---- flags --------------------------------------------------------------------------
    flags = {}
    flags["veg5_ok"] = veg5_ok.astype(int)
    flags["veg60_ok"] = (tab.vege_frac >= VEG60_MIN).astype(int).values
    hr_cols = [f"HR_{t}" for t in PAPER_TRAITS]; up_cols = [f"upscaled_{t}" for t in PAPER_TRAITS]
    trait_ok = np.isfinite(tab[hr_cols].values).all(axis=1) & (np.nan_to_num(tab[hr_cols].values, nan=-1) >= 0).all(axis=1) \
        & np.isfinite(tab[up_cols].values).all(axis=1) & (np.nan_to_num(tab[up_cols].values, nan=-1) >= 0).all(axis=1)
    flags["trait_ok"] = trait_ok.astype(int)
    out_ok = np.ones(len(tab), bool)
    for t, (lo, hi) in bounds.items():
        v = tab[f"HR_{t}"].values
        out_ok &= ~np.isfinite(v) | ((v >= lo) & (v <= hi))
    flags["outlier_ok"] = out_ok.astype(int)
    # reflectance: bands that are NaN (fused cubes) or zero (EMIT) for EVERY point are the masked
    # water-absorption bands 1320-1440 / 1770-2040 nm (the original modeling dropped them too);
    # they are listed in the summary and ignored. A source is OK for a point if all its remaining bands are finite.
    bad_bands = {}
    refl_all_ok = np.ones(len(tab), bool)
    sources = sorted({re.sub(r"_\d+_nm$", "", c) for c in refl.columns})
    for src in sources:
        cols = [c for c in refl.columns if re.sub(r"_\d+_nm$", "", c) == src]
        allnan = [c for c in cols if (not np.isfinite(refl[c].values).any()) or np.nanmax(np.abs(refl[c].values)) == 0]   # all-NaN or all-zero (EMIT) bands
        good = [c for c in cols if c not in allnan]
        bad_bands[src] = sorted(int(re.search(r"_(\d+)_nm$", c).group(1)) for c in allnan)
        ok_src = np.isfinite(refl[good].values).all(axis=1)
        flags[f"refl_ok_{src}"] = ok_src.astype(int)
        refl_all_ok &= ok_src
    flags["refl_ok"] = refl_all_ok.astype(int)
    flags["keep_main"] = (flags["veg5_ok"].astype(bool) & trait_ok & out_ok & refl_all_ok).astype(int)
    tab = pd.concat([tab, pd.DataFrame(flags)], axis=1)
    summary["all_nan_bands_nm"] = bad_bands
    log("all-NaN band columns per source: " + ", ".join(f"{k}: {len(v)}" for k, v in bad_bands.items()))

    # ---- integrity ----------------------------------------------------------------------
    assert tab.point_id.is_unique
    assert not tab.duplicated(subset=["x", "y"]).any()
    dup_rows = int(tab.drop(columns=["point_id", "x", "y"]).duplicated().sum())
    counts = {k: int(tab[k].sum()) for k in ["veg5_ok", "veg60_ok", "trait_ok", "outlier_ok", "refl_ok", "keep_main"]}
    counts["keep_main_and_veg60"] = int((tab.keep_main & tab.veg60_ok).sum())
    counts["keep_main_in_fusion_area"] = int((tab.keep_main & tab.in_fusion_train_area).sum())
    counts["keep_main_with_hls_score"] = int((tab.keep_main.astype(bool) & np.isfinite(tab.hls_mean_abs_z)).sum())
    counts["keep_main_with_s2_score"] = int((tab.keep_main.astype(bool) & np.isfinite(tab.s2_mean_abs_z)).sum())
    counts["duplicate_value_rows"] = dup_rows
    summary["counts"] = counts
    log("flag counts: " + ", ".join(f"{k}={v}" for k, v in counts.items()))

    tab.to_csv(os.path.join(OUT, "sample_table.csv"), index=False)
    log(f"wrote sample_table.csv: {tab.shape[0]} rows x {tab.shape[1]} columns")

    with open(os.path.join(OUT, "sample_table_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)

    # ---- figure -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.5))
    keep = tab.keep_main.astype(bool)
    axes[0].scatter(tab.x[~keep], tab.y[~keep], s=3, c="#d73027", label=f"dropped ({(~keep).sum()})")
    axes[0].scatter(tab.x[keep], tab.y[keep], s=3, c="#1a9850", label=f"keep_main ({keep.sum()})")
    axes[0].set_title("sample points: kept vs dropped", fontsize=10); axes[0].legend(fontsize=8, markerscale=3)
    fa = tab.in_fusion_train_area.astype(bool)
    axes[1].scatter(tab.x[~fa & keep], tab.y[~fa & keep], s=3, c="#7570b3", label=f"outside fusion footprint ({(~fa & keep).sum()})")
    axes[1].scatter(tab.x[fa & keep], tab.y[fa & keep], s=3, c="#e6ab02", label=f"inside ({(fa & keep).sum()})")
    fx, fy = fusion_poly.exterior.xy; axes[1].plot(fx, fy, "k-", lw=1)
    axes[1].set_title("kept points by fusion-training footprint", fontsize=10); axes[1].legend(fontsize=8, markerscale=3)
    sc = tab.hls_mean_abs_z.values
    m = keep & np.isfinite(sc)
    im = axes[2].scatter(tab.x[m], tab.y[m], s=3, c=np.clip(sc[m], 0, 2), cmap="magma_r")
    axes[2].scatter(tab.x[keep & ~np.isfinite(sc)], tab.y[keep & ~np.isfinite(sc)], s=3, c="0.8", label="no HLS score")
    plt.colorbar(im, ax=axes[2], fraction=0.04, label="HLS mean |z| change")
    axes[2].set_title(f"kept points with interannual change score ({m.sum()})", fontsize=10); axes[2].legend(fontsize=8, markerscale=3, loc="lower right")
    for ax in axes:
        ax.set_aspect("equal"); ax.tick_params(labelsize=7)
    fig.suptitle(f"Clean sample table: {len(tab)} design points, {keep.sum()} pass keep_main "
                 f"(veg5 & trait & outlier & refl)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "Fig_sample_points.png"), dpi=170); plt.close(fig)
    log("done ->", OUT)


if __name__ == "__main__":
    main()
