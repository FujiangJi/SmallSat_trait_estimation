"""Extract the common 5 m and original 60 m training set (Methods 2.3.2, S1.4).

Set SMALLSAT_ROOT to the directory containing 1_imagery_data/ and
2_high_resolution_trait_maps/. SMALLSAT_OUTPUT defaults to ROOT/primary_results.
Inputs are the prepared images (01), the reference layers (02), and the
original candidate points. Keep their feature order to reproduce the splits.
Use scripts 03 to 08 for the compact example. For the full study use build_sample_table.py.
"""
import study_paths as study
import os
from pathlib import Path

import numpy as np
import pandas as pd
# Prefer the projection database shipped with Rasterio when using binary wheels.
from importlib.util import find_spec
import pyproj
_bundle = Path(find_spec("rasterio").origin).parent / "proj_data"
if (_bundle / "proj.db").is_file():
    os.environ.pop("PROJ_LIB", None)
    os.environ["PROJ_DATA"] = str(_bundle)
else:
    os.environ.setdefault("PROJ_DATA", pyproj.datadir.get_data_dir())
import pyogrio.raw
import rasterio as rio
import shapely

ROOT = study.WORK
OUT = Path(os.environ.get("SMALLSAT_OUTPUT", ROOT / "primary_results")).expanduser().resolve()
IMG = ROOT / "1_imagery_data"
REF = ROOT / "2_high_resolution_trait_maps"
SITES = REF / "5_extract_training_samples"
TRAITS = ["chl_area", "LWC_area", "LWC", "LMA", "lignin", "cellulose", "hemicellulose",
          "%C", "nitrogen", "phenolics_mg_g", "phosphorus", "potassium", "sulfur"]
LABELS = ["Chla+b", "LWC", "LDMC", "LMA", "Lignin", "Cellulose", "Hemicellulose",
          "Carbon", "Nitrogen", "Phenolics", "Phosphorus", "Potassium", "Sulfur"]
SOURCES = ["EMIT", "Planet", "DSSFNET", "MSHFNET", "MSAHFNET", "SSFCNN", "TFNET",
           "CONSSFCNN", "RESTFNET", "MSDCNN", "SSRNET"]
PLANET_WVL = [443, 490, 531, 565, 610, 665, 705, 865]
WVL = np.arange(400, 2401, 10)
KEEP = ~(((WVL >= 1320) & (WVL <= 1440)) | ((WVL >= 1770) & (WVL <= 2040)))


def image_path(name):
    if name == "EMIT":
        return IMG / "EMIT_L2A_RFL_20230422_clipped_resampled.tif"
    if name == "Planet":
        return IMG / "PlanetScope_RFL_20230422_clipped_resampled.tif"
    raw = {"MSHFNET": "Fusion3", "MSAHFNET": "Fusion5"}.get(name, name)
    return IMG / "1_fused_imagery" / f"{raw}_model_fused_imagery.tif"


def reference(trait, kind="masked"):
    folder, suffix = {
        "raw": ("3_clipped_trait_maps", ""),
        "masked": ("3_clipped_trait_maps", "_exclude_vege"),
        "coarse": ("4_upscaling_trait_maps", "_60m"),
    }[kind]
    return REF / folder / f"20220420_{trait}_clipped{suffix}.tif"


def check_grid(ds, size):
    if ds.crs is None or ds.crs.to_epsg() != 32611 or ds.res != (size, size):
        raise ValueError(f"Expected {size} m pixels in EPSG 32611 for {ds.name}")
    if ds.transform.b or ds.transform.d or ds.transform.e >= 0:
        raise ValueError(f"Expected a north-up raster for {ds.name}")


def band_indices(ds, source):
    """Zero-based band indices for the PLSR, in wavelength order."""
    check_grid(ds, 60 if source == "EMIT" else 5)
    if source == "Planet" and ds.count == 8:
        return np.arange(8)
    if list(ds.descriptions) != [f"{w} nm" for w in WVL]:
        raise ValueError(f"Check band descriptions and order for {ds.name}")
    return np.flatnonzero(KEEP)


def pixels(ds, xy):
    r, c = rio.transform.rowcol(ds.transform, xy[:, 0], xy[:, 1])
    r, c = np.asarray(r), np.asarray(c)
    if r.min() < 0 or c.min() < 0 or r.max() >= ds.height or c.max() >= ds.width:
        raise ValueError(f"Locations fall outside {ds.name}")
    return r, c


def sample_spectra(source, xy):
    """Read the occupied rows of the pixel-interleaved cubes once each."""
    with rio.open(image_path(source)) as ds:
        idx = band_indices(ds, source)
        r, c = pixels(ds, xy)
        data = np.empty((len(xy), len(idx)), dtype=np.float64)
        for row in np.unique(r):
            take = np.flatnonzero(r == row)
            block = ds.read(window=rio.windows.Window(0, int(row), ds.width, 1))
            data[take] = block[:, 0, c[take]].T[:, idx]
        if ds.nodata is not None:
            data[data == ds.nodata] = np.nan
    return data


def convert_traits(y):
    # SHIFT LWC_area is reported as LWC. LWC (% fresh mass) gives LDMC.
    result = y.copy()
    result[..., TRAITS.index("LWC")] = 100 - y[..., TRAITS.index("LWC")]
    return result


def extract_reference(xy, fraction):
    y5 = np.empty((len(xy), len(TRAITS)))
    y60 = np.empty_like(y5)
    keep = fraction >= 0.50
    for k, tr in enumerate(TRAITS):
        with rio.open(reference(tr)) as ds:
            check_grid(ds, 5)
            a = ds.read(1, masked=True).filled(np.nan)
            lo, hi = np.percentile(a[np.isfinite(a) & (a > 0)], [0.5, 99.5])
            y5[:, k] = a[pixels(ds, xy)]
        with rio.open(reference(tr, "coarse")) as ds:
            check_grid(ds, 60)
            y60[:, k] = ds.read(1, masked=True).filled(np.nan)[pixels(ds, xy)]
        keep &= (y5[:, k] >= lo) & (y5[:, k] <= hi)
    for y in (y5, y60):
        keep &= (np.isfinite(y) & (y >= 0)).all(axis=1)
    return convert_traits(y5), convert_traits(y60), keep


def main():
    meta, _, geom, attr = pyogrio.raw.read(SITES / "2_extracted_points_filter.shp")
    if meta["crs"] != "EPSG:32611":
        raise ValueError("Sampling points must be in EPSG 32611")
    xy = shapely.get_coordinates(shapely.from_wkb(geom))
    fraction = attr[list(meta["fields"]).index("Z")].astype(float)
    if len(np.unique(xy, axis=0)) != len(xy):
        raise ValueError("Duplicate coordinates")
    y5, y60, keep = extract_reference(xy, fraction)
    spectra = {}
    for source in SOURCES:
        print("Extracting", source, flush=True)
        x = sample_spectra(source, xy)
        keep &= np.isfinite(x).all(axis=1)
        spectra[source] = x
    ids = np.flatnonzero(keep)
    print(f"Selected {len(ids):,} of {len(xy):,} candidate sites")
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(point_id=ids, x=xy[ids, 0], y=xy[ids, 1],
                      vegetation_fraction=fraction[ids])).to_csv(OUT / "sites.csv", index=False)
    # The original EMIT reference grid (Fig. S2) differs from the native
    # EMIT grid used to refit all products in script 05 (Fig. 4b).
    np.savez(OUT / "samples.npz", ids=ids, xy=xy[ids], traits=LABELS,
             y5=y5[ids], y60=y60[ids], **{name: x[ids] for name, x in spectra.items()})


if __name__ == "__main__":
    main()
