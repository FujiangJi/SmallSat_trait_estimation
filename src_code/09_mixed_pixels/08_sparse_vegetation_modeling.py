"""Paired validation in mixed EMIT pixels (Fig. 9 and Supplementary Methods S1.7).

Use the two original GIS layers of visually selected mixed cells and vegetated
locations. Do not apply the regional 50% vegetation filter to this sample.
"""
import study_paths as study
from importlib import import_module

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(study.MODELING))
sys.path.insert(0, str(study.SCALE))
data = import_module("03_extract_training_samples")
plsr = import_module("04_PLSR_modeling")
common = import_module("05_PLSR_modeling_60m")

import pyogrio.raw
import rasterio as rio
import shapely


def read_geometry(name):
    folder = data.SITES / "0_sparse_vagetated_area"
    meta, _, wkb, _ = pyogrio.raw.read(folder / f"{name}.shp")
    if meta["crs"] != "EPSG:32611":
        raise ValueError("Expected GIS coordinates in EPSG 32611")
    return shapely.from_wkb(wkb)


def match_sites(ds):
    """Pair by spatial containment. Original point labels are not unique."""
    cells = read_geometry("2_selected_EMIT_points")
    pts = read_geometry("2_selected_HR_points")
    point, cell = shapely.STRtree(cells).query(pts, predicate="within")
    if (len(point) != len(cells) or len(pts) != len(cells)
            or len(set(point)) != len(pts) or len(set(cell)) != len(cells)):
        raise ValueError("Expected one vegetation point per mixed cell")
    xy = shapely.get_coordinates(pts[point[np.argsort(cell)]])
    centers = shapely.get_coordinates(shapely.centroid(cells))
    row, col = data.pixels(ds, centers)
    r, c = data.pixels(ds, xy)
    ids = row * ds.width + col
    if not (np.array_equal(row, r) and np.array_equal(col, c) and len(set(ids)) == len(ids)):
        raise ValueError("Check GIS pairs against the native EMIT grid")
    order = np.argsort(ids)
    return ids[order], xy[order], row[order], col[order]


def extract(out):
    with rio.open(data.image_path("EMIT")) as ds:
        data.check_grid(ds, 60)
        ids, xy, row, col = match_sites(ds)
        grid = ds.transform

    # Each raster has its own affine transform. Extract by geographic location.
    y = np.empty((len(ids), len(data.TRAITS)))
    for k, tr in enumerate(data.TRAITS):
        with rio.open(data.reference(tr, "raw")) as ds:
            data.check_grid(ds, 5)
            y[:, k] = ds.read(1, masked=True).filled(np.nan)[data.pixels(ds, xy)]
    keep = (np.isfinite(y) & (y >= 0)).all(axis=1)
    keep &= y[:, data.TRAITS.index("LWC")] <= 100
    print(f"Retained {keep.sum()} of {len(keep)} visually selected pairs.", flush=True)
    y5 = data.convert_traits(y[keep])
    ids, xy, row, col = ids[keep], xy[keep], row[keep], col[keep]
    y60, n = common.reference_means(grid, row, col)
    pd.DataFrame(dict(emit_cell=ids, hr_x=xy[:, 0], hr_y=xy[:, 1],
                      n_valid_5m=n)).to_csv(out / "paired_sites.csv", index=False)
    spectra = {}
    for name in data.SOURCES:
        print("Extracting", name, flush=True)
        spectra[name] = data.sample_spectra(name, xy)
    np.savez(out / "pairs.npz", ids=ids, y5=y5, y60=y60, **spectra)


def main():
    out = data.OUT / "mixed_pixels"
    out.mkdir(parents=True, exist_ok=True)
    extract(out)
    rows = []
    with np.load(out / "pairs.npz") as d:
        for name in data.SOURCES:
            emit = name == "EMIT"
            rows.extend(plsr.fit_product(name, d[name], d["y60" if emit else "y5"],
                                        d["ids"], out, 60 if emit else 5))
    plsr.summarize(rows, out)


if __name__ == "__main__":
    main()
