"""Refit all 11 products on the native 60 m EMIT grid (Fig. 4b).

Run after 03 and 04. Use all 144 subpixels for reflectance and the common
vegetated subset for the reference. Map-level aggregation is in script 07.
"""
import study_paths as study
from importlib import import_module

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(study.MODELING))
data = import_module("03_extract_training_samples")
import rasterio as rio
from rasterio.windows import Window

plsr = import_module("04_PLSR_modeling")


def footprint(ds, grid, row, col):
    """Indices of the 12 by 12 pixel centers in each native EMIT footprint."""
    data.check_grid(ds, 5)
    t = ds.transform
    top = np.ceil((t.f - grid.f + 60 * row) / 5 - 0.5).astype(int)
    left = np.ceil((grid.c + 60 * col - t.c) / 5 - 0.5).astype(int)
    if top.min() < 0 or left.min() < 0 or (top + 12 > ds.height).any() or (left + 12 > ds.width).any():
        raise ValueError(f"Incomplete EMIT footprint on {ds.name}")
    return top, left


def reference_means(grid, row, col):
    y = np.empty((len(row), 144, len(data.TRAITS)), dtype=float)
    for k, tr in enumerate(data.TRAITS):
        with rio.open(data.reference(tr)) as ds:
            top, left = footprint(ds, grid, row, col)
            r = top[:, None, None] + np.arange(12)[None, :, None]
            c = left[:, None, None] + np.arange(12)[None, None, :]
            y[:, :, k] = ds.read(1, masked=True).filled(np.nan)[r, c].reshape(len(row), 144)
    valid = np.isfinite(y).all(axis=2) & (y >= 0).all(axis=2)
    y = data.convert_traits(y)
    valid &= (y > 0).all(axis=2)
    count = valid.sum(axis=1)
    if np.any(count == 0):
        raise ValueError("At least one selected cell has no valid reference pixels")
    y[~valid] = 0.0
    return y.sum(axis=1) / count[:, None], count


def mean_spectra(source, grid, row, col):
    with rio.open(data.image_path(source)) as ds:
        idx = data.band_indices(ds, source)
        top, left = footprint(ds, grid, row, col)
        x = np.empty((len(row), len(idx)), dtype=np.float64)
        # Read in strips to keep only a small part of each fused cube in memory.
        for j in range(int(top.min()), int(top.max()) + 1, 48):
            ix = np.flatnonzero((top >= j) & (top < j + 48))
            if not len(ix):
                continue
            h = int(top[ix].max()) + 12 - j
            cube = np.empty((h, ds.width, ds.count), dtype=np.float32)
            ds.read(window=Window(0, j, ds.width, h), out=cube.transpose(2, 0, 1))
            r = top[ix, None, None] - j + np.arange(12)[None, :, None]
            c = left[ix, None, None] + np.arange(12)[None, None, :]
            pixels = cube[r, c].reshape(len(ix), 144, ds.count)[:, :, idx]
            x[ix] = pixels.mean(axis=1, dtype=np.float64)
    return x


def main():
    out = data.OUT / "common_60m"
    out.mkdir(parents=True, exist_ok=True)
    with np.load(data.OUT / "samples.npz") as samples:
        ids, xy, emit = samples["ids"], samples["xy"], samples["EMIT"]
    with rio.open(data.image_path("EMIT")) as ds:
        data.check_grid(ds, 60)
        grid = ds.transform
        row, col = data.pixels(ds, xy)
        if len(np.unique(row * ds.width + col)) != len(ids):
            raise ValueError("Expected one study location per EMIT cell")
    y, count = reference_means(grid, row, col)
    pd.DataFrame(dict(point_id=ids, row=row, col=col, n_valid=count)).to_csv(
        out / "footprints.csv", index=False)
    rows = []
    for name in data.SOURCES:
        x = emit if name == "EMIT" else mean_spectra(name, grid, row, col)
        rows.extend(plsr.fit_product(name, x, y, ids, out, 60))
    plsr.summarize(rows, out)


if __name__ == "__main__":
    main()
