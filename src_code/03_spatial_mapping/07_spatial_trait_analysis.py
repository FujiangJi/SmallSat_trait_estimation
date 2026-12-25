"""Compare complete trait maps at 5 m and 60 m, and five selected pixels.

Figures 5–8 and S5–S15, Tables S3 and S4. These descriptive comparisons include
calibration locations. Held-out metrics from 04 and 05 are kept separate.
Input for the five windows: 9_trait_maps_analysis/EMIT_trait_points_final.csv
with columns X, Y and id (centers on the native EMIT grid, EPSG 32611).
"""
import study_paths as study
from importlib import import_module

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(study.MODELING))
data = import_module("03_extract_training_samples")
plsr = import_module("04_PLSR_modeling")
import rasterio as rio
from rasterio.windows import Window


def indices(transform, shape, grid):
    """Native EMIT row and column containing each fine-grid center."""
    ys = transform.f - 5 * (np.arange(shape[0]) + 0.5)
    xs = transform.c + 5 * (np.arange(shape[1]) + 0.5)
    return np.floor((grid.f - ys) / 60).astype(int), np.floor((xs - grid.c) / 60).astype(int)


def local_metrics(label, points, grid, transform, ref, emit, fused):
    # The selected locations are EMIT centers. Each contains 12 by 12 pairs.
    xy = points[["X", "Y"]].to_numpy()
    er, ec = rio.transform.rowcol(grid, xy[:, 0], xy[:, 1])
    centers = np.array(rio.transform.xy(grid, er, ec)).T
    np.testing.assert_allclose(centers, xy, rtol=0, atol=1e-6)
    u, v = np.meshgrid((np.arange(12) - 5.5) * 5, (5.5 - np.arange(12)) * 5)
    for k, point in enumerate(points.id):
        rr, cc = rio.transform.rowcol(transform, xy[k, 0] + u.ravel(), xy[k, 1] + v.ravel())
        y, p = ref[rr, cc].astype(float), fused[rr, cc].astype(float)
        if not (np.isfinite(y).all() and np.isfinite(p).all()):
            raise ValueError(f"Missing {label} observations at point {point}")
        yield dict(trait=label, point=point, n=len(y), EMIT=emit[er[k], ec[k]],
                   SHIFT_range=np.ptp(y), ConSSFCNN_range=np.ptp(p), **plsr.metrics(y, p))


def analyze(tr, label, points, maps):
    print("Comparing", label, flush=True)
    with rio.open(maps / "EMIT" / f"{label}.tif") as ds:
        data.check_grid(ds, 60)
        emit = ds.read(1, masked=True).filled(np.nan)
        grid = ds.transform
    with rio.open(data.reference(tr)) as ds:
        data.check_grid(ds, 5)
        ref = ds.read(1, masked=True).filled(np.nan)
        transform = ds.transform
    ref[ref < 0] = np.nan
    if tr == "LWC":
        ref = 100 - ref
    rr, cc = indices(transform, ref.shape, grid)
    if rr.min() < 0 or cc.min() < 0 or rr.max() >= emit.shape[0] or cc.max() >= emit.shape[1]:
        raise ValueError("The EMIT image does not cover the reference grid")
    valid = np.isfinite(ref) & (ref > 0)
    fine = {}
    for source in data.SOURCES[1:]:
        with rio.open(maps / source / f"{label}.tif") as ds:
            data.check_grid(ds, 5)
            yy, xx = indices(ds.transform, ref.shape, grid)
            if not (np.array_equal(yy, rr) and np.array_equal(xx, cc)
                    and abs(ds.transform.c - transform.c) < 2.5
                    and abs(ds.transform.f - transform.f) < 2.5):
                raise ValueError(f"Check 5 m pixel alignment for {source}")
            a = ds.read(1, window=Window(0, 0, ref.shape[1], ref.shape[0]), masked=True)
            fine[source] = a.filled(np.nan)
            valid &= np.isfinite(fine[source])
    local = list(local_metrics(label, points, grid, transform, ref, emit, fine["CONSSFCNN"]))
    group = (rr[:, None] * emit.shape[1] + cc[None, :])[valid]
    count = np.bincount(group, minlength=emit.size).reshape(emit.shape)
    common = (count > 0) & np.isfinite(emit)
    n = count[common]

    def aggregate(a):
        sums = np.bincount(group, weights=a, minlength=emit.size)
        return sums.reshape(emit.shape)[common] / n

    observed = ref[valid].astype(float)
    reference60 = aggregate(observed)
    stats, coverage = [], []
    for source in data.SOURCES:
        if source == "EMIT":
            yhat = emit[common].astype(float)
        else:
            p = fine[source][valid].astype(float)
            # Keep all positive denominators, including those close to zero.
            # Table counts were made on the float32 relative-difference rasters.
            diff = (100 * np.abs(p - observed) / observed).astype(np.float32)
            coverage.append(dict(trait=label, source=source, n_pixels=len(p),
                                 pct_lt20=100 * np.mean(diff < 20), pct_lt30=100 * np.mean(diff < 30)))
            yhat = aggregate(p)
        stats.append(dict(trait=label, source=source, n=len(n), **plsr.metrics(reference60, yhat)))
    return stats, coverage, local


def main():
    points = pd.read_csv(data.ROOT / "9_trait_maps_analysis/EMIT_trait_points_final.csv",
                         usecols=["X", "Y", "id"]).sort_values("id")
    if points.id.tolist() != [1, 2, 3, 4, 5]:
        raise ValueError("Expected the five study locations")
    out = data.OUT / "spatial"
    out.mkdir(parents=True, exist_ok=True)
    results = [analyze(tr, label, points, data.OUT / "maps")
               for tr, label in zip(data.TRAITS, data.LABELS)]
    for i, name in enumerate(["map_metrics_60m", "relative_differences_5m", "point_metrics"]):
        pd.DataFrame([row for result in results for row in result[i]]).to_csv(
            out / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
