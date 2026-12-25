"""Apply the original-resolution PLSR ensembles from 04 (Fig. S3).

The output slope and intercept are averages of 100 fits per product and trait.
Full-scene predictions include calibration sites. Do not use the refits from
05 to produce these maps. Set SMALLSAT_OUTPUT to the same location as in 04.
"""
import study_paths as study
from contextlib import ExitStack
from importlib import import_module

import numpy as np

import sys
sys.path.insert(0, str(study.MODELING))
data = import_module("03_extract_training_samples")
import rasterio as rio
from rasterio.warp import Resampling, reproject
from rasterio.windows import Window


def transfer_mask(ds, source):
    """Transfer the archived LMA footprint to the product's output grid."""
    kind = "coarse" if source == "EMIT" else "masked"
    with rio.open(data.reference("LMA", kind)) as ref:
        src = np.isfinite(ref.read(2)).astype("uint8")
        dst = np.zeros(ds.shape, dtype="uint8")
        reproject(src, dst, src_transform=ref.transform, src_crs=ref.crs,
                  dst_transform=ds.transform, dst_crs=ds.crs, resampling=Resampling.nearest)
    return dst.astype(bool)


def map_source(source):
    folder = data.OUT / "maps" / source
    folder.mkdir(parents=True, exist_ok=True)
    with np.load(data.OUT / "original" / f"{source}_weights.npz") as fit:
        if list(fit["traits"]) != data.LABELS or str(fit["source"]) != source:
            raise ValueError("Incorrect product or trait order in the fitted model")
        slope, intercept = fit["slope"], fit["intercept"]
    print("Mapping", source, flush=True)
    with rio.open(data.image_path(source)) as ds, ExitStack() as stack:
        idx = data.band_indices(ds, source)
        use = transfer_mask(ds, source)
        profile = dict(driver="GTiff", width=ds.width, height=ds.height, count=1,
                       dtype="float32", tiled=True, blockxsize=256, blockysize=256,
                       compress="deflate", predictor=3, nodata=np.nan,
                       crs=ds.crs, transform=ds.transform)
        outputs = []
        for tr, label in zip(data.TRAITS, data.LABELS):
            dst = stack.enter_context(rio.open(folder / f"{label}.tif", "w", **profile))
            dst.set_band_description(1, label)
            dst.update_tags(source=source, trait=label, trait_field=tr, satellite_date="2023-04-22",
                            reference_date="2022-04-20", reference_m=ds.res[0],
                            model="mean of five split ensembles of 20 PLSR fits",
                            conversion="100 minus LWC percent FW" if tr == "LWC" else "none")
            outputs.append(dst)
        # Read the pixel-interleaved cubes in strips. Only cast valid spectra
        # to double precision for the regression. Write each output once.
        for j in range(0, ds.height, 48):
            h = min(48, ds.height - j)
            win = Window(0, j, ds.width, h)
            m = use[j:j + h]
            pred = np.full((len(outputs), h, ds.width), np.nan, dtype="float32")
            if m.any():
                cube = np.empty((h, ds.width, ds.count), dtype="float32")
                ds.read(window=win, out=cube.transpose(2, 0, 1))
                x = np.ascontiguousarray(cube[m][:, idx], dtype=np.float64)
                keep = np.isfinite(x).all(axis=1) & (x != 0).any(axis=1)
                y = np.full((len(x), len(outputs)), np.nan, dtype="float32")
                y[keep] = x[keep] @ slope + intercept
                pred[:, m] = y.T
            for k, dst in enumerate(outputs):
                dst.write(pred[k], 1, window=win)


if __name__ == "__main__":
    for name in data.SOURCES:
        map_source(name)
