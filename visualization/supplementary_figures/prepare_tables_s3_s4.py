"""Build Tables S3 and S4 on the full-resolution masks used for Fig. S4.
The archived identifiers S1 and S2 are mapped to S3 and S4 by collect_tables.py.

Apply strict thresholds of <20% and <30% on the same mask for all ten products.
The counts summarize spatial coverage.
"""
import study_paths as study
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import hashlib
import numpy as np
import pandas as pd
import rasterio as rio

HERE = study.output_dir('7_temporal_revision')
MAPS = HERE / "maps/Fig_S4"
META = HERE / "figures/Fig_S4/source_data"
DEST = HERE / "tables/Tables_S1_S2/source_data"
QA = HERE / "qa/Tables_S1_S2"
PRODUCTS = {
    "Planet": "PlanetScope", "DSSFNET": "DSSFNet", "MSHFNET": "MSHFNet",
    "MSAHFNET": "MSAHFNet", "SSFCNN": "SSFCNN", "TFNET": "TFNet",
    "CONSSFCNN": "ConSSFCNN", "RESTFNET": "ResTFNet", "MSDCNN": "MSDCNN", "SSRNET": "SSRNet",
}
TRAITS = ["Chla+b", "LWC", "LDMC", "LMA", "Lignin", "Cellulose", "Hemicellulose",
          "Carbon", "Nitrogen", "Phenolics", "Phosphorus", "Potassium", "Sulfur"]


def count_trait(label):
    rows = []
    mask, grid = None, None
    meta = pd.read_csv(META/"map_statistics.csv").set_index(["label","source"])
    for src, model in PRODUCTS.items():
        record = meta.loc[(label,src)]
        file = MAPS/src/(label + ".tif")
        with rio.open(file) as ds:
            tags = ds.tags()
            assert ds.descriptions[1] == "absolute_relative_difference_pct"
            assert ds.res == (5.,5.) and ds.crs.to_epsg()==32611
            assert tags["source"]==src and tags["trait"]==label and tags["trait_field"]==record.trait
            assert tags["reference_date"]=="2022-04-20" and tags["satellite_date"]=="2023-04-22"
            assert tuple(ds.shape)==(5400,3720)
            if grid is None:
                grid = (ds.crs,ds.transform,ds.shape)
            assert grid==(ds.crs,ds.transform,ds.shape)
            x = ds.read(2)
        valid = np.isfinite(x)
        if mask is None:
            mask = valid
            mask_id = hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()
        assert np.array_equal(mask,valid)
        n = int(valid.sum())
        assert n == int(record.common_n) and n > 0 and not np.any(x<0)
        assert abs(np.count_nonzero(x>record.display_upper_pct)-int(record.above_scale_n))<=np.count_nonzero(x==np.float32(record.display_upper_pct))
        assert np.isclose(np.nanmax(x),record.max_pct,rtol=1e-6)
        row = dict(trait=label,source=src,product=model,n_pixels=n,mask_sha256=mask_id)
        for t in (20,30):
            # All non-finite pixels here are NaN. Apply the thresholds before rounding.
            below = int(np.count_nonzero(x<t))
            equal = int(np.count_nonzero(x==t))
            row[f"n_lt{t}"]=below
            row[f"n_eq{t}"]=equal
            row[f"pct_lt{t}"]=100.*below/n
            assert below+equal<=n
        assert row["n_lt20"]+row["n_eq20"] <= row["n_lt30"]
        rows.append(row)
    print(label,n,"common pixels verified.",flush=True)
    return rows


def main(workers):
    DEST.mkdir(parents=True,exist_ok=True)
    QA.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results=list(pool.map(count_trait,TRAITS))
    data=pd.DataFrame([row for group in results for row in group])
    assert len(data)==130 and not data.duplicated(["trait","source"]).any()
    assert data.groupby('trait').mask_sha256.nunique().eq(1).all()
    size=pd.read_csv(META/"color_limits.csv").set_index("label").common_n
    assert all(r.n_pixels==size.loc[r.trait] for r in data.itertuples())
    out_cols=["trait","source","product","n_pixels","n_lt20","n_eq20","pct_lt20",
              "n_lt30","n_eq30","pct_lt30","mask_sha256"]
    data[out_cols].to_csv(DEST/"pixel_counts.csv",index=False)
    for i,t in enumerate((20,30),1):
        wide=data.pivot(index="trait",columns="product",values=f"pct_lt{t}").loc[TRAITS,list(PRODUCTS.values())]
        wide.insert(0,"Pixels",size.loc[TRAITS].astype(int))
        wide.index.name="Trait"
        wide.to_csv(DEST/f"Table_S{i}.csv", float_format="%.2f")
        diffs=wide.iloc[:,2:].sub(wide.PlanetScope,axis=0)
        diffs.to_csv(DEST/f"S{i}_difference_vs_PlanetScope_pp.csv",float_format="%.8f")
        print("Threshold",t,"comparisons above baseline",int((diffs>0).sum().sum()),
              "median difference (pp)",float(np.median(diffs.values)),
              "tie counts at cutoff",int(data[f"n_eq{t}"].sum()),flush=True)
        print(wide.to_string(float_format=lambda x:f"{x:.2f}"),flush=True)
    print("Computed and verified 260 percentages from the native 5 m maps.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=3)
    main(p.parse_args().workers)
