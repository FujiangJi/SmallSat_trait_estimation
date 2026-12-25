"""Map the verified full-sample PLSR ensembles on their native grids for Fig. S3.

Input reflectances stay on the acquisition grids. Only the coverage mask is
transferred by pixel center. The maps are full-scene estimates, not held-out data.
"""
import study_paths as study
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import numpy as np
import pandas as pd
import rasterio as rio
from rasterio.windows import Window
from rasterio.warp import reproject, Resampling

HERE = study.output_dir('7_temporal_revision')
ROOT = HERE.parent.parent
IMG = ROOT / "1_imagery_data"
REF = ROOT / "2_high_resolution_trait_maps"
MAPS = HERE / "maps/Fig_S3"
DATA = HERE / "figures/Fig_S3/source_data"
CACHE = HERE / "cache/Fig_S3"
SOURCES = ["EMIT", "Planet", "DSSFNET", "MSHFNET", "MSAHFNET", "SSFCNN",
           "TFNET", "CONSSFCNN", "RESTFNET", "MSDCNN", "SSRNET"]
TRAITS = ['chl_area', 'LWC_area', 'LWC', 'LMA', 'lignin', 'cellulose', 'hemicellulose',
          '%C', 'nitrogen', 'phenolics_mg_g', 'phosphorus', 'potassium', 'sulfur']
LABELS = ["Chla+b", "LWC", "LDMC", "LMA", "Lignin", "Cellulose", "Hemicellulose",
          "Carbon", "Nitrogen", "Phenolics", "Phosphorus", "Potassium", "Sulfur"]


def image_path(name):
    if name == "EMIT":
        return IMG/"EMIT_L2A_RFL_20230422_clipped_resampled.tif"
    if name == "Planet":
        return IMG/"PlanetScope_RFL_20230422_clipped_resampled.tif"
    raw = {"MSHFNET":"Fusion3", "MSAHFNET":"Fusion5"}.get(name,name)
    return IMG/"1_fused_imagery"/f"{raw}_model_fused_imagery.tif"


def transfer_mask(ds, name):
    # Original map footprint from the valid second band of LMA at each scale.
    if name == "EMIT":
        file = REF/"4_upscaling_trait_maps/20220420_LMA_clipped_60m.tif"
    else:
        file = REF/"3_clipped_trait_maps/20220420_LMA_clipped_exclude_vege.tif"
    with rio.open(file) as ref:
        assert ref.crs == ds.crs and ref.res == ds.res
        src = np.isfinite(ref.read(2)).astype("uint8")
        dst = np.zeros(ds.shape,dtype="uint8")
        reproject(src,dst,src_transform=ref.transform,src_crs=ref.crs,
                  dst_transform=ds.transform,dst_crs=ds.crs,resampling=Resampling.nearest)
        shift = ds.transform.f-ref.transform.f
    return dst.astype(bool),shift


def map_source(name):
    start = time.monotonic()
    path = image_path(name)
    out = MAPS/name
    out.mkdir(exist_ok=True,parents=True)
    with np.load(CACHE/f"{name}_weights.npz") as w:
        assert list(w["traits"]) == TRAITS
        B,A,xy,expected = (w[z] for z in ("slope","intercept","xy","expected"))
        bands=list(w["bands"])
    with rio.open(path) as ds:
        if name == "Planet":
            nm=[443,490,531,565,610,665,705,865]
            assert ds.count==8
        else:
            nm=[int(d.split()[0]) for d in ds.descriptions]
            assert nm == list(range(400,2401,10))
        idx = [nm.index(int(c.split("_")[-2])) for c in bands]
        assert len(set(idx)) == len(B)
        use,shift = transfer_mask(ds,name)
        rows,cols = ds.index(xy[:,0],xy[:,1])
        rows,cols = np.array(rows), np.array(cols)
        assert (rows>=0).all() and (rows<ds.height).all() and (cols>=0).all() and (cols<ds.width).all()
        profile = dict(driver="GTiff",width=ds.width,height=ds.height,count=1,dtype="float32",
            tiled=True,blockxsize=256,blockysize=256,compress="zstd",zstd_level=3,predictor=3,
            nodata=np.nan,crs=ds.crs,transform=ds.transform)
        pred = np.full((len(TRAITS),ds.height,ds.width),np.nan,dtype=np.float32)
        sampled = np.full_like(expected,np.nan)
        n_missing,n_zero = 0,0
        print("Start",name,path.name,ds.shape,flush=True)
        # Input strips are pixel interleaved. Read all bands once per strip.
        for j in range(0, ds.height, 48):
            h=min(48,ds.height-j)
            win=Window(0,j,ds.width,h)
            cube=np.empty((h,ds.width,ds.count),dtype="float32")
            ds.read(window=win,out=cube.transpose(2,0,1))
            sel=(rows>=j)&(rows<j+h)
            if np.any(sel):
                x = cube[rows[sel]-j,cols[sel]][:,idx].astype("float64")
                sampled[sel]=x@B + A
            m=use[j:j+h]
            if not m.any():
                continue
            x=np.ascontiguousarray(cube[m][:,idx],dtype=np.float64)
            finite=np.isfinite(x).all(axis=1)
            zero=(x==0).all(axis=1)
            keep=finite & ~zero
            n_missing+=int((~finite).sum())
            n_zero+=int(zero.sum())
            y=np.full((len(x),len(TRAITS)),np.nan,dtype="float32")
            # Double precision matters for the near-collinear PlanetScope bands.
            y[keep]=x[keep]@B+A
            pred[:,j:j+h,:][:,m]=y.T
        np.testing.assert_allclose(sampled,expected,atol=1e-5,rtol=1e-8)
        good=np.isfinite(pred[0,rows,cols])
        np.testing.assert_allclose(pred[:,rows[good],cols[good]].T,expected[good],atol=2e-5,rtol=1e-7)
        err=np.max(abs(sampled-expected),axis=0)
        assert np.isfinite(pred[0]).sum()==use.sum()-n_missing-n_zero
        pixel_size=ds.res[0]

    records=[]
    for n,(tr,label) in enumerate(zip(TRAITS,LABELS)):
        f=out/f"{label}.tif"
        p=f.with_suffix(".tmp.tif")
        with rio.open(p,"w",**profile) as dst:
            dst.set_band_description(1,label)
            dst.update_tags(source=name,trait=label,satellite_date="2023-04-22",
                reference_date="2022-04-20",reference_m=pixel_size,
                model="mean of five split ensembles of 20 PLSR fits",
                trait_field=tr,conversion="100 minus LWC percent FW" if tr=="LWC" else "none")
            dst.write(pred[n],1)
        with rio.open(p) as ds:
            a=ds.read(1)
            np.testing.assert_array_equal(a,pred[n])
            assert ds.transform == profile["transform"]
        p.replace(f)
        valid=a[np.isfinite(a)]
        q=np.percentile(valid,[0,1,25,50,75,99,100])
        records.append([name,path.name,tr,label,pixel_size,shift,int(use.sum()),n_missing,n_zero,
                        len(valid),len(sampled),good.sum(),err[n],*q,int((valid<0).sum())])
    frame=pd.DataFrame(records, columns=["source","input","trait","label","pixel_m",
        "origin_dy_vs_reference_m","mask_n","invalid_spectra","zero_spectra","mapped_n",
        "tested_locations","tested_in_mask","max_abs_error_at_locations",
        "min","p01","q1","median","q3","p99","max","negative_n"])
    frame.to_csv(out/"map_checks.csv",index=False)
    print("Done",name,"valid",len(valid),"matched",good.sum(),"max err",err.max(),
          "seconds",round(time.monotonic()-start,1),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--sources",nargs="+",choices=SOURCES,default=SOURCES)
    args=parser.parse_args()
    assert len(set(args.sources))==len(args.sources)
    with rio.Env(GDAL_CACHEMAX=128*1024**2), ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(map_source,args.sources))
    files=[MAPS/model/"map_checks.csv" for model in SOURCES]
    if all(f.exists() for f in files):
        full=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
        assert len(full)==143 and full.tested_locations.eq(19152).all()
        full.to_csv(DATA/"map_verification.csv",index=False)
        print("Verified",len(full),"maps",flush=True)


if __name__=="__main__":
    main()
