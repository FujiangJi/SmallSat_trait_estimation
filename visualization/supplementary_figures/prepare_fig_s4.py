"""Build Fig. S4 from native 5 m references and the verified Fig. S3 maps.

Native calculations are
completed before mapping onto the page. No displayed arrays are used to
calculate errors or quartiles. The 60 m EMIT product is not a 5 m estimate.
"""
import study_paths as study
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
import numpy as np
import pandas as pd
import rasterio as rio
from rasterio.windows import Window

HERE = study.output_dir('7_temporal_revision')
REF = HERE.parent.parent/"2_high_resolution_trait_maps/3_clipped_trait_maps"
PRED = HERE/"maps/Fig_S3"
OUTPUT = HERE/"maps/Fig_S4"
D3 = HERE/"figures/Fig_S3/source_data"
DATA = HERE/"figures/Fig_S4/source_data"
QA = HERE/"qa/Fig_S4"
SOURCES = ["Planet", "DSSFNET", "MSHFNET", "MSAHFNET", "SSFCNN",
           "TFNET", "CONSSFCNN", "RESTFNET", "MSDCNN", "SSRNET"]
TRAITS = ['chl_area', 'LWC_area', 'LWC', 'LMA', 'lignin', 'cellulose', 'hemicellulose',
          '%C', 'nitrogen', 'phenolics_mg_g', 'phosphorus', 'potassium', 'sulfur']
LABELS = ["Chla+b", "LWC", "LDMC", "LMA", "Lignin", "Cellulose", "Hemicellulose",
          "Carbon", "Nitrogen", "Phenolics", "Phosphorus", "Potassium", "Sulfur"]
PANEL_H = 10000/(13+12*.08)
PANEL_W = PANEL_H*3720/5400
PANEL_SHAPE = (int(np.ceil(PANEL_H)),int(np.ceil(PANEL_W)))


def read_reference(tr):
    path=REF/f"20220420_{tr}_clipped_exclude_vege.tif"
    with rio.open(path) as ref:
        assert ref.shape==(5400,3720) and ref.res==(5,5) and ref.crs.to_epsg()==32611
        a=ref.read(1,masked=True).filled(np.nan)
        profile=dict(driver="GTiff",width=ref.width,height=ref.height,transform=ref.transform,
            crs=ref.crs,dtype="float32",count=2,nodata=np.nan,tiled=True,blockxsize=256,
            blockysize=256,compress="zstd",zstd_level=2,predictor=3,interleave="band")
    # Fig. S3 rejects negative raw reference values before converting water to LDMC.
    a[(a<0)|~np.isfinite(a)]=np.nan
    if tr=="LWC":
        a=100.-a
    return a,profile


def read_prediction(name,label,tr,profile):
    """Nearest prediction cell center on the SHIFT grid. No interpolation."""
    with rio.open(PRED/name/f"{label}.tif") as src:
        tags=src.tags()
        assert tags["source"]==name and tags["trait"]==label and tags["trait_field"]==tr
        assert tags["satellite_date"]=="2023-04-22" and tags["reference_date"]=="2022-04-20"
        if label=="LDMC":
            assert tags["conversion"]=="100 minus LWC percent FW"
        assert src.crs==profile["crs"] and src.res==(5,5)
        # Compose the two physical transforms in pixel coordinates. For the
        # current inputs this selects the top-left 5400 × 3720 window, even for
        # PlanetScope, whose original file extends farther east and south.
        m=(~src.transform)*profile["transform"]
        np.testing.assert_allclose([m.a,m.b,m.d,m.e],[1,0,0,1],atol=1e-9)
        w,h=profile["width"],profile["height"]
        c=np.floor(m.a*(np.arange(w)+.5)+m.c).astype(int)
        r=np.floor(m.e*(np.arange(h)+.5)+m.f).astype(int)
        assert np.all(np.diff(c)==1) and np.all(np.diff(r)==1)
        assert c[0]>=0 and r[0]>=0 and c[-1]<src.width and r[-1]<src.height
        assert abs(m.c-c[0])<.5 and abs(m.f-r[0])<.5
        a=src.read(1,window=Window(int(c[0]),int(r[0]),w,h),masked=True).filled(np.nan)
        assert a.shape==(h,w)
        return a, (m.c-c[0])*5, (m.f-r[0])*5


class DisplayValues(Normalize):
    """Keep the numeric values produced by the original antialiased imshow."""
    def __call__(self, value, clip=None):
        if np.ndim(value)==2:
            self.grid=np.ma.filled(value,np.nan).astype("float32",copy=True)
        return super().__call__(value,clip)


def display_array(values,upper):
    fig=Figure(figsize=(PANEL_W/1000,PANEL_H/1000),dpi=1000)
    canvas=FigureCanvasAgg(fig)
    ax=fig.add_axes([0,0,1,1])
    norm=DisplayValues(0,upper)
    # Near-zero positive denominators can lead to large percentages. Retain
    # precision in the renderer, without discarding or winsorizing estimates.
    im=ax.imshow(values.astype("float64"),cmap="YlGnBu",norm=norm,
                 interpolation="antialiased",interpolation_stage="data",origin="upper")
    ax.apply_aspect()
    rgba,*_=im.make_image(canvas.get_renderer())
    grid=norm.grid
    assert grid.shape==PANEL_SHAPE and np.isfinite(grid).mean()>.2
    np.testing.assert_array_equal(np.isfinite(grid),rgba[:,:,3]>0)
    im.remove()
    fig.clear()
    return grid


def write_map(profile,name,label,tr,valid,predicted,reference):
    """Return absolute relative differences after checking the native GeoTIFF."""
    folder=OUTPUT/name
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/f"{label}.tif"
    tmp=path.with_suffix(".tmp.tif")
    p=predicted[valid].astype("float64")
    r=reference[valid].astype("float64")
    assert (r>0).all() and np.isfinite(p).all()
    diff=p-r
    pct=100.*np.abs(diff)/r
    a=np.full(valid.shape,np.nan,dtype="float32")
    b=np.full_like(a,np.nan)
    a[valid]=diff
    b[valid]=pct
    with rio.open(tmp,"w",**profile) as dst:
        dst.update_tags(source=name,trait=label,trait_field=tr,
            reference_date="2022-04-20",satellite_date="2023-04-22",
            reference="SHIFT AVIRIS-NG 5 m",prediction="Fig. S3 mean of 5 x 20 PLSR fits",
            formula="100 * abs(prediction - reference) / reference",
            coverage="positive SHIFT and finite values in all 10 five-metre products for this trait")
        dst.set_band_description(1,"prediction_minus_reference")
        dst.set_band_description(2,"absolute_relative_difference_pct")
        dst.write(a,1)
        dst.write(b,2)
    with rio.open(tmp) as d:
        assert d.transform==profile["transform"] and d.crs==profile["crs"]
        for k,original in enumerate((a,b),start=1):
            stored=d.read(k)
            assert np.array_equal(stored,original,equal_nan=True)
            assert np.array_equal(np.isfinite(stored),valid)
    # A second, equivalent computation at sampled positions tests formula,
    # sign, reference denominator and the order of the GeoTIFF bands.
    row=np.linspace(0,len(r)-1,4096,dtype=int)
    loc=np.flatnonzero(valid)[row]
    np.testing.assert_allclose(a.ravel()[loc],p[row]-r[row],rtol=1e-6,atol=1e-7)
    np.testing.assert_allclose(b.ravel()[loc],np.abs(p[row]/r[row]-1)*100,rtol=1e-6,atol=1e-7)
    tmp.replace(path)
    return b


def process_trait(i):
    start=time.monotonic()
    tr,label=TRAITS[i],LABELS[i]
    ref,profile=read_reference(tr)
    source_check=pd.read_csv(D3/"map_verification.csv").set_index(["source","trait"])
    ref_check=pd.read_csv(D3/"panel_statistics.csv").set_index(["source","trait"])
    valid=np.isfinite(ref)&(ref>0)
    positive=int(valid.sum())
    nonpositive=int((np.isfinite(ref)&(ref<=0)).sum())
    assert positive+nonpositive==int(ref_check.loc[("SHIFT-5m",tr),"n_finite"])
    estimates=[]
    metadata=[]
    for src in SOURCES:
        est,dx,dy=read_prediction(src,label,tr,profile)
        finite=np.isfinite(est)
        assert finite.sum()==int(source_check.loc[(src,tr),"mapped_n"])
        paired=int(np.count_nonzero(finite & (ref>0)))
        metadata.append((int(finite.sum()),paired,dx,dy))
        valid &= finite
        estimates.append(est)
    n=int(valid.sum())
    assert 0<n<=positive and n>0.8*positive
    stats=[]
    percentages=[]
    for j,src in enumerate(SOURCES):
        a=write_map(profile,src,label,tr,valid,estimates[j],ref)
        estimates[j]=None
        vals=a[valid]
        assert len(vals)==n and vals.min()>=0 and np.isfinite(vals).all()
        q1,med,q3=np.percentile(vals,[25,50,75])
        stats.append([src,tr,label,*metadata[j],positive,nonpositive,n,
                      metadata[j][1]-n,vals.min(),q1,med,q3,vals.max(),q3+1.5*(q3-q1)])
        percentages.append(a)
    vmax=.98*max(row[-1] for row in stats)
    assert np.isfinite(vmax) and vmax>0
    frames=[]
    for j,a in enumerate(percentages):
        stats[j].extend([vmax,int(np.count_nonzero(a>vmax))])
        frames.append(display_array(a,vmax))
        percentages[j]=None
    grids=np.stack(frames)
    mask=np.isfinite(grids)
    assert (mask==mask[:1]).all()
    np.savez_compressed(DATA/f"panels_{label}.npz",grids=grids,sources=SOURCES,trait=tr,
        label=label,vmax=vmax,pixel_size_m=5,extent=[0,3720,0,5400],origin="lower")
    df=pd.DataFrame(stats,columns=["source","trait","label","prediction_n","paired_n",
        "grid_offset_x_m","grid_offset_y_m","positive_reference_n","nonpositive_reference_n",
        "common_n","extra_excluded_for_common_support","min_pct","q1_pct","median_pct",
        "q3_pct","max_pct","upper_fence_pct","display_upper_pct","above_scale_n"])
    df.to_csv(QA/f"{label}_checks.csv",index=False)
    print(label,"n",n,"nonpositive references",nonpositive,"display upper",round(vmax,3),
          "time",round(time.monotonic()-start,1),flush=True)


def summarize():
    rows=[pd.read_csv(QA/f"{l}_checks.csv") for l in LABELS]
    df=pd.concat(rows,ignore_index=True)
    assert len(df)==130 and not df.duplicated(["source","trait"]).any()
    assert (df.groupby("trait").common_n.nunique()==1).all()
    df.to_csv(DATA/"map_statistics.csv",index=False)
    df[["trait","label","common_n","display_upper_pct"]].drop_duplicates().to_csv(
        DATA/"color_limits.csv",index=False)
    print("Verified 130 paired map comparisons on 13 trait-specific masks.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--rows",nargs="+",choices=LABELS,default=LABELS)
    args=p.parse_args()
    assert len(args.rows)==len(set(args.rows))
    for d in (OUTPUT,QA,DATA):
        d.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(process_trait,[LABELS.index(l) for l in args.rows]))
    if all((DATA/f"panels_{l}.npz").exists() and (QA/f"{l}_checks.csv").exists() for l in LABELS):
        summarize()
