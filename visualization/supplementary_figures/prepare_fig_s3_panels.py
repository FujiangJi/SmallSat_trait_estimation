"""Fig. S3 display arrays from the native, verified trait rasters.

Read the mean band at the original resolution. Retain the values delivered by
Matplotlib to its colour normalizer at the final panel resolution. This avoids
loading 12 GB of rasters at once and preserves the scalar data used to color
each panel. Only these display arrays, never the analysis rasters, are reduced.
"""
import study_paths as study
import argparse
import time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
import numpy as np
import pandas as pd
import rasterio as rio

HERE = study.output_dir('7_temporal_revision')
MAPS = HERE/"maps/Fig_S3"
REF = HERE.parent.parent/"2_high_resolution_trait_maps"
DATA = HERE/"figures/Fig_S3/source_data"
SOURCES = ["EMIT", "Planet", "DSSFNET", "MSHFNET", "MSAHFNET", "SSFCNN",
           "TFNET", "CONSSFCNN", "RESTFNET", "MSDCNN", "SSRNET"]
TRAITS = ['chl_area', 'LWC_area', 'LWC', 'LMA', 'lignin', 'cellulose', 'hemicellulose',
          '%C', 'nitrogen', 'phenolics_mg_g', 'phosphorus', 'potassium', 'sulfur']
LABELS = ["Chla+b", "LWC", "LDMC", "LMA", "Lignin", "Cellulose", "Hemicellulose",
          "Carbon", "Nitrogen", "Phenolics", "Phosphorus", "Potassium", "Sulfur"]
TYPES = ["SHIFT-5m","SHIFT-60m"] + SOURCES
# Original GridSpec height at 1000 dpi. The maps have 3720 × 5400 five-metre cells.
PANEL_H = 10000/(13+12*.03)
PANEL_W = PANEL_H*3720/5400
DISPLAY_SIZE = (int(np.ceil(PANEL_H)),int(np.ceil(PANEL_W)))


def file_for(source,i):
    tr=TRAITS[i]
    if source=="SHIFT-5m":
        return REF/f"3_clipped_trait_maps/20220420_{tr}_clipped_exclude_vege.tif"
    if source=="SHIFT-60m":
        return REF/f"4_upscaling_trait_maps/20220420_{tr}_clipped_60m.tif"
    return MAPS/source/f"{LABELS[i]}.tif"


class DisplayValues(Normalize):
    """Record the scalar image passed to the colormap, after antialiasing."""
    def __call__(self, value, clip=None):
        if np.ndim(value)==2:
            self.grid = np.ma.filled(value, np.nan).astype("float32",copy=True)
        return super().__call__(value,clip)


def display_grid(data, bounds, region):
    # Artist, antialiasing and aspect match the original imshow. Geometry
    # uses native map coordinates, including different raster origins.
    fig=Figure(figsize=(PANEL_W/1000,PANEL_H/1000), dpi=1000)
    canvas=FigureCanvasAgg(fig)
    ax=fig.add_axes((0,0,1,1))
    norm=DisplayValues()
    im=ax.imshow(data,cmap="RdYlBu_r",norm=norm,origin="upper",extent=(
        bounds.left,bounds.right,bounds.bottom,bounds.top),interpolation="antialiased",
        interpolation_stage="data")
    ax.set_xlim(region.left,region.right)
    ax.set_ylim(region.bottom,region.top)
    ax.apply_aspect()
    rgba,*_=im.make_image(canvas.get_renderer())
    a=norm.grid
    assert a.shape==DISPLAY_SIZE, (a.shape, DISPLAY_SIZE, bounds)
    # The captured scalars use a bottom-left origin, as in the Agg renderer.
    assert np.isfinite(a).sum()>a.size*.25
    assert np.nanmin(a)>=np.nanmin(data)-.01 and np.nanmax(a)<=np.nanmax(data)+.01
    assert np.array_equal(np.isfinite(a),rgba[:,:,3]>0)
    im.remove()
    fig.clear()
    return a


def panel_file(source):
    return DATA/f"panels_{source}.npz"


def cache_column(source,force):
    result=panel_file(source)
    files=[file_for(source,i) for i in range(len(TRAITS))]
    if (not force and result.exists() and result.stat().st_mtime >
            max(f.stat().st_mtime for f in files)):
        print("Using",result.name,flush=True)
        return
    with rio.open(file_for("SHIFT-5m",0)) as base:
        region=base.bounds
        crs=base.crs
        assert base.shape==(5400,3720) and base.res==(5,5)
    arrays=[]
    stats=[]
    started=time.monotonic()
    for i,(tr,file) in enumerate(zip(TRAITS,files)):
        with rio.open(file) as ds:
            assert ds.crs==crs and ds.res[0]==(60 if source in ["SHIFT-60m","EMIT"] else 5)
            a=ds.read(1)
            if source.startswith("SHIFT-"):
                if source=="SHIFT-5m":
                    a[a<0]=np.nan
                if tr=="LWC":
                    a=100.-a
            else:
                assert ds.descriptions[0]==LABELS[i] and ds.tags()["source"]==source
            assert np.isfinite(a).any()
            finite = a[np.isfinite(a)]
            q1,q3=np.quantile(finite,[.25,.75])
            grid=display_grid(a,ds.bounds,region)
            arrays.append(grid)
            stats.append([ds.res[0],len(finite),q1,q3,np.min(finite),np.max(finite),
                          ds.bounds.left,ds.bounds.top,ds.width,ds.height,np.isfinite(grid).sum()])
    tmp=result.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,source=source,labels=LABELS,traits=TRAITS,grids=np.stack(arrays),
                        stats=stats,extent=[region.left,region.right,region.bottom,region.top])
    tmp.replace(result)
    print("Saved",source,"in",round(time.monotonic()-started,1),"seconds",flush=True)


def summarize():
    records=[]
    for source in TYPES:
        with np.load(panel_file(source)) as z:
            assert list(z["traits"])==TRAITS and list(z["labels"])==LABELS
            for i,(tr,label) in enumerate(zip(TRAITS,LABELS)):
                records.append([source,tr,label,*z["stats"][i]])
    df=pd.DataFrame(records,columns=["source","trait","label","resolution_m","n_finite",
        "q1","q3","min","max","left","top","width","height","display_finite"])
    for col in ["resolution_m","n_finite","width","height","display_finite"]:
        df[col]=df[col].astype(int)
    valid=pd.read_csv(DATA/"map_verification.csv")
    merged=df.merge(valid,on=["source","trait","label"],suffixes=("","_source"))
    assert len(merged)==143
    for col in ["q1","q3","min","max"]:
        np.testing.assert_allclose(merged[col],merged[col+"_source"],atol=1e-7)
    df.to_csv(DATA/"panel_statistics.csv",index=False)
    # Original cell 19 takes the smallest lower fence and largest upper
    # fence among the 13 full-resolution maps separately for each trait.
    limits=[]
    for tr,label in zip(TRAITS,LABELS):
        group=df[df.trait==tr]
        iqr=group.q3-group.q1
        lo=1.02*min(group.q1-1.5*iqr)
        hi=.98*max(group.q3+1.5*iqr)
        assert lo<hi
        limits.append((tr,label,lo,hi))
    pd.DataFrame(limits,columns=["trait","label","vmin","vmax"]).to_csv(
        DATA/"color_limits.csv",index=False)
    print("Verified 169 map panels and 13 color scales.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources",nargs="+",choices=TYPES,default=TYPES)
    p.add_argument("--force",action="store_true")
    args=p.parse_args()
    DATA.mkdir(parents=True,exist_ok=True)
    for name in args.sources:
        cache_column(name,args.force)
    if all(panel_file(src).exists() for src in TYPES) and (DATA/"map_verification.csv").exists():
        summarize()
