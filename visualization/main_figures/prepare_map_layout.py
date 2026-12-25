"""Prepare the original map display geometry, leaving all current quantitative arrays intact.
Run after prepare_fig_maps.py. The display region uses the extent between the
first and last raster coordinates from the submitted map script. The EMIT view
omits only two empty trailing rows. No scientific samples are resampled here.
"""
import study_paths as study
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import rasterio as rio
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import Normalize

HERE=study.output_dir('7_temporal_revision')
BASE=HERE/"figures/Fig_6_8_S6_S15/source_data"
NUMBERS=["6","7","8","S6","S7","S8","S9","S10","S11","S12","S13","S14","S15"]
FIELDS=["LMA","nitrogen","phenolics_mg_g","chl_area","LWC_area","LWC","lignin","cellulose",
        "hemicellulose","%C","phosphorus","potassium","sulfur"]

def view(arr,vmin,vmax):
    # Prepare display colors with the same antialiasing and UTM aspect as the submitted imshow.
    fig=Figure(figsize=(2.5,5.),dpi=1000)
    canvas=FigureCanvasAgg(fig)
    ax=fig.add_axes([0,0,1,1])
    height,width=arr.shape
    art=ax.imshow(arr,cmap="RdYlBu_r",origin="upper",aspect="equal",
                  interpolation="antialiased",vmin=vmin,vmax=vmax,extent=(0,width-1,0,height-1))
    ax.apply_aspect()
    rgba=art.make_image(canvas.get_renderer())[0][::-1]
    result=rgba[:,:,:3].copy()
    result[rgba[:,:,3]==0]=255
    assert result.shape[1]==2500 and result.shape[0]==3630,result.shape
    art.remove()
    fig.clear()
    return result

def make(job):
    number,dest=job
    name="Fig_"+number
    field=FIELDS[NUMBERS.index(number)]
    with np.load(BASE/(name+".npz")) as z:
        d={k:z[k] for k in z.files if k not in ("rgb","map_extent")}
    trait=str(d["trait"])
    rgb=[]
    ext=[]
    paths=[HERE.parent.parent/"2_high_resolution_trait_maps/3_clipped_trait_maps"/
           f"20220420_{field}_clipped_exclude_vege.tif",
           HERE/"maps/Fig_S3/EMIT"/(trait+".tif"),HERE/"maps/Fig_S3/CONSSFCNN"/(trait+".tif")]
    for j,path in enumerate(paths):
        with rio.open(path) as ds:
            tr=ds.transform
            arr=ds.read(1,masked=True).filled(np.nan)
            if j==0:
                arr[arr<0]=np.nan
                if trait=="LDMC": arr=100.-arr
            if j==1:
                assert arr.shape==(453,311) and not np.isfinite(arr[451:]).any()
                arr=arr[:451]
            else:
                assert arr.shape==(5400,3720)
            h,w=arr.shape
            assert tr.b==tr.d==0 and tr.a==-tr.e
            lim=(tr.c,tr.c+(w-1)*tr.a,tr.f+(h-1)*tr.e,tr.f)
            ext.append(lim)
            rgb.append(view(arr,*d["limits"]))
            del arr
    target=dest/(name+".npz")
    tmp=target.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,**d,rgb=np.stack(rgb),map_extent=np.array(ext))
    with np.load(tmp) as result:
        for key in d:
            np.testing.assert_array_equal(result[key],d[key])
    tmp.replace(target)
    print(name,trait,"unchanged samples and fits",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=BASE)
    p.add_argument("--figures",nargs="+",choices=NUMBERS,default=NUMBERS)
    p.add_argument("--workers",type=int,default=2)
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(make,[(n,args.out) for n in args.figures]))
