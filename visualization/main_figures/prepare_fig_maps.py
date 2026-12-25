"""Read full-resolution trait rasters and the original five EMIT centers.
Construct regional display arrays, within-cell samples and pointwise OLS fits.
All numerical summaries use native inputs, independent of the regional rendering.
"""
import study_paths as study
from pathlib import Path
import argparse,struct
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import rasterio as rio
from rasterio.windows import Window
from scipy.stats import linregress
import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import Normalize

HERE=study.output_dir('7_temporal_revision')
ROOT=HERE.parent.parent
POINTS=ROOT/"9_trait_maps_analysis"
BASE=HERE/"figures"
OUT=BASE/"Fig_6_8_S6_S15/source_data"
MAPS=HERE/"maps/Fig_S3"
QA=HERE/"qa/Fig_6_8_S6_S15"
REF=ROOT/"2_high_resolution_trait_maps/3_clipped_trait_maps"
NUMBERS=["6","7","8","S6","S7","S8","S9","S10","S11","S12","S13","S14","S15"]
LABELS=["LMA","Nitrogen","Phenolics","Chla+b","LWC","LDMC","Lignin","Cellulose",
        "Hemicellulose","Carbon","Phosphorus","Potassium","Sulfur"]
FIELDS=["LMA","nitrogen","phenolics_mg_g","chl_area","LWC_area","LWC","lignin","cellulose",
        "hemicellulose","%C","phosphorus","potassium","sulfur"]
REGION_SIZE=(3629,2500)

def centers():
    # The five point coordinates are the only fields read from the archived point CSV.
    pts=pd.read_csv(POINTS/"EMIT_trait_points_final.csv",usecols=["X","Y","id"]).sort_values("id")
    assert pts.id.tolist()==[1,2,3,4,5]
    raw=(POINTS/"0_selected_points/points_final.shp").read_bytes()
    assert len(raw)==240 and struct.unpack_from("<i",raw,32)[0]==1
    xy=sorted([struct.unpack_from("<dd",raw,112+28*i) for i in range(5)])
    np.testing.assert_allclose(sorted(zip(pts.X,pts.Y)),xy,rtol=0,atol=1.e-6)
    return pts

def render_region(array,bounds,region,limits,coarse):
    # Native 60 m cells retain discrete footprints. Reduce only the 5 m overview layer.
    fig=Figure(figsize=(REGION_SIZE[1]/1000,REGION_SIZE[0]/1000),dpi=1000)
    canvas=FigureCanvasAgg(fig)
    ax=fig.add_axes([0,0,1,1])
    art=ax.imshow(array,origin="upper",extent=(bounds.left,bounds.right,bounds.bottom,bounds.top),
                  aspect="auto",cmap="RdYlBu_r",norm=Normalize(*limits),
                  interpolation="nearest" if coarse else "antialiased",interpolation_stage="data")
    ax.set_xlim(region.left,region.right)
    ax.set_ylim(region.bottom,region.top)
    rgba=art.make_image(canvas.get_renderer())[0][::-1]
    assert rgba.shape[:2]==REGION_SIZE and np.isin(rgba[:,:,3],[0,255]).all()
    rgb=rgba[:,:,:3].copy()
    rgb[rgba[:,:,3]==0]=255
    art.remove()
    fig.clear()
    return rgb

def regression(x,y,i,k):
    # Same x and y direction as the submitted scatterplots. The band is descriptive.
    assert len(x)>=5 and np.ptp(x)>0 and np.ptp(y)>0
    fit=linregress(x,y)
    xs=np.linspace(x.min(),x.max(),100)
    line=fit.slope*xs+fit.intercept
    seed=54000+10*k+i
    rng=np.random.default_rng(seed)
    ids=rng.integers(0,len(x),size=(1000,len(x)))
    xb=x[ids]
    yb=y[ids]
    mx=xb.mean(axis=1)
    my=yb.mean(axis=1)
    xc=xb-mx[:,None]
    slope=(xc*(yb-my[:,None])).sum(1)/(xc*xc).sum(1)
    yhat=my[:,None]+slope[:,None]*(xs[None,:]-mx[:,None])
    lower,upper=np.quantile(yhat,[.025,.975],axis=0)
    assert np.isfinite(yhat).all()
    rmse=np.sqrt(np.mean((y-x)**2))
    stats=dict(n=len(x),pearson_r=fit.rvalue,R2=fit.rvalue**2,slope=fit.slope,intercept=fit.intercept,
               RMSE=rmse,ref_min=y.min(),ref_max=y.max(),NRMSE_pct=100.*rmse/np.ptp(y),seed=seed)
    return stats,np.stack([xs,line,lower,upper])

def extract(k):
    label=LABELS[k]
    num=NUMBERS[k]
    f="Fig_"+num
    field=FIELDS[k]
    pts=centers()
    paths=[REF/f"20220420_{field}_clipped_exclude_vege.tif",MAPS/"EMIT"/(label+".tif"),
           MAPS/"CONSSFCNN"/(label+".tif")]
    stocks=["SHIFT-5m","EMIT","CONSSFCNN"]
    with rio.open(paths[0]) as ds: region=ds.bounds
    records=pd.read_csv(BASE/"Fig_S3/source_data/panel_statistics.csv")
    rec=records[(records.label==label)&(records.source.isin(stocks))].set_index("source")
    iqr=rec.q3-rec.q1
    limits=(.95*(rec.q1-1.5*iqr).min(),1.05*(rec.q3+1.5*iqr).max())
    assert limits[0]<limits[1]
    holder=[]
    tiles=[]
    checks=[]
    xy=pts[["X","Y"]].to_numpy()
    u,v=np.meshgrid((np.arange(12)-5.5)*5.,(5.5-np.arange(12))*5.)
    xs=xy[:,0,None,None]+u
    ys=xy[:,1,None,None]+v
    with rio.open(paths[1]) as em:
        ey,ex=rio.transform.rowcol(em.transform,xy[:,0],xy[:,1])
        ey,ex=np.array(ey),np.array(ex)
        np.testing.assert_allclose(np.array(rio.transform.xy(em.transform,ey,ex)).T,xy,rtol=0,atol=1.e-6)
    for j,(path,source) in enumerate(zip(paths,stocks)):
        with rio.open(path) as ds:
            assert ds.crs.to_epsg()==32611 and ds.res==((60.,60.) if j==1 else (5.,5.))
            if j>0:
                assert ds.tags()["source"]==source and ds.tags()["trait"]==label
                assert ds.tags()["trait_field"]==field and ds.tags()["satellite_date"]=="2023-04-22"
            a=ds.read(1,masked=True).filled(np.nan)
            if j==0:
                a[a<0]=np.nan
                if label=="LDMC": a=100.-a
            assert np.isfinite(a).sum()==rec.at[source,"n_finite"]
            if j==1:
                selected=a[ey,ex]
                assert np.isfinite(selected).all()
            else:
                yy,xx=rio.transform.rowcol(ds.transform,xs.ravel(),ys.ravel())
                yy=np.array(yy).reshape(5,12,12)
                xx=np.array(xx).reshape(5,12,12)
                assert (np.diff(yy,axis=1)==1).all() and (np.diff(xx,axis=2)==1).all()
                assert (np.diff(yy,axis=2)==0).all() and (np.diff(xx,axis=1)==0).all()
                # Check actual subpixel centers, not just the sampling lattice.
                gx=ds.transform.c+(xx+.5)*5
                gy=ds.transform.f-(yy+.5)*5
                assert abs(gx-xs).max()<2.5 and abs(gy-ys).max()<2.5
                selected=a[yy,xx]
                for h in range(5):
                    win=Window(int(xx[h,0,0]),int(yy[h,0,0]),12,12)
                    check=ds.read(1,window=win,masked=True).filled(np.nan)
                    if j==0:
                        check[check<0]=np.nan
                        if label=="LDMC": check=100.-check
                    np.testing.assert_array_equal(check,selected[h])
                if j==0: rows,cols=yy,xx
                else: assert np.array_equal(yy,rows) and np.array_equal(xx,cols)
            tiles.append(selected.astype(float))
            holder.append(render_region(a,ds.bounds,region,limits,j==1))
            checks.append(dict(figure=f,trait=label,source=source,regional_min=limits[0],
                  regional_max=limits[1],n_native=int(np.isfinite(a).sum()),
                  below=int((a<limits[0]).sum()),above=int((a>limits[1]).sum())))
            del a
    ref,emit,fused=tiles
    loc=(min(np.nanmin(t) for t in tiles),max(np.nanmax(t) for t in tiles))
    stats=[]
    lines=[]
    paired=np.load(BASE/f"Fig_5/source_data/pairs_{label}.npz")
    keys=list(paired["columns"])
    data=[]
    for h in range(5):
        ok=np.isfinite(ref[h])&np.isfinite(fused[h])
        x=fused[h][ok]
        y=ref[h][ok]
        met,line=regression(x,y,h+1,k)
        row=(paired["em_row"]==ey[h])&(paired["em_col"]==ex[h])
        assert row.sum()==1
        q=paired["values"][row][0]
        assert q[keys.index("EMIT")]==emit[h]
        if int(paired["subpixels"][row][0])==len(y) and np.all(y>0):
            np.testing.assert_allclose([y.mean(),x.mean()],q[[0,keys.index("ConSSFCNN")]],atol=1.e-8,rtol=0)
        stats.append(dict(figure=f,trait=label,point=h+1,em_row=ey[h],em_col=ex[h],EMIT=emit[h],
                          SHIFT_mean=y.mean(),ConSSFCNN_mean=x.mean(),**met))
        lines.append(line)
        data.append(pd.DataFrame(dict(figure=f,trait=label,point=h+1,subrow=np.repeat(np.arange(12),12),
                   subcol=np.tile(np.arange(12),12),ref_row=rows[h].ravel(),ref_col=cols[h].ravel(),
                   sample_easting=xs[h].ravel(),sample_northing=ys[h].ravel(),EMIT=emit[h],
                   SHIFT=ref[h].ravel(),ConSSFCNN=fused[h].ravel(),paired=ok.ravel())))
    for rec in checks: rec.update(inset_min=loc[0],inset_max=loc[1])
    np.savez_compressed(OUT/(f+".npz"),trait=label,rgb=np.stack(holder),xy=xy,extent=tuple(region),
                       limits=limits,local=loc,ref=ref,emit=emit,fused=fused,lines=np.stack(lines))
    print(f,label,"counts",[r["n"] for r in stats],"r",np.round([r["pearson_r"] for r in stats],2),flush=True)
    return stats,checks,pd.concat(data,ignore_index=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers",type=int,default=2)
    args=ap.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    QA.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results=list(pool.map(extract,range(13)))
    stats,checks,pixels=zip(*results)
    frame=pd.DataFrame([row for group in stats for row in group])
    frame.to_csv(OUT/"point_metrics.csv",index=False)
    pd.DataFrame([row for group in checks for row in group]).to_csv(OUT/"map_limits.csv",index=False)
    pd.concat(pixels,ignore_index=True).to_csv(OUT/"subpixels.csv",index=False)
    centers().to_csv(OUT/"locations.csv",index=False)
    print("Finished",len(frame),"local regressions, with",(frame.pearson_r<0).sum(),"negative slopes.")
