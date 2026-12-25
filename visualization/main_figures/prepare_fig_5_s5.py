"""Prepare Fig. 5 and Fig. S5 from the verified Fig. S3 maps at native EMIT support.
Use: python prepare_fig_5_s5.py --workers 3
"""
import study_paths as study
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import argparse
import json
import numpy as np
import pandas as pd
import rasterio as rio
from rasterio.windows import Window
from scipy.stats import gaussian_kde

HERE=study.output_dir('7_temporal_revision')
ROOT=HERE.parent.parent
IN=HERE/"maps/Fig_S3"
REF=ROOT/"2_high_resolution_trait_maps/3_clipped_trait_maps"
OUT=HERE/"figures/Fig_5/source_data"
QA=HERE/"qa/Fig_5"
LABELS=["Chla+b","LWC","LDMC","LMA","Lignin","Cellulose","Hemicellulose","Carbon",
        "Nitrogen","Phenolics","Phosphorus","Potassium","Sulfur"]
FIELDS=["chl_area","LWC_area","LWC","LMA","lignin","cellulose","hemicellulose","%C",
        "nitrogen","phenolics_mg_g","phosphorus","potassium","sulfur"]
SOURCES=["EMIT","Planet","DSSFNET","MSHFNET","MSAHFNET","SSFCNN","TFNET","CONSSFCNN","RESTFNET","MSDCNN","SSRNET"]
NAMES=["EMIT","PlanetScope","DSSFNet","MSHFNet","MSAHFNet","SSFCNN","TFNet","ConSSFCNN","ResTFNet","MSDCNN","SSRNet"]

def checked_read(src,label):
    with rio.open(IN/src/(label+".tif")) as ds:
        assert ds.tags()["source"]==src and ds.tags()["trait"]==label
        assert ds.tags()["trait_field"]==FIELDS[LABELS.index(label)]
        assert ds.tags()["reference_date"]=="2022-04-20" and ds.tags()["satellite_date"]=="2023-04-22"
        assert ds.crs.to_epsg()==32611 and ds.transform.b==ds.transform.d==0
        if src=="EMIT":
            assert ds.res==(60.,60.)
            return ds.read(1),ds.transform
        assert ds.res==(5.,5.) and ds.height>=5400 and ds.width>=3720
        return ds.read(1,window=Window(0,0,3720,5400)),ds.transform

def indices(transform,target):
    ys=transform.f-5*(np.arange(5400)+.5)
    xs=transform.c+5*(np.arange(3720)+.5)
    return np.floor((target.f-ys)/60).astype(int),np.floor((xs-target.c)/60).astype(int)

def prepare(k):
    field,label=FIELDS[k],LABELS[k]
    emit,grid=checked_read("EMIT",label)
    with rio.open(REF/f"20220420_{field}_clipped_exclude_vege.tif") as ds:
        assert ds.crs.to_epsg()==32611 and ds.shape==(5400,3720) and ds.res==(5.,5.)
        ref=ds.read(1,masked=True).filled(np.nan)
        ref[ref<0]=np.nan
        if label=="LDMC": ref=100.-ref
        transform=ds.transform
    rr,cc=indices(transform,grid)
    assert rr.min()>=0 and cc.min()>=0 and rr.max()<emit.shape[0] and cc.max()<emit.shape[1]
    valid=np.isfinite(ref)&(ref>0)
    maps=[ref]
    for src in SOURCES[1:]:
        vals,aff=checked_read(src,label)
        yy,xx=indices(aff,grid)
        assert np.array_equal(yy,rr) and np.array_equal(xx,cc)
        assert abs(aff.c-transform.c)<2.5 and abs(aff.f-transform.f)<2.5
        valid &= np.isfinite(vals)
        maps.append(vals)
    record=pd.read_csv(HERE/"tables/Tables_S1_S2/source_data/pixel_counts.csv").query("trait==@label")
    assert len(record)==10 and (record.n_pixels==valid.sum()).all()
    mask_id=sha256(np.packbits(valid).tobytes()).hexdigest()
    assert (record.mask_sha256==mask_id).all()
    # Assign each 5 m centre once. Use the identical support for every source.
    group=(rr[:,None]*emit.shape[1]+cc[None,:])[valid]
    count=np.bincount(group,minlength=emit.size).reshape(emit.shape)
    assert count.max()<=144 and count.sum()==valid.sum()
    common=(count>0)&np.isfinite(emit)
    y,x=np.where(common)
    n=count[common]
    paired=[None,emit[common].astype(float)]
    for i,arr in enumerate(maps):
        a=np.bincount(group,weights=arr[valid],minlength=emit.size).reshape(emit.shape)[common]/n
        if i==0: paired[0]=a
        else: paired.append(a)
    v=np.column_stack(paired)
    assert v.shape==(common.sum(),12) and np.isfinite(v).all()
    # Cross-check by a second, rectangular-window calculation using native cell coordinates.
    positions=pd.read_csv(ROOT/"9_trait_maps_analysis/EMIT_trait_points_final.csv")
    idx=np.unique(np.r_[np.linspace(0,len(n)-1,120,dtype=int),
        [np.flatnonzero((x==int((p.X-grid.c)//60))&(y==int((grid.f-p.Y)//60)))[0]
         for p in positions.itertuples()]])
    for h in idx:
        cy,cx=int(y[h]),int(x[h])
        win=Window.from_slices((max(0,int(np.ceil((transform.f-grid.f+60*cy)/5-.5))),
                                min(len(rr),int(np.ceil((transform.f-grid.f+60*(cy+1))/5-.5)))),
                               (12*cx,12*(cx+1)))
        sl=win.toslices()
        m=valid[sl]
        assert m.sum()==n[h]
        test=[a[sl][m].mean(dtype=float) for a in maps]
        np.testing.assert_allclose(v[h],test[:1]+[emit[cy,cx]]+test[1:],atol=1e-9,rtol=1e-10)
    np.savez_compressed(OUT/f"pairs_{label}.npz",values=v,columns=["SHIFT"]+NAMES,
                       em_row=y,em_col=x,subpixels=n,transform=tuple(grid)[:6],epsg=32611)
    audit=dict(trait=label,all_5m=int(valid.sum()),common_5m=int(n.sum()),any_5m=int((count>0).sum()),
        native_EMIT=int(np.isfinite(emit).sum()),paired_60m=len(y),min_count=int(n.min()),
        median_count=int(np.median(n)),max_count=int(n.max()),full144=int((n==144).sum()),
        checked_windows=len(idx),offset_reference_m=grid.f-transform.f,offset_estimate_m=grid.f-aff.f,
        mask_sha256=mask_id)
    del maps,group
    ref=v[:,0]
    metrics=[]
    density=[]
    for col,name in enumerate(["SHIFT"]+NAMES):
        a=v[:,col]
        if col:
            rho=np.corrcoef(ref,a)[0,1]
            rmse=np.sqrt(np.mean((ref-a)**2))
            assert np.ptp(ref)>0 and np.ptp(a)>0
            metrics.append(dict(trait=label,source=SOURCES[col-1],product=name,n=len(a),pearson_r=rho,
                R2=rho**2,RMSE=rmse,mean_bias=np.mean(a-ref),ref_min=ref.min(),ref_max=ref.max(),
                NRMSE_pct=100*rmse/np.ptp(ref),pred_min=a.min(),pred_max=a.max(),
                prediction_range_NRMSE_pct=100*rmse/np.ptp(a)))
        # Follow the original seaborn kdeplot data window. No trimming for map metrics.
        q1,q3=np.quantile(a,[.25,.75])
        lo=q1-1.5*(q3-q1)
        hi=q3+1.5*(q3-q1)
        vals=a[(a>=lo)&(a<=hi)]
        assert len(vals)>1 and np.ptp(vals)>0
        kde=gaussian_kde(vals,bw_method="scott")
        sd=np.sqrt(kde.covariance.item())
        xp=np.linspace(vals.min()-3*sd,vals.max()+3*sd,200)
        yp=kde(xp)
        assert (np.diff(xp)>0).all() and abs(np.trapezoid(yp,xp)-1)<.002
        density.append(pd.DataFrame(dict(trait=label,product=name,n=len(a),n_display=len(vals),
                lower_fence=lo,upper_fence=hi,bandwidth=sd,x=xp,density=yp)))
    print(label,len(y),"spatial pairs",len(idx),"windows checked",flush=True)
    return audit,metrics,pd.concat(density,ignore_index=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=3)
    OUT.mkdir(exist_ok=True,parents=True)
    QA.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=parser.parse_args().workers) as p:
        done=list(p.map(prepare,range(len(LABELS))))
    audits,metrics,curves=zip(*done)
    pd.DataFrame(audits).to_csv(OUT/"grid_support.csv",index=False)
    rows=pd.DataFrame([r for group in metrics for r in group])
    assert len(rows)==143 and rows.groupby("trait").n.nunique().eq(1).all()
    rows.to_csv(OUT/"map_metrics_60m.csv",index=False)
    curves=pd.concat(curves,ignore_index=True)
    curves.to_csv(OUT/"densities_60m.csv",index=False)
    curves.drop(columns=["x","density"]).drop_duplicates().to_csv(OUT/"density_support.csv",index=False)
    print("Verified all 143 comparisons.")
