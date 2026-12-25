"""Rank dates by regional means AND pixel discrepancy with common spatial support."""
import study_paths as study
import sys, importlib.util
from pathlib import Path
import pandas as pd
import numpy as np
import rasterio
sys.dont_write_bytecode=True
here=study.output_dir('7_temporal_revision')
root=here.parent
src=root/'1_Temporal_mismatch'
out=here/'tables'
out.mkdir(exist_ok=True)
spec=importlib.util.spec_from_file_location('annual',study.TEMPORAL/'2_hls_year_comparison.py')
orig=importlib.util.module_from_spec(spec)
spec.loader.exec_module(orig)
keys=['NDVI','NDMI','DMCI']
chosen=orig.CHOSEN
def rank(df,cols):
    for k in cols:
        df[k+'_rank52']=df[k].rank(method='min').astype(int)
        df[k+'_rank13']=df.groupby('emit_date')[k].rank(method='min').astype(int)
    return df
def show(df,k):
    z=df[df.emit_date==chosen[1]].sort_values(k)
    row=z[z.shift_date==chosen[0]].iloc[0]
    print(k,'best fixed',z.shift_date.iloc[0],round(z[k].iloc[0],4),'April',round(row[k],4),'ranks',row[k+'_rank13'],row[k+'_rank52'])
allrows=[]
for suff,label in [('', 'HLS'),('_S2','S2')]:
    dd=src/('2_year_comparison'+suff)
    dm=pd.read_csv(dd/'date_means.csv')
    df=pd.read_csv(dd/'pair_table.csv')
    assert len(df)==52
    spring=dm.query('60<=doy<=151')
    scales=np.array([spring[b+'_sd'].median() for b in keys])
    df['proxy']=label
    df['D3']=df[[k+'_diff_z' for k in keys]].abs().mean(axis=1,skipna=False)
    df['abs_dNDVI']=df.NDVI_diff.abs()
    df['abs_gap_rate_NDVI']=(df.NDVI_rate2023-df.NDVI_rate2022).abs()
    cols=['D3','abs_dNDVI','level_dist_z_mean']
    for span in [.25,.35,.45]:
        pred={}
        for y in [2022,2023]:
            for b in keys:
                a=dm[(dm.year==y)&dm.good].dropna(subset=[b+'_mean'])
                pred[y,b]=orig.loess(a.doy,a[b+'_mean'],a[b+'_fixed_valid'],orig.DOY_GRID,span=span)
        name='D3_span'+str(int(round(span*100)))
        df[name]=[np.mean([abs(pred[2023,b][orig.doy(r.emit_date)-1]-pred[2022,b][orig.doy(r.shift_date)-1])/sc for b,sc in zip(keys,scales)]) for r in df.itertuples()]
        if span==.35: assert np.allclose(df.D3,df[name],atol=1e-6)
        else: cols.append(name)
    rank(df,cols)
    print(label,'scales',scales)
    for k in cols:show(df,k)
    allrows.append(df)
    if label=='HLS':
        hlsdm=dm
        hs=scales
pd.concat(allrows,ignore_index=True).to_csv(out/'date_curves.csv',index=False)
# Directly measured near-date HLS. Tie: highest NDVI coverage then earlier date.
ok=hlsdm.loc[hlsdm.good].dropna(subset=[b+'_mean' for b in keys])
def nearest(target):
    x=ok.assign(gap=(pd.to_datetime(ok.date)-pd.Timestamp(target)).dt.days.abs())
    d=x.sort_values(['gap','aoi_valid_frac','date'],ascending=[True,False,True]).iloc[0]
    assert d.gap<=3
    return d.date
mapping={a:nearest(a) for a in orig.SHIFT_DATES+orig.EMIT_DATES}
print(mapping)
cube={}
for d in set(mapping.values()):
    with rasterio.open(src/'HLS_timeseries/indices'/f'HLS_indices_{d}.tif') as f:
        cube[d]=f.read([1,4,6]).reshape(3,-1)
        assert [f.descriptions[i-1] for i in [1,4,6]]==keys
def mask(ds):
    return np.logical_and.reduce([np.isfinite(cube[d]).all(axis=0) for d in set(ds)])
m52=mask(mapping.values())
m13=mask([mapping[a] for a in orig.SHIFT_DATES+[chosen[1]]])
rows=[]
for typ in ['all_dates','fixed_EMIT','pairwise']:
    for da,db in [(a,b) for a in orig.SHIFT_DATES for b in orig.EMIT_DATES]:
        if typ=='fixed_EMIT' and db!=chosen[1]:continue
        a,b=mapping[da],mapping[db]
        m={'all_dates':m52,'fixed_EMIT':m13,'pairwise':mask([a,b])}[typ]
        x,y=cube[a][:,m].astype(float),cube[b][:,m].astype(float)
        d=y-x
        rec=dict(support=typ,shift_date=da,emit_date=db,hls22=a,hls23=b,n_pixel=int(m.sum()),D_pixel=np.mean(abs(d)/hs[:,None]),D_mean=np.mean(abs(d.mean(axis=1))/hs))
        for i,k in enumerate(keys):
            r=np.corrcoef(x[i],y[i])[0,1]
            slope=r*y[i].std()/x[i].std()
            for metric,v in dict(mean22=x[i].mean(),mean23=y[i].mean(),bias=d[i].mean(),mae=abs(d[i]).mean(),rmsd=np.sqrt(np.mean(d[i]**2)),r=r,r2=r**2,slope=slope,intercept=y[i].mean()-slope*x[i].mean(),share_positive=(d[i]>0).mean()).items():
                rec[k+'_'+metric]=v
        rows.append(rec)
parts=[]
for tp,g in pd.DataFrame(rows).groupby('support'):
    ks=['D_pixel','D_mean','NDVI_mae','NDVI_rmsd','NDMI_rmsd']
    z=rank(g.copy(),ks)
    print(tp,z.n_pixel.min())
    if tp=='fixed_EMIT':z.loc[:,[x for x in z if x.endswith('_rank52')]]=np.nan
    for k in ks[:2]+ks[3:4]: show(z,k)
    parts.append(z)
pix=pd.concat(parts,ignore_index=True)
pix.to_csv(out/'date_pixels.csv',index=False)
print(pix.query("support=='fixed_EMIT'")[['shift_date','hls22','D_pixel','NDVI_bias','NDVI_rmsd','NDMI_bias','NDMI_rmsd']].round(3).to_string(index=False))
c=pix[(pix.shift_date==chosen[0])&(pix.emit_date==chosen[1])&(pix.support=='pairwise')].iloc[0]
ref=pd.read_csv(src/'2_year_comparison/pair_pixel_agreement.csv').set_index('index')
for key in keys:
    assert np.isclose(c[key+'_bias'],ref.loc[key,'bias_2023_minus_2022'],atol=1e-6)
    assert np.isclose(c[key+'_r2'],ref.loc[key,'r2'],atol=1e-6)
print('Raw April NDVI >0 fraction',c.NDVI_share_positive)
