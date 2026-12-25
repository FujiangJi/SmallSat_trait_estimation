"""Spatial sensitivity intervals conditional on saved held-out predictions.
Resample occupied test blocks together across models, traits and validation splits.
"""
import study_paths as study
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import numpy as np
import pandas as pd
here=study.output_dir('7_temporal_revision')
out=here/'tables'
tab=pd.read_csv(here.parent/'4_sample_table_clean/sample_table.csv', usecols=['point_id','x','y','hls_mean_abs_z','in_fusion_train_area']).set_index('point_id')
h=tab.hls_mean_abs_z
masks={'full':tab.x.notna(),'C050':h<.5,'mid':(h>=.5)&(h<1),'high':h>=1,'outside_low':(h<.5)&(tab.in_fusion_train_area==0),'refit':h<.5,'control':h<.5}
target=pd.read_csv(out/'summary.csv').set_index(['group','baseline'])
nboot=1000
rows=[]
def collect(group):
    pref=group if group in ['refit','control'] else 'full'
    items=[]
    for j in range(5):
        z=np.load(here/f'cache/{pref}{j}.npz')
        ids=z['ids']
        choose=masks[group].loc[ids].to_numpy()
        names=list(z['sources'])
        order=['Planet','EMIT_5m']+[x for x in names if x not in ('EMIT','EMIT_5m','Planet','GUIDED_MSAHFNET')]
        assert len(order)==11
        items.append((ids[choose],z['err2'][choose][:,[names.index(n) for n in order]]))
    return items
def intervals(group,items,km):
    unique=np.unique(np.concatenate([x[0] for x in items]))
    xy=tab.loc[unique,['x','y']].to_numpy()
    blocks,which=np.unique(np.floor(xy/(1000*km)),axis=0,return_inverse=True)
    ix=pd.Series(which,index=unique)
    nb=len(blocks)
    rng=np.random.default_rng(86010+km)
    draws=rng.multinomial(nb,np.full(nb,1/nb),size=nboot)
    weights=np.vstack([np.ones(nb),draws])
    def mean_rmse(items):
        avg=0.
        for ids,sqerr in items:
            bins=ix.loc[ids].to_numpy()
            block_sum=np.zeros((nb,11*13))
            np.add.at(block_sum,bins,sqerr.reshape(len(bins),-1))
            cnt=np.bincount(bins,minlength=nb)
            count=weights@cnt
            assert (count>0).all()
            avg+=np.sqrt((weights@block_sum)/count[:,None]).reshape(len(weights),11,13)/5
        return avg
    avg=mean_rmse(items)
    def save(k,b,mat):
        v=np.median(mat.reshape(nboot+1,-1),axis=1)
        lo,hi=np.percentile(v[1:],[2.5,97.5])
        rows.append((k,b,km,len(unique),nb,nboot,v[0],lo,hi))
        if k!='refit_vs_control':
            assert np.isclose(v[0],target.loc[(k,b),'median_RMSE_reduction_pct'])
    for i,b in enumerate(['Planet','EMIT_5m']):
        save(group,b,100*(1-avg[:,2:]/avg[:,i:i+1]))
    if group=='refit':
        other=collect('control')
        assert all(np.array_equal(a[0],b[0]) for a,b in zip(items,other))
        ctrl=mean_rmse(other)
        for name,sl in [('all_fusions',slice(2,None)),('Planet',0),('EMIT_5m',1)]:
            save('refit_vs_control',name,100*(1-avg[:,sl]/ctrl[:,sl]))
for group in masks:
    items=collect(group)
    for km in [1,2]:
        intervals(group,items,km)
df=pd.DataFrame(rows,columns=['group','baseline','block_km','unique_test_sites','occupied_blocks','B','reduction_pct','lower','upper'])
df.to_csv(out/'blocks.csv',index=False)
print(df[df.block_km==1].round(3).to_string(index=False))
