"""Recalculate validation metrics, conditional diagnostics and paired contrasts.
No changes to original runs. Preserve original source keys in data tables.
"""
import study_paths as study
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
here=study.output_dir('7_temporal_revision')
root=here.parent
out=here/'tables'
out.mkdir(exist_ok=True)
full=root/'5_random_modeling_clean'
low=root/'5_random_modeling_clean_stable'
matched=here/'matched_control'
cfg=json.loads((full/'run_config.json').read_text())
traits=cfg['traits']
sources=cfg['sources'][:12]
fused=sources[3:12]
bases=['Planet','EMIT_5m']
assert len(fused)==9
take=['point_id','x','y','vege_frac','in_fusion_train_area','keep_main','veg60_ok','hls_mean_abs_z','s2_mean_abs_z']+['hls_'+b+'_z' for b in ('NDVI','NDMI','DMCI')]+['HR_'+k for k in traits]+['upscaled_'+k for k in traits]
tab=pd.read_csv(root/'4_sample_table_clean/sample_table.csv',usecols=take).set_index('point_id').sort_index()
t=tab.loc[(tab.keep_main==1)&(tab.veg60_ok==1)].copy()
h=t.hls_mean_abs_z
s=t.s2_mean_abs_z
hz=t[['hls_NDVI_z','hls_NDMI_z','hls_DMCI_z']].abs()
assert np.allclose(h,hz.mean(axis=1,skipna=False),equal_nan=True,atol=2e-6)
print('Min spacing m',cKDTree(t[['x','y']]).query(t[['x','y']],k=2)[0][:,1].min())
assert not t[['x','y']].duplicated().any()
mask={'full':h.index.to_series().notna(),'scored':h.notna(),'unscored':h.isna(),'C025':h<.25,'C050':h<.5,'C075':h<.75,'C100':h<1,
      'mid':(h>=.5)&(h<1),'high':h>=1,'all3low':hz.lt(.5).all(axis=1),'S2low':s<.5,'bothlow':(h<.5)&(s<.5),
      'S2high':s>=1,'outside':t.in_fusion_train_area.eq(0),'outside_low':(h<.5)&t.in_fusion_train_area.eq(0),
      'onlyNDVI':hz.hls_NDVI_z<.5,'noNDVI':hz[['hls_NDMI_z','hls_DMCI_z']].mean(axis=1)<.5}
for nam,z in [('HLS',h),('S2',s)]:
    a,b=np.nanpercentile(z,[100/3,200/3])
    for label,m in zip(['low','mid','high'],[z<a,(z>=a)&(z<b),z>=b]):mask[nam+'_tertile_'+label]=m
def desc(k,m):
    v=t.loc[m]
    return dict(group=k,n_sites=len(v),n_hls=v.hls_mean_abs_z.count(),n_s2=v.s2_mean_abs_z.count(),mean_hls=v.hls_mean_abs_z.mean(),mean_s2=v.s2_mean_abs_z.mean(),mean_veg_frac=v.vege_frac.mean(),fraction_inside=v.in_fusion_train_area.mean(),mean_LMA=v.HR_LMA.mean(),sd_LMA=v.HR_LMA.std(),mean_chl=v.HR_chl_area.mean(),sd_chl=v.HR_chl_area.std())
pd.DataFrame([desc(k,m) for k,m in mask.items()]).to_csv(out/'sample_accounting.csv',index=False)
print('Samples',[(k,int(m.sum())) for k,m in mask.items()][:15])
(here/'cache').mkdir(exist_ok=True)
results=[]
for scenario,folder in [('full',full),('refit',low),('control',matched)]:
    srcs=[a for a in sources if scenario!='control' or a in bases+fused]
    for j in range(5):
        part=pd.read_csv((folder/'splits'/f'split{j}_ids.csv') if scenario!='control' else (matched/f'split{j}_ids.csv')).rename(columns={'role':'set'})
        ids=np.sort(part.query('set=="val"').point_id.to_numpy())
        assert part.point_id.is_unique and part.point_id.isin(t.index).all()
        assert len(part)==(19152 if scenario=='full' else 6844)
        if scenario!='full':assert (h.loc[ids]<.5).all()
        if scenario=='control':
            st=pd.read_csv(low/'splits'/f'split{j}_ids.csv')
            assert np.array_equal(ids,np.sort(st.query('set=="val"').point_id.to_numpy()))
        truth=t.loc[ids,['HR_'+k for k in traits]].to_numpy()
        up=t.loc[ids,['upscaled_'+k for k in traits]].to_numpy()
        pred=np.empty((len(ids),len(srcs),len(traits)))
        for u,model in enumerate(srcs):
            for v,tr in enumerate(traits):
                if scenario=='control':
                    with np.load(folder/f'{model}_{tr}_split{j}.npz') as r:
                        assert np.array_equal(ids,r['val']) and np.allclose(truth[:,v],r['truth'])
                        pred[:,u,v]=r['pred']
                else:
                    r=pd.read_csv(folder/model/f'{tr}_split{j}_df.csv',usecols=['point_id',tr,'mean'])
                    assert np.array_equal(ids,r.point_id) and np.allclose((up if model=='EMIT' else truth)[:,v],r[tr])
                    pred[:,u,v]=r['mean']
        assert np.isfinite(pred).all()
        y=np.broadcast_to(truth[:,None,:],pred.shape).copy()
        if 'EMIT' in srcs:y[:,srcs.index('EMIT')]=up
        groups=mask if scenario=='full' else {scenario:h<.5,scenario+'_outside':(h<.5)&t.in_fusion_train_area.eq(0)}
        np.savez_compressed(here/f'cache/{scenario}{j}.npz',ids=ids,sources=srcs,err2=(pred-y)**2)
        for k,m in groups.items():
            sel=m.loc[ids].to_numpy()
            x,p=y[sel],pred[sel]
            sd=x.std(axis=0)
            r=((x-x.mean(axis=0))*(p-p.mean(axis=0))).mean(axis=0)/sd/p.std(axis=0)
            rmse=np.sqrt(((x-p)**2).mean(axis=0))
            bias=(p-x).mean(axis=0)
            for u,model in enumerate(srcs):
                for v,tr in enumerate(traits):
                    results.append((k,model,tr,j,len(x),r[u,v]**2,rmse[u,v],sd[u,v],bias[u,v]))
        print('Checked',scenario,j,len(ids),flush=True)
long=pd.DataFrame(results,columns=['group','source','trait','split','n','r2','RMSE','ref_sd','bias'])
long.to_csv(out/'metrics_splits.csv',index=False)
group=['group','source','trait']
avg=long.groupby(group).agg(n_min=('n','min'),n_max=('n','max'),r2=('r2','mean'),r2_sd=('r2','std'),RMSE=('RMSE','mean'),RMSE_sd=('RMSE','std'),ref_sd=('ref_sd','mean'),bias=('bias','mean')).reset_index()
avg.to_csv(out/'metrics_5split.csv',index=False)
for k,folder in [('full',full),('refit',low)]:
    ref=pd.read_csv(folder/'metrics_summary.csv').query("stratum=='full'")
    z=avg[avg.group==k].merge(ref,on=['source','trait'])
    assert len(z)==len(sources)*len(traits) and np.allclose(z.r2,z.R2) and np.allclose(z.RMSE_x,z.RMSE_y)
def contrasts(df,split=False):
    ix=['group','trait']+(['split'] if split else [])
    comparisons=[]
    for b in bases:
        x=df[df.source.isin(fused)].merge(df.loc[df.source.eq(b),ix+['RMSE','r2']],on=ix,suffixes=('','_base'),validate='many_to_one')
        x['baseline']=b
        x['delta_r2']=x.r2-x.r2_base
        x['reduction_pct']=100*(1-x.RMSE/x.RMSE_base)
        comparisons.append(x)
    return pd.concat(comparisons,ignore_index=True)
d=contrasts(avg)
ds=contrasts(long,True)
d=d.merge(ds.groupby(group+['baseline']).agg(splits_higher_r2=('delta_r2',lambda x:sum(x>0)),splits_lower_rmse=('reduction_pct',lambda x:sum(x>0))).reset_index(),on=group+['baseline'])
d.to_csv(out/'contrasts.csv',index=False)
def summary(df,by):
    return df.groupby(by).agg(n=('delta_r2','size'),higher_r2=('delta_r2',lambda x:sum(x>0)),lower_rmse=('reduction_pct',lambda x:sum(x>0)),median_delta_r2=('delta_r2','median'),min_delta=('delta_r2','min'),max_delta=('delta_r2','max'),median_RMSE_reduction_pct=('reduction_pct','median'),min_reduction=('reduction_pct','min'),max_reduction=('reduction_pct','max'),positive_r2_every_split=('splits_higher_r2',lambda x:sum(x==5)),lower_rmse_every_split=('splits_lower_rmse',lambda x:sum(x==5))).reset_index()
ss=summary(d,['baseline','group'])
ss.to_csv(out/'summary.csv',index=False)
summary(d,['baseline','group','trait']).to_csv(out/'by_trait.csv',index=False)
avg.groupby(['group','source'])[['r2','RMSE']].agg({'r2':['mean','median']}).to_csv(out/'by_source.csv')
# Within-configuration comparison. Ratios prevent mixing raw errors in different trait units.
pairs=[]
for a,b in [('refit','control'),('high','C050'),('HLS_tertile_high','HLS_tertile_low'),('S2_tertile_high','S2_tertile_low')]:
    x=avg[avg.group.eq(a)].merge(avg[avg.group.eq(b)],on=['source','trait'],suffixes=('_a','_b'))
    x['delta_r2']=x.r2_a-x.r2_b
    x['change_RMSE_pct']=100*(x.RMSE_a/x.RMSE_b-1)
    pairs.append(x)
    m=x.loc[x.source.isin(fused)]
    print(a,b,'fusion',len(m),'r2 diff / error %',m.delta_r2.median(),m.change_RMSE_pct.median(),'error increases',sum(m.change_RMSE_pct>0))
pd.concat(pairs).to_csv(out/'within_model.csv',index=False)
print(ss.loc[ss.group.isin(['full','C050','high','refit','control','bothlow','outside_low']),ss.columns[:7].tolist()+['median_RMSE_reduction_pct']].round(4).to_string(index=False))
