"""Report five-split metrics and paired 5 m contrasts. No cross-scale ranking."""
from shared import *

def draws(xy,km):
    labels,ix=np.unique(np.floor(xy/(km*1000)),axis=0,return_inverse=True)
    nb=len(labels)
    w=np.random.default_rng(86010+km).multinomial(nb,np.full(nb,1/nb),size=1000)
    return nb,np.vstack([np.ones((1,nb)),w])[:,ix.ravel()]
def ndvi_evaluation():
    allpts=pd.read_csv(DATA/'gis_audit_368.csv')
    out=[]
    for who,p in [('retained',allpts[allpts.retained]),('all_GIS',allpts)]:
        values=p.ndvi_selected.values
        for method,baseline in [('all144',p.ndvi_cell_median.values),('other143',p.ndvi_other143_median.values)]:
            d=values-baseline
            out.append(dict(sample=who,comparator=method,n=len(p),above=int((d>0).sum()),equal=int((d==0).sum()),
                above_pct=100*(d>0).mean(),selected_median=np.median(values),cell_median=np.median(baseline),
                median_paired_diff=np.median(d),q25_diff=np.quantile(d,.25),q75_diff=np.quantile(d,.75),
                selected_q25=np.quantile(values,.25),selected_q75=np.quantile(values,.75)))
    ndvi=pd.DataFrame(out)
    ndvi.to_csv(OUT/'ndvi_summary.csv',index=False)
    print(ndvi.iloc[:,:9].round(5).to_string(index=False))
def collect():
    dat=read_data()
    ids=dat['ids']
    pts=pd.read_csv(DATA/'paired_sites_367.csv').set_index('emit_cell').loc[ids]
    metrics=pd.read_csv(OUT/'metrics_per_split.csv')
    arr=np.zeros((5,len(ids),len(FINE),len(TRAITS)))
    active=np.zeros((5,len(ids)),bool)
    frames=[]
    for seed in SEEDS:
        tr,te=make_split(len(ids),seed)
        active[seed,te]=True
        for src in SOURCE:
            with np.load(FIT/f'{src}_split{seed}.npz') as res:
                np.testing.assert_array_equal(ids[te],res['val'])
                np.testing.assert_array_equal(ids[tr],res['train'])
                truth=res['ref']
                np.testing.assert_array_equal(truth,dat[response(src)][te])
                pred=res['pred'].mean(2)
                sd=res['pred'].std(2,ddof=1)
            if src in FINE:
                arr[seed,te,FINE.index(src)]=(pred-truth)**2
            frames.append(pd.DataFrame(dict(emit_cell=np.repeat(ids[te],13),split=seed,source=src,
                    resolution_m=60 if src=='EMIT' else 5,trait=np.tile(TRAITS,len(te)),
                    reference=truth.ravel(),estimate=pred.ravel(),sd_20_fits=sd.ravel())))
    heldout=pd.concat(frames,ignore_index=True)
    heldout.to_csv(OUT/'validation_predictions.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    # Store split averages and spread separately. Splits can contain the same sites.
    keys=['source','trait','resolution_m']
    summary=metrics.groupby(keys,sort=False).agg(
        n_splits=('split','nunique'),mean_R2=('R2','mean'),mean_RMSE=('RMSE','mean'),
        mean_NRMSE_pct=('NRMSE_pct','mean'),mean_r=('r','mean'),mean_bias=('bias','mean'),
        sd_R2=('R2','std'),sd_RMSE=('RMSE','std'),sd_NRMSE_pct=('NRMSE_pct','std'),
        splits_negative_r=('r',lambda s:(s<0).sum()),nonpositive_estimates=('n_nonpositive','sum'),
        median_components=('components','median')).reset_index()
    assert (summary.n_splits==5).all() and len(summary)==143
    summary.to_csv(OUT/'metrics_5split.csv',index=False)
    for a in ['mean_R2','mean_RMSE','mean_NRMSE_pct']:
        tmp=summary.pivot(index='source',columns='trait',values=a).loc[SOURCE,TRAITS].rename(index=NAMES,columns=LABEL)
        tmp.index.name='Source'
        tmp.to_csv(OUT/f'{a}_matrix.csv')
    def scores(a):
        return summary.pivot(index='source',columns='trait',values=a).loc[SOURCE,TRAITS].values
    r2=scores('mean_R2')
    rm=scores('mean_RMSE')
    nr=scores('mean_NRMSE_pct')
    gain=100*(1-rm[2:]/rm[1])
    dr2=r2[2:]-r2[1]
    de=nr[2:]-nr[1]
    per=metrics.set_index(['source','trait','split']).RMSE.unstack(['trait','source']).reindex(index=list(SEEDS),columns=pd.MultiIndex.from_product([TRAITS,FINE])).to_numpy().reshape(5,13,10).transpose(0,2,1)
    per_gain=100*(1-per[:,1:]/per[:,0:1])
    per_hits=(per_gain>0).sum(axis=0)
    comparison=pd.DataFrame(dict(source=np.repeat(FUSED,13),trait=np.tile(TRAITS,9),
        mean_R2=r2[2:].ravel(),planet_R2=np.tile(r2[1],9),delta_R2=dr2.ravel(),
        mean_RMSE=rm[2:].ravel(),planet_RMSE=np.tile(rm[1],9),reduction_pct=gain.ravel(),
        mean_NRMSE_pct=nr[2:].ravel(),planet_NRMSE_pct=np.tile(nr[1],9),delta_NRMSE_pp=de.ravel(),
        splits_lower_RMSE=per_hits.ravel()))
    comparison.to_csv(OUT/'paired_vs_planetscope.csv',index=False)
    bytrait=pd.DataFrame(dict(trait=TRAITS,planet_R2=r2[1],median_fused_R2=np.median(r2[2:],axis=0),
        planet_RMSE=rm[1],median_fused_RMSE=np.median(rm[2:],axis=0),
        planet_NRMSE_pct=nr[1],median_fused_NRMSE_pct=np.median(nr[2:],axis=0),
        median_reduction_pct=np.median(gain,axis=0),n_lower_RMSE=(gain>0).sum(0),
        n_higher_R2=(dr2>0).sum(0),n_lower_NRMSE=(de<0).sum(0),
        n_higher_R2_lower_NRMSE=((dr2>0)&(de<0)).sum(0),
        n_higher_R2_higher_NRMSE=((dr2>0)&(de>0)).sum(0),
        n_lower_RMSE_every_split=(per_hits==5).sum(0),
        n_negative_r_splits=(metrics[metrics.source.isin(FUSED)].groupby('trait').r.apply(lambda x:(x<0).sum())).loc[TRAITS].values))
    model=pd.DataFrame(dict(source=FUSED,median_reduction_pct=np.median(gain,axis=1),n_lower_RMSE=(gain>0).sum(1),
        n_higher_R2=(dr2>0).sum(1),n_lower_NRMSE=(de<0).sum(1),n_lower_RMSE_every_split=(per_hits==5).sum(1)))
    model.to_csv(OUT/'paired_by_product.csv',index=False)
    overall=dict(n_pairs=len(ids),n_distinct_heldout=int(active.any(0).sum()),n_product_trait=117,
        median_reduction_pct=float(np.median(gain)),q25=float(np.quantile(gain,.25)),q75=float(np.quantile(gain,.75)),
        median_delta_R2=float(np.median(dr2)),median_delta_NRMSE_pp=float(np.median(de)),
        n_lower_RMSE=int((gain>0).sum()),n_higher_R2=int((dr2>0).sum()),n_lower_NRMSE=int((de<0).sum()),
        n_higher_R2_lower_NRMSE=int(((dr2>0)&(de<0)).sum()),n_higher_R2_higher_NRMSE=int(((dr2>0)&(de>0)).sum()),
        n_lower_RMSE_every_split=int((per_hits==5).sum()),n_lower_RMSE_majority_splits=int((per_hits>=3).sum()),
        n_all_nine_lower_RMSE=int(((gain>0).sum(0)==9).sum()),n_positive_trait_medians=int((np.median(gain,axis=0)>0).sum()),
        n_negative_R_5m_Fusion=int((metrics[metrics.source.isin(FUSED)].r<0).sum()))
    # Repeated holdout evaluation: use the union of validation cells and keep the same weights across all five splits.
    used=active.any(axis=0)
    xy=pts[['hr_x','hr_y']].to_numpy()[used]
    results=[]
    for km in [1,2]:
        nb,w=draws(xy,km)
        avg=np.zeros((len(w),10,13))
        for seed in SEEDS:
            count=w@active[seed,used].astype(float)
            assert count.min()>0
            sq=arr[seed,used].reshape(len(xy),-1)
            avg+=np.sqrt((w@sq)/count[:,None]).reshape(len(w),10,13)/5
        np.testing.assert_allclose(avg[0],rm[1:],atol=1e-10)
        dist=100*(1-avg[:,1:]/avg[:,0:1])
        np.testing.assert_allclose(dist[0],gain,atol=1.e-10)
        for key,v in [('overall',np.median(dist,axis=(1,2)))]+[(t,np.median(dist[:,:,j],axis=1)) for j,t in enumerate(TRAITS)]:
            lo,hi=np.percentile(v[1:],[2.5,97.5])
            results.append(dict(trait=key,block_km=km,unique_heldout=len(xy),n_blocks=nb,n_resamples=len(w)-1,
                    median_reduction_pct=v[0],p025=lo,p975=hi))
            if key=='overall':
                overall[f'block_{km}km']=[float(lo),float(hi)]
        if km==1:
            p=np.percentile(np.median(dist[1:],axis=1),[2.5,97.5],axis=0)
            bytrait['p025_1km'],bytrait['p975_1km']=p
    pd.DataFrame(results).to_csv(OUT/'conditional_intervals.csv',index=False)
    bytrait.to_csv(OUT/'paired_by_trait.csv',index=False)
    store_json(OUT/'overall.json',overall)
    print(overall)
    print(bytrait[['trait','median_reduction_pct','n_lower_RMSE','n_higher_R2','n_lower_NRMSE','p025_1km','p975_1km']].round(3).to_string(index=False))
    print(model.round(2).to_string(index=False))
if __name__=='__main__':
    ndvi_evaluation()
    collect()
