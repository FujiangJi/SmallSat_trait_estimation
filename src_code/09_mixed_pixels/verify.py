"""Independent verification of the paired data, tuning, predictions and result tables."""
from shared import *
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits

def check_model(s):
    d=read_data()
    x=d[s]
    y=d[response(s)]
    test=pd.read_csv(OUT/'metrics_per_split.csv').query('source==@s').set_index(['split','trait'])
    split=pd.read_csv(DATA/'shared_splits.csv')
    np.testing.assert_array_equal(d['ids'],split.emit_cell)
    results=[]
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            fit=dict(np.load(FIT/f'{s}_split{seed}.npz'))
            key=split[f'inner_fold_{seed}'].values
            val=np.where(key<0)[0]
            train=np.where(key>=0)[0]
            assert (split[f'split_{seed}'].values[val]=='val').all()
            np.testing.assert_array_equal(d['ids'][train],fit['train'])
            np.testing.assert_array_equal(d['ids'][val],fit['val'])
            assert len(train)==293 and len(val)==74
            np.testing.assert_array_equal(y[val],fit['ref'])
            for j,t in enumerate(TRAITS):
                k=int(fit['components'][j])
                curve=fit['press'][j]
                assert k==curve.argmin()+1
                # Direct sklearn fits for every k on one rotating trait per split and source,
                # and for the winning k and its nearest PRESS competitor everywhere else.
                candidates=np.arange(1,len(curve)+1) if j==(SOURCE.index(s)+seed*3)%13 else np.argsort(curve)[:2]+1
                mismatch=0.
                for q in candidates:
                    score=0.
                    for fold in range(5):
                        tr=(key>=0)&(key!=fold)
                        te=key==fold
                        assert (tr.sum()+te.sum())==293
                        f=PLSRegression(n_components=int(q),scale=True).fit(x[tr],y[tr,j])
                        score+=np.sum((f.predict(x[te]).ravel()-y[te,j])**2)
                    mismatch=max(mismatch,float(abs(curve[q-1]-score)/score))
                    np.testing.assert_allclose(score,curve[q-1],rtol=2e-7,atol=1e-9)
                # Verify all 20 final fits using the stored calibration IDs.
                with np.load(DATA/'resampled_calibration_ids.npz') as h:
                    indices=np.searchsorted(d['ids'],h['ids'][seed])
                assert not np.isin(val,indices).any()
                assert all(np.unique(a).size==205 for a in indices)
                p=np.column_stack([PLSRegression(n_components=k,scale=True).fit(x[a],y[a,j]).predict(x[val]).ravel()
                                    for a in indices])
                np.testing.assert_allclose(p,fit['pred'][:,j,:],rtol=1e-9,atol=1e-8)
                ref=y[val,j]
                pred=p.mean(1)
                rmse=mean_squared_error(ref,pred)**.5
                check=[pearsonr(ref,pred).statistic**2,rmse,rmse*100/np.ptp(ref)]
                expected=test.loc[(seed,t),['R2','RMSE','NRMSE_pct']].to_numpy()
                np.testing.assert_allclose(check,expected,atol=1e-8)
                results.append(dict(source=s,split=seed,trait=t,k=k,n_Press_checked=len(candidates),
                    max_relative_press_diff=mismatch,max_abs_prediction_diff=np.max(abs(p-fit['pred'][:,j,:])),
                    max_abs_metric_diff=np.max(abs(check-expected))))
    print('verified',s,flush=True)
    return results

def checks():
    f=pd.read_csv(DATA/'gis_audit_368.csv')
    v=f[f.retained].copy()
    ref=dict(np.load(DATA/'reference_support.npz'))
    dat=read_data()
    assert len(f)==368 and len(v)==367 and v.emit_cell.is_unique
    np.testing.assert_array_equal(v.emit_cell,ref['ids'])
    np.testing.assert_array_equal(v.emit_cell,dat['ids'])
    assert (np.abs(v.hr_y-v.emit_y)<30).all() and (np.abs(v.hr_x-v.emit_x)<30).all()
    for i,mask in enumerate(ref['valid']):
        assert mask.sum()==v.n_ref_60m.iloc[i]
        np.testing.assert_allclose(dat['y60'][i],ref['ysub'][i][mask].mean(axis=0),atol=1e-7)
    np.testing.assert_allclose(ref['ndvi'][np.arange(367),ref['selected']],v.ndvi_selected,atol=1e-9)
    np.testing.assert_allclose(v.ndvi_cell_median,np.median(ref['ndvi'],axis=1),atol=1e-9)
    assert np.sum(v.ndvi_selected>v.ndvi_cell_median)==314
    assert v.ndvi_diff.median()>0
    with ProcessPoolExecutor(max_workers=6) as pool:
        vals=list(pool.map(check_model,SOURCE))
    qa=pd.DataFrame([q for sub in vals for q in sub])
    qa.to_csv(QA/'independent_checks.csv',index=False)
    z=pd.read_csv(OUT/'validation_predictions.csv.gz')
    assert len(z)==715*74 and not z.duplicated(['emit_cell','source','trait','split']).any()
    assert z.emit_cell.nunique()==241 and z.groupby(['source','trait','split']).size().eq(74).all()
    assert z.groupby(['split','trait','emit_cell']).source.nunique().eq(11).all()
    assert z[z.resolution_m==5].groupby(['split','trait','emit_cell']).reference.nunique().eq(1).all()
    z['sqerr']=(z.estimate-z.reference)**2
    avg=z.groupby(['source','trait','split']).sqerr.mean().pow(.5).groupby(['source','trait']).mean().unstack().loc[SOURCE,TRAITS]
    manual=100*(1-avg.loc[FUSED]/avg.loc['Planet'])
    saved=pd.read_csv(OUT/'paired_vs_planetscope.csv').pivot(index='source',columns='trait',values='reduction_pct').loc[FUSED,TRAITS]
    np.testing.assert_allclose(manual,saved,atol=1e-8)
    overall=json.loads((OUT/'overall.json').read_text())
    assert int((manual.to_numpy()>0).sum())==overall['n_lower_RMSE']
    np.testing.assert_allclose(np.median(manual.values),overall['median_reduction_pct'],atol=1e-9)
    # Independent bootstrap check via giving each validation row the weight of its block.
    sites=v.set_index('emit_cell')
    used=np.sort(z.emit_cell.unique())
    for km in [1,2]:
        b=np.floor(sites.loc[used,['hr_x','hr_y']].values/(km*1000)).astype(int)
        levels,k=np.unique(b,axis=0,return_inverse=True)
        weights=np.random.default_rng(86010+km).multinomial(len(levels),np.full(len(levels),1/len(levels)),1000)
        m=pd.Series(k.ravel(),index=used)
        a=0
        for seed in SEEDS:
            p=z[(z.split==seed)&(z.resolution_m==5)].pivot(index='emit_cell',columns=['source','trait'],values='sqerr')
            p=p.reindex(columns=pd.MultiIndex.from_product([FINE,TRAITS]))
            w=weights[:,m.loc[p.index]]
            a=a+np.sqrt((w@p.values)/w.sum(axis=1)[:,None]).reshape(-1,10,13)/5
        delta=100*(1-a[:,1:]/a[:,:1])
        np.testing.assert_allclose(np.percentile(np.median(delta,axis=(1,2)),[2.5,97.5]),overall[f'block_{km}km'],atol=1e-8)
    checks=dict(verified_source_trait_splits=len(qa),direct_PRESS_values=int(qa.n_Press_checked.sum()),
        max_relative_PRESS_difference=float(qa.max_relative_press_diff.max()),final_fits=len(qa)*20,
        max_abs_prediction_difference=float(qa.max_abs_prediction_diff.max()),max_abs_metric_difference=float(qa.max_abs_metric_diff.max()),
        predicted_rows=len(z),nonpositive_rows=int((z.estimate<=0).sum()),n_paired_bootstrap_checks=2,status='passed')
    store_json(QA/'verification.json',checks)
    print(checks)
if __name__=='__main__':
    checks()
