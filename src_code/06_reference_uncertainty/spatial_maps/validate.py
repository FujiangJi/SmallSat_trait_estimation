"""Independent numeric checks for archived tables, local regressions and simulated draws."""
from summaries import *
from scan import pathx
def direct(h,base,cells,ptr,points):
    label=L[h];rows=[]
    px=pd.read_csv(MPT/'subpixels.csv')
    px=px.loc[px.trait==label].sort_values(['point','subrow','subcol'])
    where=points
    pairs=np.concatenate([np.arange(ptr[p],ptr[p+1]) for p in where])
    indices=base[pairs]
    np.testing.assert_array_equal(px.ref_row*W+px.ref_col,indices)
    raw=np.load(pathx(7),mmap_mode='r')[pairs].astype(float)
    with np.load(PRE/'weights7.npz') as w:
        co=w['co'][h];b=w['a'][h]
    sr=np.array([0,4,23,191,441,502,699,910,1001,1003,1234,1501])
    exact=raw@co[:,sr]+b[sr]
    base_original=px.ConSSFCNN.to_numpy()
    np.testing.assert_allclose(exact[:,0],base_original,rtol=1.6e-7,atol=1e-6)
    file=next(p for p in parts(h) if '0-1-7' in p.name)
    with np.load(file) as f:
        records=np.concatenate([f[f'point{i}'] for i in range(5)],axis=1)
        observed=records[1][:,sr].astype(float)
        target=records[0][:,sr].astype(float)
        np.testing.assert_allclose(target[:,0],px.SHIFT,rtol=1e-7,atol=1e-7)
        np.testing.assert_allclose(observed[:,0],base_original,rtol=1e-7,atol=1e-7)
        assert np.isfinite(observed).all()
        for k,pos in enumerate(sr):
            e=observed[:,k]-exact[:,k]
            dr=[]
            for p in range(5):
                sl=slice(p*144,p*144+144)
                r=np.corrcoef(target[sl,k],exact[sl,k])[0,1]
                dr.append(r-np.corrcoef(target[sl,k],observed[sl,k])[0,1])
                sign=f['local'][1,where[p],0] if k==0 else np.nan
                if k==0:assert abs(sign-r)<2.e-5
            rows.append(dict(trait=label,column=pos,draw=0 if pos==0 else (pos-2)%500+1,
                         scenario='Original' if pos==0 else SC[(pos-2)//500],n=len(e),
                         abs_error_max=abs(e).max(),RMSE=np.sqrt(np.mean(e*e)),max_change_r=max(abs(np.array(dr)))))
    return rows
def check():
    with np.load(G) as z:
        base,cells,ptr,points=[z[n] for n in ['base','cells','ptr','point']]
    checks=[]
    for h in range(13):
        checks.extend(direct(h,base,cells,ptr,points))
    checks=pd.DataFrame(checks)
    assert checks.abs_error_max.max()<.01 and checks.max_change_r.max()<1e-3
    checks.to_csv(QC/'cpu_validation.csv',index=False)
    support=pd.read_csv(QC/'support.csv')
    baseline=pd.read_csv(QC/'map_check.csv')
    assert len(baseline)==689 # 260 pixel shares and 429 paired metrics
    assert baseline.query('scale==60').error.abs().max()<1.e-5
    assert baseline.query('scale==5').error.abs().max()<.0001
    ctl=baseline.groupby(['scale','metric'])[['error','mask_only_delta']].agg(lambda x:x.abs().max())
    ctl.to_csv(QC/'mask_diagnostic.csv')
    local=pd.read_csv(QC/'point_check.csv')
    assert len(local)==260 and local.error.abs().max()<1.e-5
    anchors=pd.read_csv(QC/'reference_check.csv')
    for sc in SC:assert abs(anchors[sc+'_scale_ratio']-1).max()<.03
    pts=pd.read_csv(OUT/'point_metrics.csv')
    assert len(pts)==520
    paired=pd.read_csv(OUT/'contrast_by_trait.csv')
    assert len(paired)==1170*8
    totals=pd.read_csv(OUT/'overall.csv')
    for col,expected in [('metrics_5m',130),('metrics_60m',143),('within_cell',130)]:
        df=pd.read_csv(OUT/(col+'.csv'))
        assert len(df)==8*expected
        assert np.isfinite(df.select_dtypes('number').values).all()
    raw=pd.read_csv(OUT/'draw_summaries.csv')
    assert len(raw)==20*3002
    for key,g in raw.groupby(['grid','baseline','metric','products','scenario','PLSR']):
        cols=['grid','baseline','metric','products','scenario','PLSR']
        row=totals.set_index(cols).loc[key]
        np.testing.assert_allclose(g['median'].quantile([.025,.5,.975]),row[['median_lo','median','median_hi']].astype(float),atol=1e-8)
        assert np.median(g['n_positive'])==row.n_positive
    print('Archived versus reconstructed and support-only maximum absolute differences')
    print(ctl.to_string())
    print('Point-level CPU recheck',len(checks),checks[['abs_error_max','max_change_r']].max().to_dict())
    print('All comparisons passed.')
if __name__=='__main__':check()
