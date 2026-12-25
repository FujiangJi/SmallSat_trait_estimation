"""Read the field model summary used for Table 1 and examine all primary reference pixels."""
import study_paths as study
from sources import *
import hashlib

def main():
    for d in (A,QA,CACHE,FIG/'source_data'):
        d.mkdir(parents=True,exist_ok=True)
    f=read_table(True)
    val=np.zeros(len(f),int)
    for j in range(5):
        _,te=split_indices(f.index,j)
        val[te]+=1
    assert (val>0).sum()==12808
    stats=pd.read_csv(REPORT).set_index('trait').loc[T]
    summary=[]; checks=[]
    vals=f[['x','y']].copy()
    for s in S:
        mat=f[base.refl_columns(s)].to_numpy(dtype=np.float64)
        assert mat.shape==(19152,8 if s=='Planet' else 160)
        np.save(CACHE/f'X_{s}.npy',mat)
    vals['n_holdouts']=val
    def quant(arr,pr):
        return {f'{pr}_p{x:02d}':k for x,k in zip([0,1,5,25,50,75,95,99,100],
                    np.percentile(arr,[0,1,5,25,50,75,95,99,100]))}
    for i,(t,name,u) in enumerate(zip(T,NAMES,UNITS)):
        m=stats.loc[t]
        mu=trait_value(f['HR_'+t].values,t)
        sd=f['HR_'+t+'_sd'].values
        ru=100*sd/mu
        assert ((mu>0)&(sd>0)&np.isfinite(ru)).all()
        vals[t+'_mean']=mu
        vals[t+'_sd']=sd
        vals[t+'_relative_sd_pct']=ru
        vals[t+'_original_60m']=trait_value(f['upscaled_'+t].values,t)
        # No filter for the figure. Assess leverage of small denominators separately.
        use=mu>np.quantile(mu,.01)
        d=dict(label=name,field=t,unit=u,n_locations=len(f),n_field=int(m.Total_Samples),
               train_R2=m.train_R2,test_R2=m.test_R2,gap_R2=m.train_R2-m.test_R2,
               train_RMSE=m.train_rmse,test_RMSE=m.test_rmse,
               train_NRMSE_pct=m.train_nrmse,test_NRMSE_pct=m.test_nrmse,
               gap_NRMSE_pp=m.test_nrmse-m.train_nrmse,
               train_R2_sd=m.train_R2_sd,test_R2_sd=m.test_R2_sd,
               train_RMSE_sd=m.train_rmse_sd,test_RMSE_sd=m.test_rmse_sd,
               n_relative_sd_gt100=int((ru>100).sum()),rms_sd=np.sqrt(np.mean(sd**2)),
               **quant(mu,'mean'),**quant(sd,'sd'),**quant(ru,'relative_sd_pct'))
        summary.append(d)
        checks.append(dict(label=name,removed_lowest_1pct=int((~use).sum()),min_value=mu.min(),
                     value_p01=np.percentile(mu,1),median_all=np.median(ru),
                     median_above_p01=np.median(ru[use]),delta_median_pp=np.median(ru[use])-np.median(ru),
                     p95_all=np.percentile(ru,95),p95_above_p01=np.percentile(ru[use],95),
                     sd_gt_mean=int((ru>100).sum())))
    out=pd.DataFrame(summary)
    out.to_csv(A/'traits.csv',index=False)
    out[['label','train_R2','test_R2','train_NRMSE_pct','test_NRMSE_pct','n_locations']+
        ['relative_sd_pct_p'+q for q in ('05','25','50','75','95')]].to_csv(FIG/'source_data/summary.csv',index=False)
    pd.DataFrame(checks).to_csv(A/'denominator_check.csv',index=False)
    vals.to_csv(A/'reference_sites.csv.gz',compression={'method':'gzip','compresslevel':3})
    pd.Series(val).value_counts().sort_index().rename_axis('n_holdouts').rename('locations').to_csv(QA/'validation_membership.csv')
    hashes={}
    for p in [REPORT,TABLE,*sorted((CLEAN/'splits').glob('*ids.csv')),study.PLSR]:
        h=hashlib.sha256()
        with p.open('rb') as src:
            while b:=src.read(1<<22):h.update(b)
        hashes[str(p.relative_to(study.REPO if p == study.PLSR else ROOT))]=h.hexdigest()
    (QA/'input_sha256.json').write_text(json.dumps(hashes,indent=2))
    print('Reference summaries computed. n =',len(f))
    print(out[['label','train_R2','test_R2','gap_R2','test_NRMSE_pct','sd_p50','relative_sd_pct_p50','relative_sd_pct_p95']].round(4).to_string(index=False))
    print('Maximum absolute median difference in percentage points', pd.DataFrame(checks).delta_median_pp.abs().max())
if __name__=='__main__':main()
