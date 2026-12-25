"""Paired contrasts conditional on the existing imagery, repeated PLSR splits and seeds."""
from audit_predictions import *
def flip(x):
    """Two sided exact sign flips of seed contrasts, joint symmetry under H0. T=absolute mean."""
    x=np.asarray(x,float)
    perm=np.array(list(product([-1,1],repeat=len(x))))@x
    return np.mean(np.abs(perm)>=abs(x.sum())-1e-12)
def holm(p):
    p=np.array(p); idx=np.argsort(p)
    a=np.maximum.accumulate(p[idx]*np.arange(len(p),0,-1))
    return np.minimum(1,a[np.argsort(idx)])
def compare():
    raw=pd.read_csv(out/'by_split.csv')
    stats=raw.groupby(['trait','run'])[['R2','NRMSE_pct','RMSE']].mean()
    win=pd.read_csv(out/'windows.csv')
    new=win.merge(stats.reset_index(),on=['run','trait'],how='left',validate='many_to_one')
    assert len(new)==832 and new.notna().all().all()
    pair=[]; desc=[];summary=[]; seeds=[]
    def delta(b,g):
        return dict(delta_R2=g.R2-b.R2,delta_NRMSE_pp=g.NRMSE_pct-b.NRMSE_pct,RMSE_reduction_pct=100*(1-g.RMSE/b.RMSE))
    for n,w,r in settings:
        keys=dict(N=n,W=w,R=r)
        for rawname,t in traits.items():
            f=new[(new.trait==t)&(new.N==n)&(new.W==w)&(new.R==r)]
            bt=f[f.run.str.startswith('baseline_')].set_index('seed').sort_index()
            gt=f[f.run.str.startswith('guided_')].set_index('seed').sort_index()
            assert list(bt.index)==list(range(5)) and list(gt.index)==list(range(3))
            items=[]
            for i in range(3):
                b,g=bt.loc[i],gt.loc[i]
                det=delta(b,g)
                items.append(dict(**keys,trait=t,seed=i,base_R2=b.R2,weight_R2=g.R2,base_NRMSE_pct=b.NRMSE_pct,weight_NRMSE_pct=g.NRMSE_pct,base_RMSE=b.RMSE,weight_RMSE=g.RMSE,**det,
                    window_reduction_pct=100*(1-g.window_mean_band_RMSE/b.window_mean_band_RMSE),
                    outside_reduction_pct=100*(1-g.outside_mean_band_RMSE/b.outside_mean_band_RMSE),
                    both=bool(det['delta_R2']>0 and det['delta_NRMSE_pp']<0)))
            pair.extend(items)
            q=pd.DataFrame(items); b=bt.loc[:2].mean(numeric_only=True);g=gt.mean(numeric_only=True)
            a=delta(b,g)
            desc.append(dict(**keys,trait=t,**a,both_better=bool(a['delta_R2']>0 and a['delta_NRMSE_pp']<0),both_worse=bool(a['delta_R2']<0 and a['delta_NRMSE_pp']>0),
                 n_seeds_both=q.both.sum(),min_delta_R2=q.delta_R2.min(),max_delta_R2=q.delta_R2.max(),
                 min_delta_NRMSE_pp=q.delta_NRMSE_pp.min(),max_delta_NRMSE_pp=q.delta_NRMSE_pp.max(),
                 base_R2=b.R2,weight_R2=g.R2,base_NRMSE_pct=b.NRMSE_pct,weight_NRMSE_pct=g.NRMSE_pct,
                 base_RMSE=b.RMSE,weight_RMSE=g.RMSE,
                 base_sd_R2_5seeds=bt.R2.std(ddof=1),base_sd_NRMSE_pp_5seeds=bt.NRMSE_pct.std(ddof=1),
                 n_weighted=int(b.weighted_bands),window_reduction_pct=100*(1-g.window_mean_band_RMSE/b.window_mean_band_RMSE),
                 outside_reduction_pct=100*(1-g.outside_mean_band_RMSE/b.outside_mean_band_RMSE),
                 p_RMSE=flip(q.RMSE_reduction_pct),p_R2=flip(q.delta_R2),p_NRMSE=flip(q.delta_NRMSE_pp),
                 alt_delta_R2_5v3=g.R2-bt.R2.mean(),alt_delta_NRMSE_pp_5v3=g.NRMSE_pct-bt.NRMSE_pct.mean()))
        d=pd.DataFrame(desc[-13:]); q=pd.DataFrame(pair[-39:])
        for i,f in q.groupby('seed'):
            seeds.append(dict(**keys,seed=i,n_both=f.both.sum(),median_delta_R2=f.delta_R2.median(),median_delta_NRMSE_pp=f.delta_NRMSE_pp.median(),
                 median_RMSE_reduction_pct=f.RMSE_reduction_pct.median()))
        e=pd.DataFrame(seeds[-3:])
        summary.append(dict(**keys,n_both_better=d.both_better.sum(),n_both_worse=d.both_worse.sum(),n_both_all_3=(d.n_seeds_both==3).sum(),
             n_R2_up=(d.delta_R2>0).sum(),n_NRMSE_down=(d.delta_NRMSE_pp<0).sum(),median_delta_R2=d.delta_R2.median(),
             median_delta_NRMSE_pp=d.delta_NRMSE_pp.median(),median_RMSE_reduction_pct=d.RMSE_reduction_pct.median(),
             n_window_better=(d.window_reduction_pct>0).sum(),n_window_and_both=((d.window_reduction_pct>0)&d.both_better).sum(),median_window_reduction_pct=d.window_reduction_pct.median(),
             n_alt_both=((d.alt_delta_R2_5v3>0)&(d.alt_delta_NRMSE_pp_5v3<0)).sum(),
             seed_median_reduction_low=e.median_RMSE_reduction_pct.min(),seed_median_reduction_high=e.median_RMSE_reduction_pct.max(),
             p_seed_medians=flip(e.median_RMSE_reduction_pct)))
    allrows=pd.DataFrame(desc)
    allrows['p_RMSE_Holm104']=holm(allrows.p_RMSE)
    nom=allrows.iloc[:13].copy()
    for key in ['p_RMSE','p_R2','p_NRMSE']:nom[key+'_Holm13']=holm(nom[key])
    pd.DataFrame(pair).to_csv(out/'paired_seeds.csv',index=False)
    summ=pd.DataFrame(summary);summ['p_Holm8']=holm(summ.p_seed_medians)
    summ.to_csv(out/'settings.csv',index=False)
    allrows.to_csv(out/'all_traits.csv',index=False)
    nom.to_csv(out/'nominal.csv',index=False)
    pd.DataFrame(seeds).to_csv(out/'seed_summary.csv',index=False)
    # Paired one-factor comparisons conditional on other two factors, averaged descriptively over ratios/windows/N.
    rows=[]
    for factor,lo,hi in [('N',5,10),('W',10,20),('R',3,10)]:
        subset=[f for f in ['N','W','R'] if f!=factor]+['trait']
        f=allrows.set_index(subset).sort_index()
        cols=['delta_R2','delta_NRMSE_pp','RMSE_reduction_pct']
        z=f.loc[f[factor]==hi,cols]-f.loc[f[factor]==lo,cols]
        assert len(z)==52
        rows.append(dict(factor=factor,low=lo,high=hi,n_matched=len(z),n_high_better_both=((z.delta_R2>0)&(z.delta_NRMSE_pp<0)).sum(),n_high_worse_both=((z.delta_R2<0)&(z.delta_NRMSE_pp>0)).sum(),
            median_high_minus_low_R2=z.delta_R2.median(),median_high_minus_low_NRMSE_pp=z.delta_NRMSE_pp.median(),median_high_minus_low_reduction_pp=z.RMSE_reduction_pct.median()))
    pd.DataFrame(rows).to_csv(out/'factors.csv',index=False)
    print(summ.iloc[:,:14].round(5).to_string(index=False))
    print(pd.DataFrame(seeds[:3]).round(5).to_string(index=False))
    print(nom[['trait','delta_R2','delta_NRMSE_pp','RMSE_reduction_pct','n_seeds_both','p_RMSE','window_reduction_pct']].round(5).to_string(index=False))
    print(pd.DataFrame(rows).round(5).to_string(index=False))
if __name__=='__main__':compare()
