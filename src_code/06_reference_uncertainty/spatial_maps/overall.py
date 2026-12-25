"""Within-draw paired summaries. Percent differences are percentage points for coverage."""
from summaries import *
def report():
    with np.load(OUT/'comparisons.npz') as f:
        names=pd.DataFrame(f['columns'],columns=['trait','product','baseline','grid','metric'])
        arr=f['values'];winners=f['winners']
    assert winners.shape==(13,2,2,1502)
    assert len(names)==117*10 and not names.duplicated().any()
    assert np.isfinite(arr).all()
    k=['grid','baseline','metric']
    summaries=[];all_draws=[];conv=[];rank=[];keep=[]
    for sc,mode,i,sl in groups():
        n=sl.stop-sl.start
        vec=np.arange(n)+1 if n>1 else [0]
        a=winners[:,0,i,sl];b=winners[:,1,i,sl]
        if sc=='Original':
            np.testing.assert_array_equal(a,b)
            assert (a==7).sum()==9 and (a==0).sum()==4
        meta=dict(scenario=sc,PLSR=mode,draws=n)
        for j,prod in enumerate(P):
            r=(a==j).sum(0);e=(b==j).sum(0);both=((a==j)&(b==j)).sum(0)
            rank.append(dict(**meta,product=prod,**q(r,'best_R2'),**q(e,'best_RMSE'),**q(both,'best_both'),
                            mean_both=both.mean(),prob_best_in_at_least_seven=(both>=7).mean()))
        original=winners[:,0,0,0,None]
        kept=((a==original)&(b==original))
        keep.append(dict(**meta,**q(kept.sum(0),'retained_both'),**q(((a==7)&(b==7)).sum(0),'ConSSFCNN'),
                         **q(((a==0)&(b==0)).sum(0),'EMIT'),same_winners_every_trait=int((kept.sum(0)==13).sum())))
        for (grid,baseline,metric),ix in names.groupby(k).groups.items():
            assert len(ix)==117
            for products in ['All nine','ConSSFCNN']:
                ids=ix if products=='All nine' else ix[names.loc[ix,'product']=='ConSSFCNN']
                x=arr[ids,i,sl]
                total=len(x)
                assert total==(117 if products=='All nine' else 13)
                v=np.median(x,axis=0);win=(x>0).sum(0)
                key=dict(grid=grid,baseline=baseline,metric=metric,products=products,scenario=sc,PLSR=mode)
                if sc=='Original' and products=='All nine' and metric.startswith('gain_'):assert win[0]==106
                summaries.append(dict(**key,pairs=total,**q(v,'median'),**q(win,'n_positive'),
                    positive_draws=int((v>0).sum()),draws=n,pairs_always_positive=int((x.min(1)>0).sum()),
                    pairs_median_positive=int((np.median(x,axis=1)>0).sum())))
                all_draws.append(pd.DataFrame(dict(**key,draw=vec,median=v,n_positive=win)))
                if n>1:
                    ref=np.quantile(v,[.025,.5,.975])
                    for l,u in [(0,100),(0,250),(250,500),(0,500)]:
                        lo,mid,hi=np.quantile(v[l:u],[.025,.5,.975])
                        conv.append(dict(**key,first=l+1,last=u,median=mid,low=lo,high=hi,
                                  delta_vs_full=mid-ref[1],max_endpoint_shift=max(abs(hi-ref[2]),abs(lo-ref[0]))))
    full=pd.DataFrame(summaries)
    for name,v in [('overall',full),('rank_summary',pd.DataFrame(rank)),('ranking_stability',pd.DataFrame(keep)),
                  ('convergence',pd.DataFrame(conv)),('draw_summaries',pd.concat(all_draws,ignore_index=True))]:
        v.to_csv(OUT/(name+'.csv'),index=False)
    print(full.query('products=="All nine" and PLSR!="Fixed" and scenario!="Matched mask" and metric in ["gain_20_pp","gain_30_pp","relative_RMSE_reduction"]').iloc[:,:13].round(3).to_string(index=False))
    print(pd.DataFrame(keep).round(2).to_string(index=False))
if __name__=='__main__':report()
