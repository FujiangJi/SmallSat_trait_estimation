"""Describe original negative associations by within-cell reference variability and location."""
from project import *
def one(h,geo):
    label=L[h]
    with rio.open(HERE/f'maps/{label}_spatial_60m.tif') as ds:
        r=ds.read(3).ravel()[geo['cells']].astype(float)
        n=ds.read(1).ravel()[geo['cells']]
    with np.load(PRE/f'ref{h}.npz') as d:
        m=d['mean'];ok=(d['n_raw']==144)&geo['active']&np.isfinite(r)
        assert np.all(n[ok]==144)
    cor=r[ok]
    offsets=geo['ptr'][:-1][ok]
    ix=offsets[:,None]+np.arange(144)
    sd=m[ix].std(axis=1)
    assert sd.min()>0
    cuts=np.quantile(sd,[.25,.5,.75])
    bins=np.searchsorted(cuts,sd,side='left')
    rows=[]
    for k in [0,1,2,3]:
        mask=bins==k
        val=cor[mask]
        rows.append(dict(trait=label,reference_SD_quartile=k+1,n=len(val),min_SD=sd[mask].min(),max_SD=sd[mask].max(),
                         median_r=np.median(val),negative_n=(val<0).sum(),negative_pct=100*(val<0).mean(),
                         below_minus_half_pct=100*(val<=-.5).mean()))
    return rows
if __name__=='__main__':
    with np.load(G) as z:geo={k:z[k] for k in ['ptr','active','cells']}
    rows=sum([one(h,geo) for h in range(13)],[])
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'negative_by_reference_SD.csv',index=False)
    v=df.pivot(index='trait',columns='reference_SD_quartile',values='negative_pct')
    print(v.loc[L].round(2).to_string())
    print('medians',v.median().round(3).values)
