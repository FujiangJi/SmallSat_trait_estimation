"""S1 pilot. Independent, moment-matched marginal draws on the common 5 m grid."""
from sources import *
from joblib import Parallel,delayed
import time
B=10
SEED=24532022
def rms(v):return np.sqrt(np.mean(v*v))

def draw(tab,h):
    t=T[h]
    mu,sd,orig,idx=fill_subpixels(tab,t)
    at=np.arange(len(tab))
    top=100. if t in ('%C','LWC') else (np.inf if t in ('LWC_area','LMA','chl_area') else 1000.)
    # Retain exactly the same support for the adjusted EMIT control and all S1 draws.
    bad_mean=orig&~((mu>0)&(mu<top))
    bad_sd=orig&~bad_mean&~(np.isfinite(sd)&(sd>0))
    bad_var=orig&~(bad_mean|bad_sd)
    if np.isfinite(top):bad_var &= (sd**2>=mu*(top-mu))
    else:bad_var[:]=False
    valid=orig&~(bad_mean|bad_sd|bad_var)
    assert valid[at,idx].all() and (valid.sum(1)>0).all()
    y5=np.empty((B+2,len(tab)))
    y60=np.empty_like(y5)
    y5[0]=trait_value(tab['HR_'+t].to_numpy(),t)
    y5[1]=y5[0]
    y60[0]=trait_value(tab['upscaled_'+t].to_numpy(),t)
    m=mu[valid]; s=sd[valid]
    n=valid.sum(1)
    offsets=np.r_[0,n.cumsum()[:-1]]
    centers=offsets+np.sum(valid&(np.arange(144)[None,:]<idx[:,None]),axis=1)
    np.testing.assert_allclose(m[centers],y5[0],rtol=1e-7)
    y60[1]=np.add.reduceat(m,offsets)/n
    expected60=np.sqrt(np.add.reduceat(s*s,offsets))/n
    if np.isfinite(top):
        r=m/top
        q=m*(top-m)/s**2-1.
        a,b=r*q,(1.-r)*q
        np.testing.assert_allclose(top*a/(a+b),m)
        np.testing.assert_allclose(top*top*a*b/((a+b)**2*(a+b+1)),s*s)
    else:
        a,b=(m/s)**2,s**2/m
        np.testing.assert_allclose(a*b,m)
        np.testing.assert_allclose(a*b*b,s*s)
    audit=dict(trait=NAMES[h],distribution='scaled_beta' if np.isfinite(top) else 'gamma',
          raw_support=int(orig.sum()),invalid_mean=int(bad_mean.sum()),invalid_sd=int(bad_sd.sum()),
          infeasible_variance=int(bad_var.sum()),retained=int(n.sum()),n_cells_affected=int((orig!=valid).any(1).sum()),
          n_5m_removed=0,n_60m_removed=0,min_subpixels=int(n.min()),max_subpixels=int(n.max()),
          mean_abs_control_change_60m=np.mean(abs(y60[1]-y60[0])),max_abs_control_change_60m=np.max(abs(y60[1]-y60[0])))
    records=[]
    for k in range(1,B+1):
        rng=np.random.default_rng(np.random.SeedSequence([SEED,h,k]))
        z=top*rng.beta(a,b) if np.isfinite(top) else rng.gamma(a,b)
        assert np.all(np.isfinite(z)&(z>=0)&(z<=top))
        y5[k+1]=z[centers]
        y60[k+1]=np.add.reduceat(z,offsets)/n
        assert (y5[k+1]>0).all() and (y60[k+1]>0).all()
        for label,base_y,spread,yy in [('5m',y5[1],s[centers],y5[k+1]),('60m',y60[1],expected60,y60[k+1])]:
            delta=yy-base_y
            records.append(dict(trait=NAMES[h],draw=k,resolution=label,n=len(yy),mean_error=delta.mean(),
                target_rms=rms(spread),realized_rms=rms(delta),rms_ratio=rms(delta)/rms(spread),
                standardized_mean=np.mean(delta/spread),standardized_sd=np.std(delta/spread),
                ref_min=yy.min(),ref_max=yy.max(),subpixels_at_bound=int(((z==0)|(z==top)).sum()),
                n_violations=0))
    np.savez_compressed(CACHE/f'draws_{t}.npz',point_id=tab.index.values,y5=y5,y60=y60,
                        sd5=s[centers],sd60=expected60,count=n)
    print('Generated',t,'subpixels excluded',int(orig.sum()-n.sum()),'affected 60 m cells',audit['n_cells_affected'],flush=True)
    return audit,records
if __name__=='__main__':
    tic=time.perf_counter()
    P.mkdir(parents=True,exist_ok=True)
    tab=read_table()
    results=Parallel(n_jobs=3,backend="loky",batch_size=1)(delayed(draw)(tab,h) for h in range(len(T)))
    pd.DataFrame([r[0] for r in results]).to_csv(P/'reference_support.csv',index=False)
    vals=pd.DataFrame([row for r in results for row in r[1]])
    vals.to_csv(P/'draw_diagnostics.csv',index=False)
    print('Draws complete in %.1f s'%(time.perf_counter()-tic))
    print(vals.groupby('resolution').rms_ratio.agg(['mean','min','max']))
