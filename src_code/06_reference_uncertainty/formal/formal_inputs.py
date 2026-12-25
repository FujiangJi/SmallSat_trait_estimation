"""S1-S3 formal analysis. One common reference per draw across products and splits."""
import study_paths as study
from pathlib import Path
import os,sys
W=study.output_dir('10_reference_uncertainty/formal')
sys.path.insert(0, str(study.UNCERTAINTY))
from sources import *
import time
from joblib import Parallel, delayed
from scipy.optimize import brentq
from scipy import special
DATA=W/'draws'; OUT=W/'results'; QC=W/'checks'; FIT=W/'fits'
for d in (DATA,OUT,QC,FIT): d.mkdir(exist_ok=True)
D=500
SC=('S1','S2','S3')
SEED=24532500
N=19152
def cap(t):
    return 100. if t in ('%C','LWC') else (np.inf if t in ('LWC_area','LMA','chl_area') else 1000.)
def ftab():return pd.read_csv(A/'reference_sites.csv.gz').set_index('point_id')
def rms(v):return np.sqrt(np.mean(v*v))
def gen(h,stream,rep=0):
    return np.random.default_rng(np.random.SeedSequence([SEED,h,stream,rep]))
def stress(m,s,top,alpha):
    if not np.isfinite(top):return alpha*s
    # Keep beta parameters positive and never decrease the S1 SD.
    return np.minimum(alpha*s,np.maximum(s,0.99*np.sqrt(m*(top-m))))
def scales(h,tab):
    t=T[h];m=tab[t+'_mean'].values;s=tab[t+'_sd'].values
    r=pd.read_csv(A/'traits.csv').set_index('field').loc[t,'test_RMSE']
    top=cap(t)
    alpha=brentq(lambda a:rms(stress(m,s,top,a))-r,1,20)
    return alpha,r
def sample(m,s,top,rng,d=D):
    if np.isfinite(top):
        q=m*(top-m)/s**2-1.
        assert q.min()>0
        r=m/top
        z=rng.beta((r*q)[:,None],((1.-r)*q)[:,None],size=(len(m),d))
        z*=top
    else:
        z=rng.gamma(((m/s)**2)[:,None],(s*s/m)[:,None],size=(len(m),d))
    assert np.isfinite(z).all() and z.min()>=0 and z.max()<=top
    return z
def grid(tab):
    import rasterio as rio
    with rio.open(MAP/'20220420_LMA_clipped_exclude_vege.tif') as f:
        i,j=map(np.asarray,rio.transform.rowcol(f.transform,tab.x.values,tab.y.values))
        left,upper=f.transform.c,f.transform.f
    # Anchor blocks on 1 km multiples in EPSG 32611. Subpixels straddling an edge
    # use their own block, even if the 60 m parent center falls in its neighbor.
    jj=j[:,None]//12*12+np.arange(144)[None,:]%12
    ii=i[:,None]//12*12+np.arange(144)[None,:]//12
    key=np.floor((left+5*jj+2.5)/1000).astype(int)*10000+np.floor((upper-5*ii-2.5)/1000).astype(int)
    keys,rev=np.unique(key,return_inverse=True)
    return (i%12)*12+j%12,rev.reshape(key.shape),keys
def ranks(h,k):
    return np.argsort(gen(h,12).random((k,D)),axis=1).astype('int32')
def center(h,tab,ids,blocks,keys):
    t=T[h];m=tab[t+'_mean'].values;s=tab[t+'_sd'].values
    a,r=scales(h,tab);top=cap(t)
    s3=stress(m,s,top,a)
    assert abs(rms(s3)-r)<1e-7
    order=ranks(h,len(keys))[blocks[np.arange(N),ids]]
    z1=sample(m,s,top,gen(h,10))
    z2=np.take_along_axis(np.sort(z1,axis=1),order,axis=1)
    z3=np.take_along_axis(np.sort(sample(m,s3,top,gen(h,11)),axis=1),order,axis=1)
    assert np.array_equal(np.sort(z1,axis=1),np.sort(z2,axis=1))
    vals=[]
    for sc,z,std in zip(SC,[z1,z2,z3],[s,s,s3]):
        eps=z-m[:,None]
        np.save(DATA/f'five_{sc}_{h}.npy',z)
        vals.append(dict(trait=NAMES[h],scenario=sc,alpha=a if sc=='S3' else 1.,
            target_rms=rms(std),observed_rms=rms(eps),avg_shift=eps.mean(),
            rms_ratio=rms(eps)/rms(std),min_value=z.min(),max_value=z.max(),n_bound=((z==0)|(z==top)).sum(),
            root_sd_ratio=np.std(eps/std[:,None]),n_sd_limited=(s3<a*s).sum() if sc=='S3' else 0))
    print(t,'5m generated',flush=True)
    return vals

def aggregate(h,tab,ids,blocks,keys):
    start=time.time()
    t=T[h];top=cap(t);alpha,r=scales(h,tab)
    inp=read_columns(tab)
    mu,sd,raw,idx=fill_subpixels(inp,t)
    assert (idx==ids).all()
    mask=raw&(mu>0)&(mu<top)&np.isfinite(sd)&(sd>0)
    if np.isfinite(top): mask&=sd**2<mu*(top-mu)
    count=mask.sum(1)
    mask[np.arange(N),ids]=False
    assert (count-1==mask.sum(1)).all()
    with np.load(CACHE/f'draws_{t}.npz') as p:
        np.testing.assert_array_equal(count,p['count'])
        original=p['y60'][1]
        expected=p['sd60']
    perm=ranks(h,len(keys))
    zc=[np.load(DATA/f'five_{sc}_{h}.npy',mmap_mode='r') for sc in SC]
    output=np.zeros((3,N,D))
    limited=0
    # Work on consecutive parents. Sum the ordered subpixel samples inside each
    # sub-block, then apply the common block permutation. Identical to reordering
    # each pixel separately before averaging. No interpolation of SD.
    for lo in range(0,N,48):
        hi=min(lo+48,N)
        use=mask[lo:hi]
        index=np.nonzero(use)[0]
        codes=blocks[lo:hi][use]
        groups=index*len(keys)+codes
        pos=np.argsort(groups,kind='stable')
        seq=groups[pos]
        offsets=np.r_[0,np.flatnonzero(np.diff(seq))+1]
        rows=seq[offsets]//len(keys)
        rank=perm[seq[offsets]%len(keys)]
        m=mu[lo:hi][use][pos]
        s=sd[lo:hi][use][pos]
        s3=stress(m,s,top,alpha)
        limited+=np.sum(s3<alpha*s)
        for h1,st in [(1,s),(2,s3)]:
            z=sample(m,st,top,gen(h,20+h1,lo))
            if h1==1:
                output[0,lo:hi]=np.add.reduceat(z,np.r_[0,np.cumsum(count[lo:hi]-1)[:-1]],axis=0)
            z.sort(axis=1)
            reduced=np.add.reduceat(z,offsets,axis=0)
            sim=np.take_along_axis(reduced,rank,axis=1)
            np.add.at(output[h1,lo:hi],rows,sim)
    records=[]
    for h1,sc in enumerate(SC):
        y=output[h1]
        y+=zc[h1]; y/=count[:,None]
        assert np.isfinite(y).all() and (y>=0).all() and y.max()<=top
        path=DATA/f'sixty_{sc}_{h}.npy'
        np.save(path,y)
        records.append(dict(trait=NAMES[h],scenario=sc,n_parents=len(y),n_valid=count.sum(),
            limited_noncenter=limited if h1==2 else 0,mean_shift=np.mean(y-original[:,None]),
            rms_change=rms(y-original[:,None]),rms_independent_SD=rms(expected),
            min_value=y.min(),max_value=y.max()))
    pd.DataFrame(records).to_csv(QC/f'support_{h}.csv',index=False)
    print(t,'60m complete %.1f s'%(time.time()-start),flush=True)

def read_columns(tab):
    # Source table stores LDMC in the source water-percentage convention.
    f=tab[['x','y']].copy()
    for t in T:
        f['HR_'+t]=trait_value(tab[t+'_mean'],t)
        f['HR_'+t+'_sd']=tab[t+'_sd']
        f['upscaled_'+t]=trait_value(tab[t+'_original_60m'],t)
    return f

if __name__=='__main__':
    tic=time.time()
    tab=ftab();args=grid(tab)
    assert len(tab)==N
    np.save(DATA/'point_id.npy',tab.index.to_numpy())
    np.save(DATA/'block_codes.npy',args[2][args[1][np.arange(N),args[0]]])
    if '--aggregate' not in sys.argv:
        rows=Parallel(n_jobs=5,backend='loky')(delayed(center)(h,tab,*args) for h in range(13))
        pd.DataFrame(sum(rows,[])).to_csv(QC/'scale_5m.csv',index=False)
        print('5 m elapsed',time.time()-tic,flush=True)
    if '--five' not in sys.argv:
        jobs=int(os.environ.get('AGG_JOBS','9'))
        Parallel(n_jobs=jobs,backend='loky',max_nbytes=None)(delayed(aggregate)(h,tab,*args)
             for h in range(13) if not (QC/f'support_{h}.csv').exists())
        pd.concat([pd.read_csv(QC/f'support_{h}.csv') for h in range(13)]).to_csv(QC/'scale_60m.csv',index=False)
    print('Finished',time.time()-tic,flush=True)
