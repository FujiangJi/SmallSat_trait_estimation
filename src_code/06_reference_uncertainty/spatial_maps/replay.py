"""Replay formal simulation streams inside calibration footprints, including unused neighbours.
Cache two unordered sets in map order. Block ranks are reapplied by the scoring kernel."""
from project import *
import time
from joblib import Parallel,delayed
def replay_path(h):
    p=PRE/f'replay{h}.npy'
    if p.exists() or h<4 or os.environ.get('CACHE_ALL')=='1':return p
    from scan import scratch
    return scratch()/p.name
def run(h,memory=False):
    dest=replay_path(h)
    if dest.exists() and not memory:return
    start=time.time()
    tab=fi.ftab()
    center,blocks,keys=fi.grid(tab)
    perm=fi.ranks(h,len(keys))
    t=T[h];top=fi.cap(t)
    a,r=fi.scales(h,tab)
    mu,sd,raw,ids=fi.fill_subpixels(fi.read_columns(tab),t)
    assert np.array_equal(ids,center)
    mask=raw&(mu>0)&(mu<top)&np.isfinite(sd)&(sd>0)
    if np.isfinite(top):mask&=sd**2<mu*(top-mu)
    count=mask.sum(1)
    mask[np.arange(fi.N),ids]=False
    with np.load(G) as g:
        loc=g['linked']
        bx=g['baseix']
        code=g['block'][bx]
    rank=np.load(PRE/f'rank_{h}.npy')
    np.testing.assert_array_equal(rank[code[::100]],perm[blocks.ravel()[loc[::100]]])
    # At most three workers fill the temporary, internally ordered 11 GB arrays at a time.
    out=np.zeros((len(loc),2,D),np.float32)
    rev=np.full(mu.size,-1,dtype=np.int32);rev[loc]=np.arange(len(loc))
    rev=rev.reshape(mu.shape)
    obs=[np.load(fi.DATA/f'five_{sc}_{h}.npy',mmap_mode='r') for sc in fi.SC]
    target=[np.load(fi.DATA/f'sixty_{sc}_{h}.npy',mmap_mode='r') for sc in fi.SC]
    sel=rev[np.arange(fi.N),ids]
    take=np.where(sel>=0)[0]
    out[sel[take],0]=obs[0][take]
    out[sel[take],1]=obs[2][take] # the map routine will sort again
    err=np.zeros(3);compared=np.zeros(3,dtype=int)
    for lo in range(0,fi.N,48):
        hi=min(lo+48,fi.N);use=mask[lo:hi]
        rows=np.nonzero(use)[0]
        ii=blocks[lo:hi][use]
        pos=np.argsort(rows*len(keys)+ii,kind='stable')
        ordered=rev[lo:hi][use][pos];keep=ordered>=0
        m=mu[lo:hi][use][pos];s=sd[lo:hi][use][pos]
        slices=np.r_[0,np.cumsum(count[lo:hi]-1)[:-1]]
        for k,std in enumerate([s,fi.stress(m,s,top,a)]):
            z=fi.sample(m,std,top,fi.gen(h,21+k,lo))
            out[ordered[keep],k]=z[keep]
            if k==0:
                v=(np.add.reduceat(z,slices,axis=0)+obs[0][lo:hi])/count[lo:hi,None]
                err[0]=max(err[0],np.max(abs(v-target[0][lo:hi])))
                compared[0]+=len(v)
            if lo%480==0:
                z.sort(axis=1)
                z=np.take_along_axis(z,perm[ii[pos]],axis=1)
                v=(np.add.reduceat(z,slices,axis=0)+obs[k+1][lo:hi])/count[lo:hi,None]
                err[k+1]=max(err[k+1],np.max(abs(v-target[k+1][lo:hi])))
                compared[k+1]+=len(v)
    assert np.max(err)<1e-8 and np.isfinite(out).all()
    if memory:
        print('verified in-memory replay',h,err,round(time.time()-start,1),flush=True)
        return out
    tmp=dest.with_suffix('.tmp.npy')
    np.save(tmp,out)
    tmp.replace(dest)
    row=dict(trait=L[h],linked_subpixels=len(loc),centers=len(take),n_s1=compared[0],n_s2=compared[1],n_s3=compared[2],
             max_s1=err[0],max_s2=err[1],max_s3=err[2])
    pd.DataFrame([row]).to_csv(QC/f'replay{h}.csv',index=False)
    print(h,L[h],err,round(time.time()-start,1),flush=True)
if __name__=='__main__':
    ids=list(map(int,sys.argv[1:])) or list(range(13))
    Parallel(n_jobs=int(os.environ.get('WORKERS',4)),backend='loky')(delayed(run)(i) for i in ids)
