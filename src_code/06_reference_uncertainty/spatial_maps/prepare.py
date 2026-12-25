"""Build the common masks and spectral caches without editing original inputs."""
from project import *
import hashlib,time,json
from concurrent.futures import ThreadPoolExecutor
def spectral(s):
    start=time.time()
    dest=PRE/f'x{s}.npy'
    if dest.exists():return
    src=S[s];f=apply.image_path(src)
    temp=dest.with_suffix('.tmp.npy')
    with np.load(G) as z:
        base=z['base'] if s else z['cells']
        active=z['active']
    with np.load(apply.CACHE/f'{src}_weights.npz') as w:
        bands=w['bands']
        B=w['slope'];A=w['intercept']
    with rio.open(f) as ds:
        nm=([443,490,531,565,610,665,705,865] if src=='Planet' else [int(d.split()[0]) for d in ds.descriptions])
        ix=[nm.index(int(b.split('_')[-2])) for b in bands]
        assert len(ix)==len(B)==len(set(ix))
        H0,W0=(H,W) if s else ds.shape
        order_rows=base//W0
        # Use row limits of complete EMIT footprints. Within each band of rows
        # the common ordering is by native EMIT cell, then by 5 m centre.
        groups=np.arange(0,H0+120,120) if not s else np.r_[0,np.arange(112,H0,120),H0]
        x=np.lib.format.open_memmap(temp,mode='w+',shape=(len(base),len(ix)),dtype='float32')
        done=0
        for top,end in zip(groups,groups[1:]):
            end=min(H0,end)
            i,j=np.searchsorted(order_rows,[top,end])
            assert i==done
            if j==i:continue
            dx=base[i:j]%W0;dy=order_rows[i:j]-top
            assert dy.min()>=0 and dy.max()<end-top
            cube=np.empty((end-top,ds.width,ds.count),np.float32)
            ds.read(window=rio.windows.Window(0,int(top),ds.width,int(end-top)),out=cube.transpose(2,0,1))
            spec=np.ascontiguousarray(cube[dy,dx][:,ix])
            valid=(np.isfinite(spec).all(1)&(spec!=0).any(1))
            if not s:
                assert valid[active[i:j]].all()
                spec[~active[i:j]]=0
            else:assert valid.all()
            x[i:j]=spec
            done=j
        assert done==len(x)
    sample=np.arange(0,len(x),119 if s else 4)
    if not s:sample=sample[active[sample]]
    subset=x[sample].astype(float)
    pred=subset@B+A
    # Orthogonal re-expression in float64, full rank, no band truncation.
    mu=subset.mean(0)
    U=np.linalg.eigh((subset-mu).T@(subset-mu))[1][:,::-1]
    np.savez(PRE/f'basis{s}.npz',U=U,mu=mu)
    for h in (2,3,7):
        arr,aff=orig.checked_read(src,L[h])
        np.testing.assert_allclose(pred[:,h],arr.ravel()[base[sample]],rtol=1.5e-7,atol=1e-6)
    x.flush();del x
    temp.replace(dest)
    print('spectra',src,len(base),'time',round(time.time()-start,2),flush=True)
def ref(h):
    with np.load(G) as z:base,ptr,ev,cell,pt=[z[n] for n in ['base','ptr','active','cells','point']]
    top=fi.cap(T[h])
    with rio.open(refpath(h)) as ds:
        raw=ds.read(1)
        sd=ds.read(2).ravel()[base].astype(float)
    yy=raw.ravel()[base]
    m=fi.trait_value(yy.astype(float),T[h])
    mask=np.isfinite(yy)&(yy>=0)&(m>0)
    valid=mask&(m<top)&np.isfinite(sd)&(sd>0)
    if np.isfinite(top):valid&=(sd**2<m*(top-m))
    old=pd.read_csv(M5/'pixel_counts.csv').query('trait==@L[@h]') if False else pd.read_csv(M5/'pixel_counts.csv').set_index('trait').loc[L[h]].iloc[0]
    footprint=np.zeros(H*W,dtype=bool)
    footprint[base[mask]]=True
    assert old.mask_sha256==hashlib.sha256(np.packbits(footprint).tobytes()).hexdigest()
    original=np.add.reduceat(mask.astype('int32'),ptr[:-1])
    new=np.add.reduceat(valid.astype('int32'),ptr[:-1])
    ok=ev&(original>0);ok2=ev&(new>0)
    with np.load(M60/f'pairs_{L[h]}.npz') as ref:
        idx=ref['em_row']*311+ref['em_col']
        np.testing.assert_array_equal(idx,cell[ok])
        np.testing.assert_array_equal(original[ok],ref['subpixels'])
        oldmean=np.add.reduceat(np.where(mask,m,0.),ptr[:-1])[ok]/original[ok]
        maxdelta=np.max(np.abs(oldmean-ref['values'][:,0]))
        assert maxdelta<1e-5
    assert np.all(new[pt]==original[pt])
    np.savez(PRE/f'ref{h}.npz',mean=m,sd=sd,valid=valid,mask=mask,n=new,n_raw=original)
    res=dict(trait=L[h],original_5m=int(mask.sum()),used_5m=int(valid.sum()),excluded=int((mask&~valid).sum()),
             original_60m=int(ok.sum()),used_60m=int(ok2.sum()),full_cells=int((ok2&(new==144)).sum()),
             affected_cells=int((ev&(original!=new)).sum()),original_local=int(original[pt].sum()),used_local=int(new[pt].sum()),max_ref_delta=maxdelta)
    print(res,flush=True)
    return res
if __name__=='__main__':
    todo=sys.argv[1:] or ['spectra','reference']
    if 'reference' in todo:
        with ThreadPoolExecutor(4) as p:rows=list(p.map(ref,range(13)))
        pd.DataFrame(rows).to_csv(QC/'support.csv',index=False)
    if 'spectra' in todo:
        with rio.Env(GDAL_CACHEMAX=128*1024**2),ThreadPoolExecutor(2) as p:
            list(p.map(spectral,[0,1,7,2,3,4,5,6,8,9,10]))
