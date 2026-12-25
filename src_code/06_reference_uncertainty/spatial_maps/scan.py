"""Sequential, bounded-memory alternative to prepare.spectral for large, uncompressed GeoTIFFs."""
from project import *
import tifffile,time,os,tempfile
import mmap,ctypes as ct
def scratch():
    f=PRE/'diskpath.txt'
    if not f.exists():f.write_text(tempfile.mkdtemp(prefix='shift_map_spectra_'))
    root=Path(f.read_text().strip())
    assert root.name.startswith('shift_map_spectra_') and root.is_dir()
    return root
def pathx(s):
    out=PRE/f'x{s}.npy'
    if out.exists():return out
    return scratch()/out.name
def readfile(s):
    dest=pathx(s)
    if dest.exists():return
    name=S[s]
    path=apply.image_path(name)
    with np.load(G) as geo:idx=geo['base']
    with np.load(apply.CACHE/f'{name}_weights.npz') as w:
        B=w['slope'];A=w['intercept'];bands=w['bands']
    with rio.open(path) as ds:
        nm=[int(d.split()[0]) for d in ds.descriptions]
        col=np.array([nm.index(int(b.split('_')[-2])) for b in bands])
    with tifffile.TiffFile(path) as d:
        a=d.pages[0];offs=np.asarray(a.dataoffsets)
        assert a.shape==(H,W,201) and a.dtype==np.float32 and len(offs)==H
        assert np.all(np.array(a.databytecounts)==4*W*201)
    tmp=dest.with_suffix('.tmp.npy')
    stop=tmp.with_suffix('.stop')
    pos=int(stop.read_text()) if stop.exists() and tmp.exists() else 0
    part=np.lib.format.open_memmap(tmp,mode='r+' if pos else 'w+',shape=(len(idx),len(col)),dtype='float32')
    rows=idx//W
    start=time.time()
    steps=np.r_[0,np.arange(232,H,240),H]
    print('start',name,'chunk',pos,flush=True)
    direct=os.environ.get('DIRECT','1')=='1'
    fast=(PRE/'gather.so').is_file()
    if fast:
        fn=ct.CDLL(str(PRE/'gather.so')).assemble
        ptr=ct.c_void_p;I=ct.c_int
        fn.argtypes=[ptr,ptr,ptr,I,ptr,I,I,I,ptr]
    if direct:buffer=mmap.mmap(-1,820*1024**2)
    with open(path,'rb',buffering=0,opener=lambda nm,fl:os.open(nm,fl|(os.O_DIRECT if direct else 0))) as f:
        os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_SEQUENTIAL)
        for k,(lo,hi) in enumerate(zip(steps,steps[1:])):
            if k<pos:continue
            i,j=np.searchsorted(rows,[lo,hi])
            if j==i:continue
            # Uncompressed pixel-interleaved strips occasionally have a gap between rows.
            off=offs[lo:hi];begin=off.min();end=off.max()+W*201*4
            assert end-begin<2100000000
            if direct:
                first=int(begin)//4096*4096
                size=((int(end)-first+4095)//4096)*4096
                assert size<=len(buffer)
                blob=memoryview(buffer)[:size]
                got=os.preadv(f.fileno(),[blob],first)
                assert got>=int(end)-first
            else:
                f.seek(int(begin))
                blob=f.read(int(end-begin))
                assert len(blob)==int(end-begin)
            assert ((off-begin)%4==0).all()
            ar=np.frombuffer(blob,dtype='<f4',offset=int(begin)-first if direct else 0,count=int(end-begin)//4)
            uy=rows[i:j]-lo;ux=idx[i:j]%W
            assert uy.min()>=0 and uy.max()<hi-lo
            # Gather in short batches to avoid copying unused spectra to the output.
            if fast:
                where=((off-begin)//4).astype('int64')
                assert int(where.max())+201*W<=len(ar)
                ret=fn(ar.ctypes.data,where.ctypes.data,idx[i:j].ctypes.data,j-i,col.ctypes.data,len(col),
                       int(lo),W,part[i:j].ctypes.data)
                assert ret==0,(s,k,ret)
            for off0 in range(0,0 if fast else len(ux),50000):
                xxx=ux[off0:off0+50000];yyy=uy[off0:off0+50000]
                address=(off[yyy]-begin)//4+xxx*201
                temp=ar[address[:,None]+col]
                assert np.isfinite(temp).all() and (temp!=0).any(1).all()
                part[i+off0:i+off0+len(xxx)]=temp
            del ar
            if direct:blob.release()
            del blob
            stop.write_text(str(k+1))
            if k%4==0:print(name,'row',hi,'elapsed',round(time.time()-start,1),flush=True)
    test=np.arange(0,len(part),119)
    testX=part[test].astype(float)
    pred=testX@B+A
    for h in [2,3,7]:
        v,_=orig.checked_read(name,L[h])
        np.testing.assert_allclose(pred[:,h],v.ravel()[idx[test]],rtol=1.5e-7,atol=1e-6)
    mu=testX.mean(0)
    U=np.linalg.eigh((testX-mu).T@(testX-mu))[1][:,::-1]
    np.savez(PRE/f'basis{s}.npz',U=U,mu=mu)
    part.flush();del part
    tmp.replace(dest)
    print('completed',name,round(time.time()-start,1),flush=True)
if __name__=='__main__':
    ids=list(map(int,sys.argv[1:])) or [7,2,3,4,5,6,8,9,10]
    for s in ids:readfile(s)
