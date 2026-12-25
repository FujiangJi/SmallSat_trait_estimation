"""Paired full-footprint simulations on original 5 m and Fig. 5 supports.
All 500 draws are processed together. Work is checkpointed by trait and scene strip.
"""
import ctypes as c,sys,time,os,argparse
import torch as tt
from project import *
from replay import replay_path
from scan import pathx
tt.set_num_threads(1)
tt.backends.cuda.matmul.allow_tf32=False
tt.set_grad_enabled(False)
device='cuda'
C=512
K=2+3*D
F=48
MODES=['Fixed','Refitted']
REPLAY_RAM={}
def gpu(a):return tt.as_tensor(a,device=device)
_buffers={}
def upload(array):
    key=tuple(array.shape[1:])
    if key not in _buffers:
        _buffers[key]=tt.empty((C*144,*key),dtype=tt.float32,pin_memory=True)
    stage=_buffers[key][:len(array)]
    np.copyto(stage.numpy(),array)
    return stage.to(device)
def cpu(a):return a.detach().cpu().numpy()
def routine():
    dll=c.CDLL(str(PRE/'map.so'))
    kernel=dll.tile
    kernel.restype=c.c_int
    kernel.argtypes=[c.c_int,c.c_int]+[c.c_void_p]*5+[c.c_int]+[c.c_void_p]*4
    return kernel
def sim(m,s,top,rng):
    # Draw Gamma variates with the required moments. A beta variable is the
    # ratio of two independent gamma variates with unit scale.
    if not np.isfinite(top):
        shape=(m/s).square()
        return tt._standard_gamma(shape[:,None].expand(-1,D),generator=rng)*((s*s/m)[:,None])
    v=m/top
    df=m*(top-m)/s.square()-1
    a,b=v*df,(1-v)*df
    # The augmentation identity works for small shapes whose Gamma draws
    # would otherwise be rounded to zero.
    def log_gamma(k):
        u=tt._standard_gamma((k+1)[:,None].expand(-1,D),generator=rng)
        z=tt.rand(u.shape,device=device,dtype=tt.float64,generator=rng)
        return u.log_().add_(z.log_()/k[:,None])
    return tt.sigmoid(log_gamma(a)-log_gamma(b))*top
class Ref:
    def __init__(self,h,geo):
        self.h=h;self.g=geo
        with np.load(PRE/f'ref{h}.npz') as z:
            for n in z.files:setattr(self,n,z[n])
        self.replay=REPLAY_RAM.pop(h) if h in REPLAY_RAM else np.load(replay_path(h),mmap_mode='r')
        self.rank=gpu(np.load(PRE/f'rank_{h}.npy')).long()
        self.top=fi.cap(T[h])
        self.alpha=pd.read_csv(fi.QC/'scale_5m.csv').query('scenario=="S3"').alpha.values[h]
    def draw(self,i,j):
        bx=self.g['baseix'];block=self.g['block'][i:j]
        lo,hi=np.searchsorted(bx,[i,j])
        loc=bx[lo:hi]-i
        keep=self.valid[i:j]
        ext=keep.copy()
        ext[loc]=False
        new=gpu(np.flatnonzero(ext))
        replay=upload(self.replay[lo:hi])
        old=gpu(loc).long()
        m=gpu(self.mean[i:j][ext]);s=gpu(self.sd[i:j][ext])
        t=self.top
        large=s*self.alpha
        if np.isfinite(t):large=tt.minimum(large,tt.maximum(s,.99*(m*(t-m)).sqrt()))
        ranks=self.rank[gpu(block).long()]
        y=tt.empty((j-i,K),dtype=tt.float32,device=device)
        y[:,0]=gpu(np.where(self.mask[i:j],self.mean[i:j],-1.).astype('f4'))
        y[:,1]=gpu(np.where(keep,self.mean[i:j],-1.).astype('f4'))
        rng=tt.Generator(device=device)
        rng.manual_seed(21375140+100000000*self.h+int(i))
        z=tt.empty((j-i,D),device=device,dtype=tt.float32)
        for part,sig in enumerate([s,large]):
            z[old]=replay[:,part]
            z[new]=sim(m,sig,t,rng).float()
            if not part:y[:,2:2+D]=z
            sorted_samples=tt.sort(z,dim=1).values
            y[:,2+(part+1)*D:2+(part+2)*D]=tt.gather(sorted_samples,1,ranks)
        # Underflow can occur for an extremely small positive reference. Keep
        # the pixel and classify such pairs as outside both tolerance thresholds.
        y[gpu(~keep),2:]=-1.
        return y
class Product:
    def __init__(self,s):
        self.s=s
        self.x=np.load(pathx(s),mmap_mode='r')
        with np.load(PRE/f'basis{s}.npz') as w:
            self.mu=gpu(w['mu']);self.U=gpu(w['U'])
        with np.load(PRE/f'weights{s}.npz') as w:
            self.co=gpu(w['co']);self.a=gpu(w['a'])
        self.B=(self.U.T@self.co).float().contiguous()
        self.inter=(self.mu@self.co+self.a).float().contiguous()
    def input(self,i,j):
        x=upload(self.x[i:j]).double()
        basis=((x-self.mu)@self.U).float()
        return x,basis
    def predict(self,h,raw,basis,verify):
        co=self.co[h];a=self.a[h]
        # Only the final multiplication uses single precision in an orthogonal
        # basis. Keep all 160 bands (8 PlanetScope bands) and double-precision controls.
        pred=tt.addmm(self.inter[h],basis,self.B[h])
        p0=(raw@co[:,0]+a[0]).float()
        pred[:,:2]=p0[:,None]
        check=None
        if verify:
            r=raw[::max(1,len(raw)//256)]
            y=r@co+a
            err=abs(y-pred[::max(1,len(raw)//256)])
            check=tt.stack([err.max(),(err/(1+y.abs())).max(),err.square().mean(),y.square().mean()])
        return pred,check
def extract(ref,src,buf,em,offset,active,mode,op):
    nc=len(active)
    extra=tt.empty((2 if mode==2 else 0,nc,K),dtype=tt.float32,device=device)
    avg=tt.empty_like(extra)
    rc=op(nc,K,offset.data_ptr(),active.data_ptr(),ref.data_ptr(),src.data_ptr(),em.data_ptr(),mode,
          buf.data_ptr(),extra.data_ptr(),avg.data_ptr(),tt.cuda.current_stream().cuda_stream)
    if rc:raise RuntimeError(('tile',rc))
    sums=buf.sum(0)
    sums[30:34:2]=buf[:,30:34:2].amin(dim=0)
    sums[31:34:2]=buf[:,31:34:2].amax(dim=0)
    return sums,extra,avg
def diagnostic_maps(extra,avg,em,planet):
    # For ConSSFCNN only. Preserve the sign of the association within each footprint.
    def summarize(v):
        out=[v[...,0],v[...,1]]
        for i in range(3):
            m=v[...,2+i*D:2+(i+1)*D]
            out.extend([m.mean(-1),(m<0).float().mean(-1),tt.isfinite(m).float().mean(-1)])
        return tt.stack(out,-1)
    result={'local':summarize(extra)}
    delta=(avg[1]-avg[0]).abs()-(em-avg[0]).abs()
    result['vs_emit']=summarize(delta)
    if planet is not None:result['vs_planet']=summarize((avg[1]-avg[0]).abs()-(planet-avg[0]).abs())
    return result
def run(h,products,geo,limit=0):
    tic=time.time()
    ss=list(products)
    file=PART/('map_'+str(h)+'_'+'-'.join(map(str,ss))+('_pilot' if limit else '')+'.npz')
    if file.exists() and not limit:return
    kernel=routine()
    ref=Ref(h,geo)
    ptr,act,pt=geo['ptr'],geo['active'],geo['point']
    nc=len(act)
    co=tt.zeros((len(ss),F,K),device=device,dtype=tt.float64)
    qstats=tt.zeros((3,7),device=device,dtype=tt.float64)
    baseclock=time.time()
    checks=[];selected={};maps={}
    print('START',L[h],ss,'setup %.1f'%(time.time()-tic),flush=True)
    for m,lo in enumerate(range(0,nc,C)):
        if limit and m>=limit:break
        hi=min(lo+C,nc)
        start,end=int(ptr[lo]),int(ptr[hi])
        offsets=gpu(ptr[lo:hi+1]-start)
        active=gpu(act[lo:hi].astype('uint8'))
        valid_pt=np.where((pt>=lo)&(pt<hi))[0]
        y=ref.draw(start,end)
        if m%16==0 or len(valid_pt):
            assert tt.isfinite(y).all()
        # Moment checks evaluated on a systematic set of dispersed cells.
        if m%5==0:
            v=y[::13]
            ok=v[:,1]>0
            vals=v[ok,2:].reshape(-1,3,D).double()
            shift=vals-v[ok,1,None,None]
            sd0=ref.sd[start:end:13][cpu(ok)];mn=ref.mean[start:end:13][cpu(ok)]
            st=fi.stress(mn,sd0,ref.top,ref.alpha)
            target=np.array([sd0@sd0,sd0@sd0,st@st])*D
            qstats[:,0]+=len(shift)*D
            qstats[:,1]+=shift.sum((0,2))
            qstats[:,2]+=shift.square().sum((0,2))
            qstats[:,3]+=gpu(target)
            qstats[:,4]+=(vals==0).sum((0,2))
            qstats[:,5]+=((vals[:,0].sort(1).values!=vals[:,1].sort(1).values).sum())
            qstats[:,6]+=(vals<0).sum((0,2))
        buf=tt.empty((hi-lo,F,K),dtype=tt.float64,device=device)
        planet=None
        for k,s in enumerate(ss):
            p=products[s]
            a,b=(lo,hi) if s==0 else (start,end)
            raw,projected=p.input(a,b)
            prediction,check=p.predict(h,raw,projected,m%20==0 or m==1)
            if check is not None:checks.append(tt.cat([gpu([m,s]).double(),check]))
            if not s:em=prediction
            mode=0 if not s else (2 if s in (1,7) else 1)
            totals,corr,avg=extract(y,prediction,buf,em,offsets,active,mode,kernel)
            co[k,:30]+=totals[:30]
            co[k,34:]+=totals[34:]
            if m==0:co[k,30:34]=totals[30:34]
            else:
                co[k,30:34:2]=tt.minimum(co[k,30:34:2],totals[30:34:2])
                co[k,31:34:2]=tt.maximum(co[k,31:34:2],totals[31:34:2])
            if s==1:planet=avg[1].clone()
            if s==7:
                for key,value in diagnostic_maps(corr,avg,em,planet).items():
                    maps.setdefault(key,[]).append(cpu(value))
                for ix in valid_pt:
                    sl=slice(ptr[pt[ix]]-start,ptr[pt[ix]+1]-start)
                    assert sl.stop-sl.start==144
                    selected['point'+str(ix)]=cpu(tt.stack((y[sl],prediction[sl])))
                    selected['em'+str(ix)]=cpu(em[pt[ix]-lo])
            if m==0 and s in (1,7):
                selected[f'first{s}']=cpu(tt.stack([y[:410,[0,1,4,D+13,K-7]],prediction[:410,[0,1,4,D+13,K-7]]]))
            del prediction,raw,projected,avg,corr
        del em,buf,y
        if m%20==0 or limit:
            tt.cuda.synchronize()
            print(h,lo,'%.2fs'%(time.time()-baseclock),'mem %.1f'%(tt.cuda.max_memory_allocated()/1e9),flush=True)
    checks=cpu(tt.stack(checks))
    qstats=cpu(qstats)
    vals=cpu(co)
    assert np.isfinite(vals).all() and np.isfinite(checks).all()
    assert qstats[:,5:].sum()==0
    assert np.max(checks[:,4].clip(min=0)/checks[:,5].clip(min=1e-20))<1.e-9
    if not limit:
        for k,s in enumerate(ss):
            assert vals[k,0,0]==ref.mask.sum() and (vals[k,0,1:]==ref.valid.sum()).all()
            assert (vals[k,13,1:]==np.sum((ref.n>0)&act)).all()
        if 7 in ss:assert 'point4' in selected
    temp=file.with_suffix('.tmp.npz')
    np.savez(temp,sources=ss,h=h,sums=vals,checks=checks,diagnostic=qstats,**selected,
         **{key:np.concatenate(v,axis=-2) for key,v in maps.items()})
    temp.replace(file)
    print('DONE',h,L[h],'%.2fs'%(time.time()-tic), 'rms',np.sqrt(qstats[:,2]/qstats[:,3]),flush=True)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--traits',type=int,nargs='+',default=list(range(13)))
    ap.add_argument('--sources',type=int,nargs='+',default=[0,1,7,2,3,4,5,6,8,9,10])
    ap.add_argument('--limit',type=int,default=0)
    ap.add_argument('--wait',action='store_true')
    args=ap.parse_args()
    assert args.sources[0]==0 and len(set(args.sources))==len(args.sources)
    print('device',tt.cuda.get_device_name(0),tt.__version__,flush=True)
    with np.load(G) as g:geo={k:g[k] for k in ['point','active','ptr','block','baseix']}
    products={s:Product(s) for s in args.sources}
    for h in args.traits:
        while args.wait and not replay_path(h).exists():time.sleep(5)
        run(h,products,geo,args.limit)
if __name__=='__main__':main()
