"""Batched double-precision univariate PLS. Each outcome has its own PRESS curve and refits."""
from formal_inputs import *
import torch as tt
import argparse
from sklearn.model_selection import KFold,train_test_split
tt.set_num_threads(1)
tt.set_grad_enabled(False)
tt.set_default_dtype(tt.float64)
def gpu(x):return tt.as_tensor(x,device='cuda')
def ty(scale,first=0,num=D):
    # Shape: location x (baseline, support control, S1, S2, S3) x trait, flattened.
    ref=np.empty((N,2+num*len(SC),len(T)))
    for h,t in enumerate(T):
        with np.load(CACHE/f'draws_{t}.npz') as z:
            ref[:,:2,h]=z['y5' if scale=='five' else 'y60'][:2].T
    for b,sc in enumerate(SC):
        for h in range(len(T)):
            ref[:,2+num*b:2+num*(b+1),h]=np.load(DATA/f'{scale}_{sc}_{h}.npy',mmap_mode='r')[:,first:first+num]
    assert np.isfinite(ref).all()
    return gpu(ref.reshape((N,-1)))
def gather(z,i):
    return z.index_select(0,i)
def dot(x,y):
    return (x*y).sum(-1,keepdim=True)
def planet(x,y,k,stop):
    Q,R=tt.linalg.qr(x,mode='reduced')
    target=(Q.T@y).T.contiguous()
    Z=R.expand(len(target),8,8).contiguous()
    directions=[]; loads=[]; result=[]
    beta=tt.zeros_like(target)
    for j in range(k):
        w=tt.bmm(target.unsqueeze(1),Z).squeeze(1)
        w=w/tt.linalg.vector_norm(w,dim=1,keepdim=True)
        u=tt.bmm(Z,w.unsqueeze(2)).squeeze(-1)
        norm=dot(u,u)
        p=tt.bmm(u.unsqueeze(1),Z).squeeze(1)/norm
        q=dot(u,target)/norm
        v=w.clone()
        for direction,loading in zip(directions,loads):
            v.addcmul_(direction,dot(loading,w),value=-1.)
        directions.append(v);loads.append(p)
        beta=beta+v*q
        result.append(beta)
        Z.addcmul_(u.unsqueeze(2),p.unsqueeze(1),value=-1.)
        target.addcmul_(u,q,value=-1.)
    bb=tt.stack(result,dim=1)
    if stop is None:return bb
    return bb[tt.arange(len(target),device='cuda'),stop-1]
def solve(x,y,a,stop=None):
    X=gather(x,a)
    xm=X.mean(0)
    X-=xm
    scale=tt.linalg.vector_norm(X,dim=0)
    scale[scale==0]=1.
    X/=scale
    yt=gather(y,a)
    ym=yt.mean(0)
    yt-=ym
    if x.shape[1]==8:
        return planet(X,yt,8,stop)/scale,xm,ym
    c=(yt.T@X).contiguous()
    G=X.T@X
    del yt,X
    b,p=c.shape
    k=30
    weights=tt.empty((b,k,p),device='cuda')
    images=tt.empty_like(weights)
    residual=c.clone()
    coef=tt.zeros_like(c)
    best=tt.empty_like(weights) if stop is None else tt.zeros_like(c)
    for j in range(k):
        v=residual.clone()
        if j:
            for _ in range(2):
                u=tt.bmm(images[:,:j,:],v.unsqueeze(2))
                v-=tt.bmm(u.transpose(1,2),weights[:,:j,:]).squeeze(1)
        z=v@G
        r=tt.rsqrt(dot(z,v))
        v*=r;z*=r
        weights[:,j]=v;images[:,j]=z
        q=dot(c,v)
        coef.addcmul_(v,q)
        residual.addcmul_(z,q,value=-1.)
        if stop is None:
            best[:,j]=coef
        else:
            best=tt.where((stop==j+1)[:,None],coef,best)
    return best/scale,xm,ym
def cv_press(x,y,folds):
    p=x.shape[1]
    k=min(p,30)
    press=tt.zeros((y.shape[1],k),device='cuda')
    for a,b in folds:
        bb,xm,ym=solve(x,y,a)
        xt=gather(x,b)-xm;yt=gather(y,b)-ym
        if p==8:
            q,r=tt.linalg.qr(xt,mode='reduced')
            proj=yt.T@q
            press+=((yt**2).sum(0)-(proj**2).sum(1))[:,None]+((bb@r.T-proj[:,None,:])**2).sum(2)
        else:
            gram=xt.T@xt
            cross=yt.T@xt
            press+=(yt*yt).sum(0)[:,None]+((bb.view(-1,p)@gram).view_as(bb).sub_(cross[:,None,:],alpha=2.)*bb).sum(2)
        del xt,yt,bb
    assert (press>0).all() and tt.isfinite(press).all()
    return press
def plans(idx,j):
    tr,te=split_indices(idx,j)
    inner=[(gpu(tr[a]),gpu(tr[b])) for a,b in KFold(5,shuffle=True,random_state=j).split(tr)]
    draws=[gpu(train_test_split(tr,test_size=.30,random_state=i)[0]) for i in range(20)]
    for u in draws: assert len(u)==10724
    return tr,te,inner,draws
def score(y,p,rng):
    dy=y-y.mean(0)
    dp=p-p.mean(0)
    err=p-y
    mse=tt.mean(err.square(),0)
    r2=tt.sum(dy*dp,0).square()/(tt.sum(dy.square(),0)*tt.sum(dp.square(),0))
    return tt.stack((mse,r2,100*tt.sqrt(mse)/(y.amax(0)-y.amin(0)),100*tt.sqrt(mse)/rng,err.mean(0)),dim=-1)
def one(src,j,X,Y,plan,n,off,where):
    tic=time.time()
    tr,te,inn,draws=plan
    cv=cv_press(X,Y,inn)
    kk=cv.argmin(dim=1)+1
    total=tt.zeros((Y.shape[1],X.shape[1]),device='cuda')
    const=tt.zeros(Y.shape[1],device='cuda')
    for take in draws:
        B,xm,ym=solve(X,Y,take,kk)
        total+=B;const+=ym-B@xm
    total/=len(draws);const/=len(draws)
    ref=gather(Y,gpu(te))
    predicted=gather(X,gpu(te))@total.T+const
    rng=(ref[:,:13].amax(0)-ref[:,:13].amin(0)).repeat(2+3*n)
    stats=[]
    for strategy in ['fixed','refit']:
        pp=predicted[:,:13].repeat(1,2+3*n) if strategy=='fixed' else predicted
        stats.append(score(ref,pp,rng).reshape(-1,13,5))
    stats=tt.stack(stats).cpu().numpy()
    assert np.isfinite(stats).all()
    y0=predicted[:,:13].cpu().numpy()
    cv0=cv[:13].cpu().numpy()
    k=kk.cpu().numpy().reshape(-1,13)
    with np.load(CACHE/f'pilot_{src}_{j}.npz') as z:
        np.testing.assert_array_equal(k[0],z['selected'][:13])
        delta=np.max(abs(y0-z['pred'][:,0,:]))
        dr=np.max(abs(cv0/z['cv'][:13]-1))
        assert delta<1e-4 and dr<1e-5,(src,j,delta,dr)
    # Save the regression slopes and intercepts for mapping and independent checks.
    f=where/f'{src}_{j}.npz'
    tmp=f.with_suffix('.part.npz')
    np.savez(tmp,train=tr,test=te,n=n,offset=off,stats=stats,components=k,delta=delta,press_error=dr,
             coefs=total.cpu().numpy(),constant=const.cpu().numpy(),press=cv.cpu().numpy())
    tmp.replace(f)
    print(src,j,'n',n,'elapsed %.2f'%(time.time()-tic),'max error %.2g'%delta,'max PRESS %.2g'%dr,
          'GPU peak %.1f GB'%(tt.cuda.max_memory_allocated()/1e9),flush=True)
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--sources',nargs='+',default=S[1:])
    a.add_argument('--folds',nargs='+',type=int,default=list(range(5)))
    a.add_argument('--n',type=int,default=D)
    a.add_argument('--off',type=int,default=0)
    args=a.parse_args()
    print(tt.__version__,tt.cuda.get_device_name(0),'seconds start',time.time(),flush=True)
    idx=ftab().index
    np.testing.assert_array_equal(np.load(DATA/'point_id.npy'),idx)
    plans_all=[plans(idx,j) for j in range(5)]
    targets=None;old=''
    where=FIT if args.n==D else W/f'test_{args.n}_{args.off}'
    where.mkdir(exist_ok=True)
    for src in args.sources:
        X=gpu(np.load(CACHE/f'X_{src}.npy'))
        scale='sixty' if src=='EMIT' else 'five'
        for j in args.folds:
            if (where/f'{src}_{j}.npz').exists(): continue
            if scale!=old:
                del targets
                tt.cuda.empty_cache()
                targets=ty(scale,args.off,args.n)
                old=scale
            one(src,j,X,targets,plans_all[j],args.n,args.off,where)
    print('done',time.time(),flush=True)
if __name__=='__main__':main()
