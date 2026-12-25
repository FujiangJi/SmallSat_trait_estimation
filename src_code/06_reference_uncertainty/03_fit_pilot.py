"""Exact PLS1 fits for the pilot. Batched independent targets, one component search per target."""
from sources import *
import argparse,time
from joblib import Parallel,delayed
from sklearn.model_selection import KFold,train_test_split

def targets(idx,em):
    draws=[]
    for t in T:
        with np.load(CACHE/f'draws_{t}.npz') as f:
            np.testing.assert_array_equal(f['point_id'],idx)
            y=f['y60' if em else 'y5']
            if not em:
                np.testing.assert_array_equal(y[0],y[1])
                y=y[1:]
            draws.append(y.T)
    return np.ascontiguousarray(np.stack(draws,axis=-1).reshape(len(idx),-1))

def dot(a,b):
    return np.einsum('ij,ij->i',a,b)

def narrow_band_paths(x,y,k):
    # PlanetScope is nearly rank deficient. Orthogonal compression of X preserves
    # its singular values. Work directly on the score vectors without forming X'X.
    Q,R=np.linalg.qr(x,mode='reduced')
    target=(Q.T@y).T.copy()
    Z=np.broadcast_to(R,(target.shape[0],)+R.shape).copy()
    loads=[];directions=[]
    result=np.empty((*target.shape,k))
    beta=np.zeros_like(target)
    for j in range(k):
        w=np.einsum('trp,tr->tp',Z,target)
        w/=np.linalg.norm(w,axis=1)[:,None]
        score=np.einsum('trp,tp->tr',Z,w)
        d=dot(score,score)
        p=np.einsum('trp,tr->tp',Z,score)/d[:,None]
        q=dot(score,target)/d
        v=w.copy()
        for direction,loading in zip(directions,loads):
            v-=direction*dot(loading,w)[:,None]
        directions.append(v); loads.append(p)
        beta+=v*q[:,None]
        result[:,:,j]=beta
        Z-=score[:,:,None]*p[:,None,:]
        target-=score*q[:,None]
    return result

def paths(x,y,k,stop=None):
    # Center and scale X exactly as in PLSRegression up to a common sample-count factor.
    # Each row is an independent trait/realization fit. A-orthogonal directions span
    # the same score space as PLS1. Double projection limits loss of orthogonality.
    n,p=x.shape
    xm=x.mean(0);ym=y.mean(0)
    x=x-xm
    scale=np.sqrt(np.einsum('ij,ij->j',x,x))
    # The original standardized PLS fit leaves centered constant bands at zero.
    scale[scale==0]=1.
    x/=scale
    if p==8:
        bb=narrow_band_paths(x,y-ym,k)/scale[None,:,None]
        if stop is not None:bb=bb[np.arange(len(stop)),:,stop-1]
        return bb,xm,ym
    C=x.T@(y-ym)
    A=x.T@x
    c=np.ascontiguousarray(C.T)
    residual=c.copy()
    count=len(c)
    directions=np.empty((k,count,p))
    images=np.empty_like(directions)
    coef=np.zeros_like(c)
    result=np.empty((count,p,k)) if stop is None else np.empty_like(c)
    for j in range(k):
        v=residual.copy()
        if j:
            for _ in range(2):
                w=np.einsum('jti,ti->jt',images[:j],v)
                v-=np.einsum('jti,jt->ti',directions[:j],w)
        z=v@A
        denom=dot(z,v)
        if np.any(denom<=0):raise ValueError('Singular PLS direction')
        norm=np.sqrt(denom)[:,None]
        v/=norm;z/=norm
        directions[j]=v;images[j]=z
        q=dot(c,v)[:,None]
        coef+=v*q
        residual-=z*q
        if stop is None:
            result[:,:,j]=coef/scale
        else:
            active=stop==j+1
            result[active]=coef[active]/scale
    return result,xm,ym

def press_evaluate(x,y,parts,k):
    press=np.zeros((y.shape[1],k))
    for a,b in parts:
        beta,xm,ym=paths(x[a],y[a],k)
        xt=x[b]-xm;yt=y[b]-ym
        if x.shape[1]==8:
            trial=xt@beta.transpose(1,0,2).reshape(8,-1)
            press+=np.sum((trial.reshape(len(b),y.shape[1],k)-yt[:,:,None])**2,axis=0)
            continue
        # Score all K prefixes on the held-out inner fold using sums of squares.
        gram=xt.T@xt
        cross=yt.T@xt
        block=beta.transpose(0,2,1).copy().reshape(-1,x.shape[1])
        q=(block@gram).reshape(beta.shape[0],k,-1)
        press+=np.einsum('it,it->t',yt,yt)[:,None]-2*np.einsum('tk,tki->ti',cross,beta)+np.einsum('tik,tki->ti',q,beta)
    assert np.isfinite(press).all() and (press>0).all()
    return press

def run(src,j,idx,check_only=False):
    tic=time.perf_counter()
    tr,te=split_indices(idx,j)
    x=np.load(CACHE/f'X_{src}.npy',mmap_mode='r')
    y=targets(idx,src=='EMIT')
    k=min(x.shape[1],30)
    folds=[(tr[a],tr[b]) for a,b in KFold(5,shuffle=True,random_state=j).split(tr)]
    cv=press_evaluate(x,y,folds,k)
    selected=cv.argmin(1)+1
    coefs=np.zeros((y.shape[1],x.shape[1]))
    intercept=np.zeros(y.shape[1])
    for it in range(20):
        take=train_test_split(tr,test_size=.30,random_state=it)[0]
        assert len(take)==10724 and not np.intersect1d(take,te).size
        b,xm,ym=paths(x[take],y[take],int(selected.max()),selected)
        coefs+=b;intercept+=ym-b@xm
    coefs/=20; intercept/=20
    pred=x[te]@coefs.T+intercept
    assert np.isfinite(pred).all()
    audit=[]
    for h,t in enumerate(T):
        tag=CLEAN/src/f'{t}_split{j}'
        archived=pd.read_csv(str(tag)+'_df.csv',usecols=['point_id',t,'mean'])
        np.testing.assert_array_equal(archived.point_id.to_numpy(),idx[te])
        np.testing.assert_allclose(trait_value(archived[t].values,t),y[te,h],atol=1e-9,rtol=1e-12)
        original=trait_value(archived['mean'].to_numpy(),t)
        prev=pd.read_csv(str(tag)+'_cvpress.csv').cv_press.values
        maximum=float(np.max(np.abs(pred[:,h]-original)))
        err=float(np.max(np.abs(cv[h]/prev-1)))
        audit.append(dict(source=src,split=j,trait=NAMES[h],n_validation=len(te),k_old=prev.argmin()+1,
            k_new=selected[h],max_abs_difference=maximum,max_relative_PRESS_error=err))
    checks=pd.DataFrame(audit)
    print(src,j,'elapsed %.2f'%(time.perf_counter()-tic),'K mismatches',int((checks.k_new!=checks.k_old).sum()),
          'max|pred| %.3g'%checks.max_abs_difference.max(),'max|rel PRESS| %.3g'%checks.max_relative_PRESS_error.max(),flush=True)
    checks.to_csv(CACHE/f'check_{src}_{j}.csv',index=False)
    assert (checks.k_new==checks.k_old).all() and checks.max_abs_difference.max()<1e-4 and checks.max_relative_PRESS_error.max()<1e-5
    f=CACHE/f'pilot_{src}_{j}.npz'
    np.savez(f,train=idx[tr].to_numpy(),test=idx[te].to_numpy(),
             coefs=coefs,intercept=intercept,selected=selected,cv=cv,
             pred=pred.reshape(len(te),-1,len(T)),ref=y[te].reshape(len(te),-1,len(T)))
    return time.perf_counter()-tic
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--jobs',type=int,default=6)
    ap.add_argument('--test',action='store_true')
    args=ap.parse_args()
    idx=pd.Index(pd.read_csv(A/'reference_sites.csv.gz',usecols=['point_id']).point_id)
    jobs=[(src,j) for src in S for j in range(5)]
    if args.test:jobs=[('Planet',0),('EMIT',0),('CONSSFCNN',0)]
    tic=time.perf_counter()
    times=Parallel(n_jobs=args.jobs,backend='loky',batch_size=1)(delayed(run)(src,j,idx) for src,j in jobs)
    print('Elapsed %.1f s. Sum of worker times %.1f s.'%(time.perf_counter()-tic,sum(times)))
    if not args.test:
        checks=pd.concat([pd.read_csv(CACHE/f'check_{s}_{j}.csv') for s,j in jobs])
        assert len(checks)==715
        checks.to_csv(QA/'baseline_check.csv',index=False)
