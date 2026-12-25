"""Refit PLSR on the EMIT grid. No fusion weights are changed."""
import study_paths as study
from prepare import *
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold, train_test_split
from sklearn import __version__ as sklver

qa=runpy.run_path(str(study.MODELING/'audit_pls.py'))
assert qa['T']==traits
u=dict(np.load(CACHE/'support.npz'))
ids=u['ids']
y=u['y60']
assert np.isfinite(y).all()
def subsets(j):
    train=np.flatnonzero(~u['val'][j])
    test=np.flatnonzero(u['val'][j])
    folds=qa['folds'](train,j)
    draws=qa['draws'](train)
    assert len(train)==15321 and len(test)==3831
    assert all(np.array_equal(np.sort(np.r_[t,v]),train) for t,v in folds)
    assert all(np.isin(s,train).all() and len(s)==int(.70*len(train)) for s in draws)
    return train,test,folds,draws
parts=[subsets(j) for j in range(5)]
def refit(job):
    src,j,arm=job
    target=FITS/f'{arm}_{src}_{j}.npz'
    if target.exists():return None
    train,test,folds,draws=parts[j]
    with np.load(CACHE/f'{src}.npz') as w:
        assert np.array_equal(w['ids'],ids)
        x=w['x60' if src=='EMIT' or arm=='valid' else 'xfull']
    p=x.shape[1]
    z=np.ascontiguousarray(np.c_[x,y])
    cap=min(b['MAX_COMP'],p)
    press=np.zeros((13,cap))
    for ft,fv in folds:
        r,mu=qa['compressed'](z,ft)
        xx=x[fv]-mu[:p]
        yy=y[fv]-mu[p:]
        for k in range(13):
            beta=qa['coeff_path'](r,p,k,cap)
            press[k]+=np.sum((xx@beta-yy[:,k,None])**2,axis=0)
    best=press.argmin(axis=1)+1
    coeff=np.zeros((13,p+1))
    for subset in draws:
        r,mu=qa['compressed'](z,subset)
        for k,ncomp in enumerate(best):
            beta=qa['coeff_path'](r,p,k,ncomp)[:,-1]
            coeff[k,:p]+=beta
            coeff[k,p]+=mu[p+k]-mu[:p]@beta
    coeff/=len(draws)
    pred=x[test]@coeff[:,:p].T+coeff[:,p]
    assert np.isfinite(pred).all()
    # Check selected predictions against the original uncompressed PLSR workflow.
    checks=[]
    if arm=='full' and j==0 and src in ['EMIT','Planet','CONSSFCNN']:
        for k in ([3] if src!='Planet' else [3,8]):
            selected,raw=b['select_components'](x[train],y[train,k],j)
            assert selected==best[k],(src,traits[k],selected,best[k])
            press_error=np.max(abs(raw.cv_press.to_numpy()/press[k]-1))
            direct=np.mean([PLSRegression(n_components=selected,scale=True).fit(x[dr],y[dr,k]).predict(x[test]).ravel() for dr in draws],axis=0)
            pred_error=np.max(abs(direct-pred[:,k]))
            checks.append([k,selected,press_error,pred_error])
            assert press_error<2e-5 and pred_error<5e-5,(src,k,checks)
    save(target,train=ids[train],test=ids[test],beta=coeff,pred=pred,truth=y[test],
         selected=best,press=press,direct=np.asarray(checks),sklearn=sklver)
    return f'{src} {arm} {j} done'
if __name__=='__main__':
    # Files are saved atomically. It is safe to start during feature extraction.
    start=time.monotonic()
    waiting=set(sources)
    jobs=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        while waiting:
            for src in sources:
                if src in waiting and (CACHE/f'{src}.npz').exists():
                    waiting.remove(src)
                    jobs += [pool.submit(refit,(src,j,arm)) for arm in (['full'] if src=='EMIT' else ['full','valid']) for j in range(5)]
            for q in jobs:
                if q.done():q.result()
            if waiting and ('--ready' in sys.argv or time.monotonic()-start>1500):
                print('No spectra yet',waiting,flush=True)
                break
            if waiting:time.sleep(6)
        for q in jobs:q.result()
    print('Checked',len(jobs),'jobs in',round(time.monotonic()-start,2),'s',flush=True)
