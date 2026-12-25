"""Sensitivity checks on paired 5 m results. Use pre-existing partitions and identical simulated labels."""
from fit_formal import *
import math
G=R/'9_spatial_independence'
J=R/'7_temporal_revision'
CONTROL='bound_S3'
MORE=('spatial_main','matched_random','low_change','mixed')
def new_targets():
    tab=ftab()
    observed=tab[[t+'_mean' for t in T]].to_numpy()
    z=np.empty((N,D+1,len(T)))
    z[:,0]=observed
    checks=[]
    for h,t in enumerate(T):
        path=next(p for p in (ROOT/'0_shift_hr_traits_paras/SHIFT_PLSR_raw_coef').glob('*.json') if p.name.startswith('PLSR_raw_coef_'+t+'_['))
        d=json.load(open(path))['model_diagnostics']
        mn=max(0.,d['min']);mx=min(cap(t),d['max'])
        if t=='LWC':mn,mx=100-mx,100-mn
        y=np.load(DATA/f'five_S3_{h}.npy',mmap_mode='r')
        assert (observed[:,h]>=mn).all() and (observed[:,h]<=mx).all()
        z[:,1:,h]=np.clip(y,mn,mx)
        checks.append(dict(trait=NAMES[h],minimum=mn,maximum=mx,
            changed_pct=np.mean((y<mn)|(y>mx))*100,
            original_rms=rms(y-observed[:,h,None]),restricted_rms=rms(z[:,1:,h]-observed[:,h,None])))
    pd.DataFrame(checks).to_csv(QC/'range_control.csv',index=False)
    return gpu(z.reshape(N,-1))
def parts(tag,idx,j):
    if tag==CONTROL:return plans(idx,j)
    if tag in ('spatial_main','matched_random'):
        with np.load(G/f'fits/{tag}_Planet_{j}.npz') as ref:
            a,b=ref['train'],ref['test']
    elif tag=='low_change':
        f=pd.read_csv(R/f'5_random_modeling_clean_stable/splits/split{j}_ids.csv')
        a,b=[np.sort(f.loc[f.set==k,'point_id'].values) for k in ('cal','val')]
    elif tag=='mixed':
        with np.load(J/f'matched_control/Planet_LMA_split{j}.npz') as ref:a,b=ref['cal'],ref['val']
    tr,te=idx.get_indexer(a),idx.get_indexer(b)
    assert min(tr)>=0 and min(te)>=0 and np.intersect1d(tr,te).size==0
    inner=[(gpu(tr[a]),gpu(tr[b])) for a,b in KFold(5,shuffle=True,random_state=j).split(tr)]
    draws=[gpu(train_test_split(tr,test_size=.30,random_state=i)[0]) for i in range(20)]
    return tr,te,inner,draws
def one_extra(tag,src,j,X,Y,plan):
    dest=FIT/f'{tag}_{src}_{j}.npz'
    if dest.exists():return
    tic=time.time()
    tr,te,inn,draws=plan
    cv=cv_press(X,Y,inn)
    kk=cv.argmin(dim=1)+1
    total=tt.zeros((Y.shape[1],X.shape[1]),device='cuda')
    const=tt.zeros(Y.shape[1],device='cuda')
    for take in draws:
        B,xm,ym=solve(X,Y,take,kk)
        total+=B;const+=ym-B@xm
    total/=20; const/=20
    ref=gather(Y,gpu(te))
    pred=gather(X,gpu(te))@total.T+const
    outputs=[]
    for yhat in (pred[:,:13].repeat(1,Y.shape[1]//13),pred):
        mse=tt.mean((yhat-ref).square(),0)
        outputs.append(mse.reshape(-1,13).cpu().numpy())
    out=np.stack(outputs)
    assert np.all(np.isfinite(out)) and np.min(out)>0
    if tag in MORE[:2]:
        with np.load(G/f'fits/{tag}_{src}_{j}.npz') as prior:
            b=prior['pred'][0].copy()
            b[:,2]=100-b[:,2]
            np.testing.assert_array_equal(prior['selected'][0],kk[:13].cpu().numpy())
            np.testing.assert_allclose(pred[:,:13].cpu().numpy(),b,rtol=1e-6,atol=1e-5)
    f=dest.with_suffix('.tmp.npz')
    np.savez(f,mse=out,k=kk.cpu().numpy().reshape(-1,13),train=tr,test=te)
    f.replace(dest)
    print(tag,src,j,'%.2f'%(time.time()-tic),flush=True)
if __name__=='__main__':
    idx=ftab().index
    tasks=sys.argv[1:] or [CONTROL,*MORE]
    target=None
    last=None
    for tag in tasks:
        assert tag in [CONTROL,*MORE]
        sub=tag==CONTROL
        if sub!=last:
            del target
            tt.cuda.empty_cache()
            target=new_targets() if sub else ty('five')
            last=sub
        design=[parts(tag,idx,j) for j in range(5)]
        for src in S[1:]:
            X=gpu(np.load(CACHE/f'X_{src}.npy'))
            for j in range(5):one_extra(tag,src,j,X,target,design[j])
        print('complete',tag,flush=True)
