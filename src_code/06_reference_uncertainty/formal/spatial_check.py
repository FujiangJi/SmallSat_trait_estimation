"""Check the spatial reversal using clipped S3 and calibration-only perturbations.
Evaluate exactly the same refitted predictors with perturbed and original held-out targets.
"""
from extension import *
def run():
    idx=ftab().index
    design=[parts('spatial_main',idx,j) for j in range(5)]
    z=new_targets()
    # Reuse this allocation for Original, S2, S3, and range-restricted S3.
    v=tt.empty((N,1+D*3,13),device='cuda')
    v[:,0]=z[:,:13]
    v[:,1+D*2:]=z[:,13:].reshape(N,D,13)
    del z
    for h in range(13):
        for i,sc in enumerate(['S2','S3']):
            v[:,1+i*D:1+(i+1)*D,h]=gpu(np.load(DATA/f'five_{sc}_{h}.npy'))
    y=v.view(N,-1)
    for src in S[1:]:
        x=gpu(np.load(CACHE/f'X_{src}.npy'))
        for j,(tr,te,folds,draws) in enumerate(design):
            fname=FIT/f'check_spatial_{src}_{j}.npz'
            if fname.exists():continue
            tic=time.time()
            k=cv_press(x,y,folds).argmin(1)+1
            pred=tt.zeros((len(te),y.shape[1]),device='cuda')
            xt=gather(x,gpu(te))
            for train in draws:
                b,xm,ym=solve(x,y,train,k)
                pred.add_((xt-xm)@b.T+ym)
            pred=pred.view(len(te),-1,13)/len(draws)
            true=gather(y,gpu(te)).view(len(te),-1,13)
            # Fixed models, refits evaluated against original values, refits evaluated against simulated targets.
            mse=tt.stack([((pred[:,:1]-true)**2).mean(0),((pred-true[:,:1])**2).mean(0),
                          ((pred-true)**2).mean(0)]).cpu().numpy()
            with np.load(FIT/f'spatial_main_{src}_{j}.npz') as orig:
                np.testing.assert_array_equal(te,orig['test'])
                np.testing.assert_array_equal(tr,orig['train'])
                np.testing.assert_array_equal(k.reshape(-1,13)[1:1+2*D].cpu().numpy(),orig['k'][D+2:])
                np.testing.assert_allclose(mse[[0,2],1:1+2*D],orig['mse'][:,D+2:],rtol=1.e-8,atol=1.e-9)
            tmp=fname.with_suffix('.tmp.npz')
            np.savez(tmp,n=len(te),mse=mse)
            tmp.replace(fname)
            print(src,j,'%.2f'%(time.time()-tic),flush=True)
def collect():
    arr=[];w=[]
    for src in S[1:]:
        rows=[]
        for j in range(5):
            with np.load(FIT/f'check_spatial_{src}_{j}.npz') as z:
                rows.append(z['mse'])
                if src=='Planet':w.append(int(z['n']))
        arr.append(np.sqrt(np.average(np.stack(rows),axis=0,weights=w)))
    assert sum(w)==3478
    rm=np.stack(arr)
    red=100*(1-rm[1:]/rm[0])
    out=[]
    for j,sc in enumerate(['S2','S3','Restricted S3']):
        for m,where in enumerate(['Validation only','Calibration only','Calibration and validation']):
            v=red[:,m,1+j*D:1+(j+1)*D]
            med=np.median(v,axis=(0,2))
            a,b,c=np.quantile(med,[.025,.5,.975])
            out.append(dict(scenario=sc,perturbed=where,n=500,reduction_pct=b,lo=a,hi=c,positive_draws=(med>0).sum(),
                     median_wins=np.median((v>0).sum((0,2)))))
    df=pd.DataFrame(out)
    df.to_csv(OUT/'spatial_diagnostic.csv',index=False)
    print(df.round(4).to_string(index=False))
if __name__=='__main__':
    run()
    collect()
