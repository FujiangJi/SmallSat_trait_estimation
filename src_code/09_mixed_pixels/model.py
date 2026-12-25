"""Paired refits following the clean main PLSR protocol. No validation set enters tuning."""
from shared import *
from sklearn.cross_decomposition import PLSRegression
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
import warnings

def one_source(src):
    data=read_data()
    y=data[response(src)]
    x=data[src]
    ids=data['ids']
    assert x.shape==(367,8 if src=='Planet' else 160)
    assert y.shape==(367,13)
    rows=[]
    with threadpool_limits(limits=1):
        for s in SEEDS:
            train,val=make_split(len(ids),s)
            xcal=x[train]
            n=len(val)
            preds=np.empty((n,13,N_REP))
            # Last element in each vector is the fitted intercept in original units.
            beta=np.empty((13,N_REP,x.shape[1]+1))
            components=np.empty(13,int)
            curve=np.empty((13,min(x.shape[1],CLEAN['MAX_COMP'])))
            samples=[train_test_split(train,test_size=.3,random_state=j)[0] for j in range(N_REP)]
            with np.load(DATA/'resampled_calibration_ids.npz') as group:
                np.testing.assert_array_equal(ids[np.array(samples)],group['ids'][s])
            for t,tr in enumerate(TRAITS):
                k,press=CLEAN['select_components'](xcal,y[train,t],seed=s)
                components[t]=k
                curve[t]=press.cv_press.to_numpy()
                for it,ind in enumerate(samples):
                    f=PLSRegression(n_components=k,scale=True).fit(x[ind],y[ind,t])
                    preds[:,t,it]=f.predict(x[val]).ravel()
                    coef=f.coef_.ravel()
                    beta[t,it,:-1]=coef
                    beta[t,it,-1]=float(f.intercept_[0]-f._x_mean@coef)
                nref=y[val,t]
                estimate=preds[:,t].mean(1)
                m=CLEAN['metrics'](nref,estimate,np.std(nref),np.ptp(nref))
                rows.append(dict(source=src,trait=tr,split=s,resolution_m=60 if src=='EMIT' else 5,
                    cal_n=len(train),val_n=n,components=k,r=np.corrcoef(estimate,nref)[0,1],
                    R2=m['R2'],RMSE=m['RMSE'],NRMSE_pct=100*m['NRMSE_range'],
                    bias=m['bias'],slope=m['slope'],ref_range=np.ptp(nref),n_nonpositive=int((estimate<=0).sum())))
            assert np.isfinite(preds).all() and np.isfinite(curve).all()
            np.testing.assert_allclose(x[val]@beta[:,:,:-1].reshape(-1,x.shape[1]).T+beta[:,:,-1].ravel(),
                                      preds.reshape(n,-1),rtol=1e-8,atol=1e-7)
            np.savez_compressed(FIT/f'{src}_split{s}.npz',train=ids[train],val=ids[val],ref=y[val],pred=preds,
                                components=components,press=curve,beta=beta,traits=TRAITS,bands=CLEAN['refl_columns'](src))
    print('Completed',src,'65 component selections, 1300 final fits',flush=True)
    return rows

def main():
    with ProcessPoolExecutor(max_workers=6) as p:
        allrows=list(p.map(one_source,SOURCE))
    d=pd.DataFrame([r for group in allrows for r in group])
    assert len(d)==715 and d[['r','R2','RMSE','NRMSE_pct']].notna().all().all()
    d.to_csv(OUT/'metrics_per_split.csv',index=False)
    print('715 source-trait-split evaluations completed.',flush=True)
if __name__=='__main__':
    main()
