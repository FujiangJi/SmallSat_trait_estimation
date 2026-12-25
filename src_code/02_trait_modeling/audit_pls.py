"""Verify paired PLSR fits and prepare calibration files for scale and spatial comparisons."""
import study_paths as study
from pathlib import Path
import os, sys, json, time, importlib.util
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split,KFold
from sklearn.cross_decomposition import PLSRegression
from joblib import Parallel, delayed
from scipy import linalg
HERE=study.output_dir('8_protocol_check')
ROOT=HERE.parent
CLEAN=ROOT/'5_random_modeling_clean'
D=HERE/'fits'
D.mkdir(exist_ok=True)
spec=importlib.util.spec_from_file_location('model',study.PLSR)
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
T=m.TRAITS
S=['EMIT','Planet']+m.FUSED
def folds(ids,j):
    return [(ids[i],ids[k]) for i,k in KFold(5,shuffle=True,random_state=j).split(ids)]
def draws(ids):
    return [train_test_split(ids,test_size=.30,random_state=it)[0] for it in range(20)]
def load_table():
    tab=pd.read_csv(ROOT/'4_sample_table_clean/sample_table.csv').set_index('point_id').sort_index()
    assert (tab.index==np.arange(len(tab))).all() and not tab[['x','y']].duplicated().any()
    ok=tab.veg5_ok.eq(1)&tab.trait_ok.eq(1)&tab.refl_ok.eq(1)
    veg=tab.veg60_ok.eq(1)
    trim=tab.outlier_ok.eq(1)
    bounds=tab[['HR_LWC','upscaled_LWC','HR_%C','upscaled_%C']].le(100).all(axis=1)
    assert not (ok & trim & ~bounds).any()
    eligible={'clean':ok&veg&trim,'coverage_extra':ok&~veg&trim,
              'tails_extra':ok&veg&~trim&bounds,'invalid_pct':ok&veg&~trim&~bounds}
    pop={k:np.flatnonzero(v.to_numpy()) for k,v in eligible.items()}
    assert len(pop['clean'])==19152 and len(pop['coverage_extra'])==23
    assert not set(pop['tails_extra']) & set(pop['coverage_extra'])
    print('site counts',[(k,len(v)) for k,v in pop.items()],flush=True)
    rows=[]
    for key,sub in pop.items():
        w=tab.loc[sub]
        rows.append(dict(group=key,n=len(w),scored=w.hls_mean_abs_z.notna().sum(),
                         low=(w.hls_mean_abs_z<.5).sum(),veg_median=w.vege_frac.median(),
                         LWC_area_max=w.HR_LWC_area.max(),area_sd_median=w.HR_LWC_area_sd.median(),
                         LMA_max=w.HR_LMA.max()))
    pd.DataFrame(rows).to_csv(HERE/'accounting.csv',index=False)
    return tab,pop
def split(pop,j,arm):
    ss=pd.read_csv(CLEAN/f'splits/split{j}_ids.csv')
    train=np.sort(ss.loc[ss.set=='cal','point_id'].values)
    test=np.sort(ss.loc[ss.set=='val','point_id'].values)
    assert np.array_equal(np.sort(np.r_[train,test]),pop['clean'])
    tr_folds=folds(train,j)
    resamples=draws(train)
    if arm!='clean':
        extras=pop[arm+'_extra']
        et,ev=train_test_split(extras,test_size=.2,random_state=5200+j)
        test=np.r_[test,np.sort(ev)]
        train=np.r_[train,np.sort(et)]
        # Assign only the added samples to new folds and draws. Existing sites keep all assignments.
        tf=folds(np.sort(et),j)
        tr_folds=[(np.r_[a,c],np.r_[b,d]) for (a,b),(c,d) in zip(tr_folds,tf)]
        # Maintain exactly floor(0.70 * total calibration) in every subsample.
        resamples=[np.r_[u,np.random.default_rng(14000+it).choice(et,int(np.floor(.7*len(train)))-len(u),replace=False)] for it,u in enumerate(resamples)]
    assert len(np.unique(np.r_[train,test]))==len(train)+len(test)
    assert all(not np.intersect1d(test,i).size for i in resamples)
    assert all(np.array_equal(np.sort(np.r_[i,l]),np.sort(train)) for i,l in tr_folds)
    return train,test,tr_folds,resamples
def compressed(Z,idx):
    # Preserve the centered joint X and Y cross-product up to a uniform factor of two.
    # Stack signed rows to give sklearn zero means and identical standardized correlations.
    a=Z[idx]
    mu=a.mean(axis=0)
    a-=mu
    R=linalg.qr(a,mode='r',overwrite_a=True,check_finite=False)[0][:a.shape[1]]
    return np.vstack((R,-R)),mu
def coeff_path(z,p,t,k):
    reg=PLSRegression(n_components=int(k),scale=True).fit(z[:,:p],z[:,p+t])
    # Each column contains the regression coefficients for a prefix of the PLS fit.
    W,P,Q=reg.x_weights_,reg.x_loadings_,reg.y_loadings_.ravel()
    WP=P.T@W
    assert np.max(np.abs(np.tril(WP,-1)))<1e-6
    rot=linalg.solve_triangular(WP.T,W.T,lower=True,check_finite=False).T
    return np.cumsum(rot*Q,axis=1)*(reg._y_std/reg._x_std)[:,None]
def run(Z,source,arm,j,parts,direct_check=False):
    file=D/f'{arm}_{source}_{j}.npz'
    train,test,inners,drawlist=parts
    if file.is_file() and not direct_check:
        stored=np.load(file)
        assert np.array_equal(stored['test'],test) and np.array_equal(stored['train'],train)
        return source,arm,j
    p=Z.shape[1]-len(T)
    maxk=min(80,p) if arm=='clean' else min(30,p)
    caps=[min(30,p),maxk] if maxk>30 else [min(30,p)]
    press=np.zeros((len(T),maxk))
    for f,(itr,ite) in enumerate(inners):
        z,mu=compressed(Z,itr)
        x=Z[ite,:p]-mu[:p]
        y=Z[ite,p:]-mu[p:]
        for t,tr in enumerate(T):
            b=coeff_path(z,p,t,maxk)
            pred=x@b
            press[t]+=np.sum((pred-y[:,t,None])**2,axis=0)
            if direct_check and f==0 and t in [1,3]:
                direct=PLSRegression(n_components=maxk,scale=True).fit(Z[itr,:p],Z[itr,p+t])
                err=np.max(np.abs(pred[:250,-1]+mu[p+t]-direct.predict(Z[ite[:250],:p]).ravel()))
                print(source,'direct k',maxk,'err',err,flush=True)
                assert err<1e-5
    selected=np.array([np.argmin(press[:,:k],axis=1)+1 for k in caps])
    betas=np.zeros((len(caps),len(T),p+1))
    for idx in drawlist:
        z,mu=compressed(Z,idx)
        for t,tr in enumerate(T):
            b=coeff_path(z,p,t,selected[-1,t])[:,selected[:,t]-1].T
            betas[:,t,:p]+=b
            betas[:,t,p]+=mu[p+t]-b@mu[:p]
    betas/=len(drawlist)
    predictions=(Z[test,:p]@betas[:,:,:p].transpose(0,2,1))+betas[:,None,:,p]
    assert np.isfinite(predictions).all()
    if direct_check:
        for t,tr in enumerate(T):
            old=pd.read_csv(CLEAN/source/f'{tr}_split{j}_df.csv',usecols=['mean','point_id'])
            oldp=pd.read_csv(CLEAN/source/f'{tr}_split{j}_cvpress.csv')
            assert np.array_equal(test,old.point_id.values)
            pred_err=np.max(abs(old['mean'].values-predictions[0,:,t]))
            press_err=max(abs(oldp.cv_press.values/press[t,:caps[0]]-1))
            print(tr,selected[:,t],'max errors',pred_err,press_err,flush=True)
            assert pred_err<1e-4 and press_err<1e-5
    tmp=file.with_suffix('.pending.npz')
    np.savez_compressed(tmp,train=train,test=test,pred=predictions,truth=Z[test,p:],press=press,selected=selected,betas=betas,caps=caps)
    tmp.replace(file)
    return source,arm,j
def source_array(tab,source):
    return np.ascontiguousarray(tab[m.refl_columns(source)+[m.ref_column(source,t) for t in T]].values,dtype=float)
if __name__=='__main__':
    table,pop=load_table()
    arms=['clean','coverage','tails']
    if '--check' in sys.argv:
        for src in ['EMIT','Planet','CONSSFCNN']:
            run(source_array(table,src),src,'clean',0,split(pop,0,'clean'),True)
    else:
        jobs=[]
        parts={(arm,j):split(pop,j,arm) for arm in arms for j in range(5)}
        arrays={src:source_array(table,src) for src in S}
        for arm in arms:
            for j in range(5):
                for src in S:
                    jobs.append(delayed(run)(arrays[src],src,arm,j,parts[arm,j]))
        result=Parallel(n_jobs=int(os.getenv('CHECK_JOBS','10')),verbose=10,batch_size=1)(jobs)
        print('Completed',len(result),'fits of all 13 traits per split and source',flush=True)
