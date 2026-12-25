"""New paired calibration control for the existing low-change refits.
Run with the PLSR environment. Writes the matched control under SMALLSAT_ROOT.
"""
import study_paths as study
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
import sys, time, importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import train_test_split
from joblib import Parallel, delayed
sys.dont_write_bytecode=True
here=study.output_dir('7_temporal_revision')
root=here.parent
out=here/'matched_control'
out.mkdir(exist_ok=True)
stable=root/'5_random_modeling_clean_stable'
spec=importlib.util.spec_from_file_location('rerun',study.PLSR)
orig=importlib.util.module_from_spec(spec)
spec.loader.exec_module(orig)
def fit(X,y,s,src,trait,cal,val):
    p=out/f'{src}_{trait}_split{s}.npz'
    if p.exists():
        z=np.load(p)
        assert np.array_equal(z['cal'],cal) and np.array_equal(z['val'],val)
        return (src,trait,s,int(z['k']))
    Xc,yc=X[cal],y[cal]
    k,_=orig.select_components(Xc,yc,seed=s)
    Xv=X[val]
    preds=[]
    for it in range(orig.N_ITER):
        XX,_,yy,_=train_test_split(Xc,yc,test_size=0.3,random_state=it)
        model=PLSRegression(n_components=k,scale=True).fit(XX,yy)
        preds.append(model.predict(Xv).ravel())
    pred=np.mean(preds,axis=0)
    assert np.isfinite(pred).all()
    np.savez_compressed(p,cal=cal,val=val,k=k,pred=pred,truth=y[val])
    return (src,trait,s,k)
if __name__=='__main__':
    print('Loading sample table',flush=True)
    tab=pd.read_csv(root/'4_sample_table_clean/sample_table.csv').set_index('point_id').sort_index()
    assert np.array_equal(tab.index,np.arange(len(tab)))
    ids=tab.index[(tab.keep_main==1)&(tab.veg60_ok==1)&tab.hls_mean_abs_z.notna()].to_numpy()
    print('Scored proxy sample',len(ids), 'low', (tab.loc[ids].hls_mean_abs_z<0.5).sum(),flush=True)
    splits=[]
    for s in range(5):
        d=pd.read_csv(stable/f'splits/split{s}_ids.csv')
        val=np.sort(d.loc[d.set=='val','point_id'].to_numpy())
        old=np.sort(d.loc[d.set=='cal','point_id'].to_numpy())
        assert (tab.loc[d.point_id].hls_mean_abs_z<0.5).all()
        assert len(val)==1369 and len(old)==5475
        pool=np.setdiff1d(ids,val)
        cal=np.sort(np.random.default_rng(65400+s).choice(pool,len(old),replace=False))
        assert not np.intersect1d(cal,val).size
        splits.append((s,cal,val))
        print('Split, total calibration, low-change in calibration, test',s,len(cal),int((tab.loc[cal].hls_mean_abs_z<.5).sum()),len(val),flush=True)
        pd.DataFrame(dict(point_id=np.r_[cal,val],role=['cal']*len(cal)+['val']*len(val))).to_csv(out/f'split{s}_ids.csv',index=False)
    jobs=[]
    for src in ['Planet','EMIT_5m']+orig.FUSED:
        X=np.ascontiguousarray(tab[orig.refl_columns(src)].values,dtype=np.float64)
        assert np.isfinite(X[ids]).all()
        for trait in orig.TRAITS:
            y=tab[orig.ref_column(src,trait)].values
            assert np.isfinite(y[ids]).all()
            for s,cal,val in splits:
                jobs.append(delayed(fit)(X,y,s,src,trait,cal,val))
    print('Starting',len(jobs),'fits',flush=True)
    r=Parallel(n_jobs=int(os.getenv('REVISION_JOBS','12')),verbose=5)(jobs)
    pd.DataFrame(r,columns=['source','trait','split','components']).to_csv(out/'components.csv',index=False)
    print('Complete',flush=True)
