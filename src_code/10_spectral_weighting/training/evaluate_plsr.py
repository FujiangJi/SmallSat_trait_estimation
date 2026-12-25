"""Evaluate a single new model and require exact agreement of holdout IDs and reference values."""
import study_paths as study
from design import *
import subprocess,time
import numpy as np, pandas as pd
def listed(j):return [j['trait']] if j['trait'] else TRAITS
def verify(j,path):
    folder=Path(path)
    cfg=jload(folder/'run_config.json')
    assert cfg['traits']==listed(j) and cfg['sources']==[j['source']],cfg['traits']
    assert [cfg[k] for k in ['n_points','n_splits','test_size','max_components','cv_folds','n_iter','bands_hyperspectral']]==[19152,5,.2,30,5,20,160]
    assert cfg['bad_windows_nm']==[[1320,1440],[1770,2040]] and not cfg['stable_only']
    comp=pd.read_csv(folder/'components.csv')
    assert len(comp)==len(listed(j))*5 and (comp.n_cal==15321).all() and (comp.n_val==3831).all() and comp.n_components.between(1,30).all()
    keys=set((t,k) for t in listed(j) for k in range(5))
    assert set(zip(comp.trait,comp.split))==keys
    metric=pd.read_csv(folder/'metrics_long.csv')
    metric=metric[metric.stratum=='full'].set_index(['trait','split'])
    assert set(metric.index)==keys and len(metric)==len(keys)
    report=[]
    for k in range(5):
        file=f'split{k}_ids.csv'
        p=folder/'splits'/file
        assert p.read_bytes()==(OLD_B/'splits'/file).read_bytes(),file
        for raw in listed(j):
            name=f'{raw}_split{k}_df.csv'
            df=pd.read_csv(folder/j['source']/name)
            cols=['point_id','x','y',raw]
            base=pd.read_csv(OLD_B/'BASELINE_S0'/name,usecols=cols)
            assert len(df)==3831 and df.point_id.is_unique
            np.testing.assert_allclose(df[cols].to_numpy(),base[cols].to_numpy(),rtol=0,atol=1e-10)
            x=df['mean'].to_numpy();y=df[raw].to_numpy()
            np.testing.assert_allclose(x,df[[f'iteration_{i}' for i in range(1,21)]].to_numpy().mean(axis=1),atol=1.e-9,rtol=1.e-10)
            rmse=np.mean((x-y)**2)**.5
            scores=[np.corrcoef(x,y)[0,1]**2,rmse,rmse/np.ptp(y)]
            assert np.isfinite(scores).all()
            np.testing.assert_allclose(scores,metric.loc[(raw,k),['R2','RMSE','NRMSE_range']].to_numpy(dtype=float),atol=1.e-9,rtol=1.e-8)
            report.append(dict(trait=LABEL[raw],split=k,R2=float(scores[0]),RMSE=float(rmse),NRMSE_pct=float(100*scores[2])))
    return report
def evaluate(j):
    assert train_ok(j) and not j['reuse']
    if pls_ok(j):return
    cmd=[sys.executable,'-B','-u',str(study.PLSR),'--n-splits','5','--workers',str(12 if not j['trait'] else 5),
        '--traits',','.join(listed(j)),'--out',j['pls'],'--sources',j['source'],'--companion',j['source']+'='+j['points']]
    start=time.time()
    subprocess.run(cmd,cwd=str(SRC),check=True)
    summary=verify(j,j['pls'])
    save(Path(j['pls'])/'validated.json',dict(tag=j['tag'],when=now(),seconds=time.time()-start,checked=len(summary),scores=summary))
    print('Verified all splits',j['tag'],flush=True)
if __name__=='__main__':
    if sys.argv[1]=='preflight':
        j=job('MSAHFNet',0,'chl_area')
        scores=verify(j,STATUS/'preflight')
        for k in range(5):
            name=Path(j['source'])/f'chl_area_split{k}_df.csv'
            old=pd.read_csv(Path(j['pls'])/name)
            new=pd.read_csv(STATUS/'preflight'/name)
            assert np.array_equal(old['mean'],new['mean'])
        save(STATUS/'preflight'/'agreement.json',dict(when=now(),exact_prediction_mean_match=True,n_splits=5,n_per_split=3831,results=scores))
        print('Repeated existing MSAHFNet Chla+b seed 0 and confirmed identical predictions')
    else:evaluate(RUNS[sys.argv[1]])
