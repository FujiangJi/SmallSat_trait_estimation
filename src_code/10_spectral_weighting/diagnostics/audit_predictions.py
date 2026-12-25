"""Recalculate split-level results. Reads existing files only, except for this audit folder."""
import study_paths as study
from pathlib import Path
import json, hashlib
from itertools import product
from collections import Counter
import numpy as np
import pandas as pd
here=study.output_dir('14_spectral_weighting/part1')
rd=here.parents[1]
project=rd.parent
fusion=rd/'6_retrain_fusion_model'
base=rd/'5_random_modeling_clean_fusion_baseline'
guid=rd/'5_random_modeling_clean_fusion_pertrait'
old=rd/'5_random_modeling_clean'
out=here/'data'
out.mkdir(exist_ok=True)
grid=fusion/'5_pertrait_grid_comparison'
traits={'chl_area':'Chla+b','LWC_area':'LWC','LWC':'LDMC','LMA':'LMA','lignin':'Lignin','cellulose':'Cellulose','hemicellulose':'Hemicellulose','%C':'Carbon','nitrogen':'Nitrogen','phenolics_mg_g':'Phenolics','phosphorus':'Phosphorus','potassium':'Potassium','sulfur':'Sulfur'}
band=np.array([w for w in range(400,2401,10) if not(1320<=w<=1440 or 1790<=w<=2040)])
pls=band[~np.isin(band,[1770,1780])]
settings=[(n,w,r) for r,n,w in product((3,10),(10,5),(20,10))]
def safe(raw):return 'carbon' if raw=='%C' else raw
def tag(raw,n,w,r,i):return f'guided_n{n}_w{w}_r{r}_{safe(raw)}_s{i}'
def load(p):return json.loads(p.read_text())
def score(x,y):
    assert np.isfinite(x).all() and np.isfinite(y).all() and np.ptp(y)>0
    if not np.ptp(x):raise ValueError('constant predictions')
    rmse=np.sqrt(np.mean((x-y)**2))
    return dict(R2=np.corrcoef(x,y)[0,1]**2,RMSE=rmse,NRMSE_pct=100*rmse/np.ptp(y),ref_range=np.ptp(y),ref_min=y.min(),ref_max=y.max(),N=len(y))
def paired_check():
    valid={}; splits=[]; filecount=0; ref_all={}; maxdiff=0
    for k in range(5):
        p=base/'splits'/f'split{k}_ids.csv'
        data=p.read_bytes()
        for directory in [old]+[guid/safe(t) for t in traits]:
            assert data==(directory/'splits'/p.name).read_bytes()
        a=pd.read_csv(p)
        valid[k]=np.sort(a.loc[a.set=='val','point_id'].to_numpy())
        assert a.point_id.is_unique and (a.set=='cal').sum()==15321 and len(valid[k])==3831 and len(a)==19152
        if k==0:ids=set(a.point_id)
        assert ids==set(a.point_id)
        splits.append(dict(split=k,ncal=15321,nval=3831,sha256=hashlib.sha256(data).hexdigest()))
    pd.DataFrame(splits).to_csv(out/'splits.csv',index=False)
    print('Unique validation locations',len(np.unique(np.concatenate(list(valid.values())))),flush=True)
    it=[f'iteration_{i}' for i in range(1,21)]
    rows=[]
    for raw,t in traits.items():
        d=safe(raw)
        runs=[]
        runs+=[('retrained',f'baseline_s{i}',base/f'BASELINE_S{i}') for i in range(5)]
        for n,w,r in settings:
            for i in range(3):
                key=tag(raw,n,w,r,i)
                runs.append(('retrained',key,guid/d/key.upper()))
        for k in range(5):
            ref=None
            for origin,model,folder in runs:
                p=folder/f'{raw}_split{k}_df.csv'
                v=pd.read_csv(p).sort_values('point_id')
                filecount+=1
                assert np.array_equal(valid[k],v.point_id) and v.point_id.is_unique,p
                if ref is None:ref=v[['point_id','x','y',raw]].to_numpy()
                np.testing.assert_allclose(ref,v[['point_id','x','y',raw]].to_numpy(),rtol=0,atol=1.e-10,err_msg=str(p))
                x,y=v['mean'].to_numpy(),v[raw].to_numpy()
                xm=v[it].to_numpy().mean(axis=1)
                maxdiff=max(maxdiff,np.max(abs(x-xm)))
                np.testing.assert_allclose(x,xm,rtol=1.e-10,atol=1.e-10,err_msg=str(p))
                if raw=='LWC':x,y=100-x,100-y
                rows.append(dict(trait=t,source=origin,run=model,split=k,**score(x,y)))
        print(t,filecount,flush=True)
    scores=pd.DataFrame(rows)
    scores.to_csv(out/'by_split.csv',index=False)
    assert filecount==13*5*(5+8*3)
    check=dict(n_splits=5,n_unique_locations=len(ids),n_unique_held_out=len(np.unique(np.concatenate(list(valid.values())))),n_prediction_files=filecount,n_records=filecount*3831,max_abs_difference_in_mean=float(maxdiff))
    (out/'prediction_checks.json').write_text(json.dumps(check,indent=2))
    return scores
if __name__=='__main__':paired_check()
