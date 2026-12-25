"""Rebuild the portable CSV inputs from the spectral weighting experiment folders.
The rendering scripts need only the resulting source_data directory.
"""
import study_paths as study
from pathlib import Path
import json, sys, itertools
import pandas as pd
import numpy as np
from numpy.testing import assert_allclose as close

ROOT = study.output_dir('14_spectral_weighting/part5_figures_tables')
G = ROOT.parent
PRJ = G.parents[1]
IN3, IN5 = G/'part1/data', G/'part4_statistical_analysis'
OUT = ROOT/'source_data'
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(study.TRAINING))
from design import ALL, LABEL, job
ARCH = ['MSAHFNet','TFNet']
traits = list(LABEL.values())
grid = np.array([x for x in range(400,2401,10) if not (1320<=x<=1440 or 1790<=x<=2040)])
assert len(grid)==162 and len(ALL)==140

def get(parent,name):
    return pd.read_csv(parent/(name+'.csv'))
def write(name,x):
    x.to_csv(OUT/(name+'.csv'),index=False)
def gain(b,g):
    assert np.all(np.array(b)>0)
    return 100*(1-g/b)
def exact(x):
    x=np.asarray(x)
    assert x.shape==(5,)
    signs=np.array(list(itertools.product([-1,1],repeat=len(x))))
    return (np.abs(signs@x)>=abs(x.sum())-1.e-12).mean()
def holm(x):
    idx=np.argsort(x)
    return np.minimum(1.,np.maximum.accumulate(np.array(x)[idx]*np.arange(len(x),0,-1))[np.argsort(idx)])
def bands():
    profiles=[]; intervals=[]; weights=[]; checked=0
    old=get(IN3,'figure3_bands')
    old_intervals=get(IN3,'figure3_windows').set_index('trait')
    for raw,t in LABEL.items():
        files=list((PRJ/'0_shift_hr_traits_paras/SHIFT_PLSR_raw_coef').glob(f'PLSR_raw_coef_{raw}_[[]*.json'))
        assert len(files)==1
        m=json.loads(files[0].read_text())
        assert m['name']==raw
        x=np.array(m['wavelengths'])
        coef=np.array(m['model']['coefficients'])
        assert coef.shape==(200,len(x)) and np.isfinite(coef).all() and (np.diff(x)>0).all()
        # For a linear response LDMC=100-water (% fresh mass), only the sign of each slope changes.
        tr=m['model']['Y_transform'][0]
        direction=1
        if t=='LDMC':
            assert tr is None and m['units']=='%fw'
            direction=-1
        y=direction*coef.mean(axis=0)
        sd=coef.std(axis=0,ddof=1)
        profiles.append(pd.DataFrame(dict(trait=t,wavelength_nm=x,mean_coefficient=y,sd_coefficient=sd,
              n_models=200,response_transform=tr or 'identity',slope_multiplier=direction)))
        # Average magnitudes of wavelength-wise means within each 10 nm band.
        scores=np.array([abs(y[abs(x-k)<=5]).mean() if np.any(abs(x-k)<=5) else np.nan for k in grid])
        centers=np.sort(grid[np.argsort(-np.nan_to_num(scores,nan=-1))[:10]])
        used=(abs(grid[:,None]-centers).min(axis=1)<=20)
        b=grid[used]
        ratio=np.where(used,3,1)
        prev=old[old.trait==t]
        assert (prev.wavelength_nm.to_numpy()==grid).all() and (prev.is_weighted.to_numpy()==used).all()
        assert np.array_equal(centers,grid[prev.is_center.to_numpy()==1])
        for arch in ARCH:
            for s in range(5):
                j=job(arch,s,raw)
                z=json.loads((Path(j['folder'])/(j['tag']+'_band_weights.json')).read_text())
                assert z['traits']==[raw] and [z[k] for k in ['n_bands','window_nm','ratio','n_kept_bands']]==[10,20,3,162]
                assert sorted(z['per_trait'][raw]['top_bands_nm'])==list(centers)
                assert sorted(z['window_bands_nm'])==list(b)
                close(z['window_share_of_loss_weight'],ratio[used].sum()/ratio.sum())
                checked+=1
        weights.append(pd.DataFrame(dict(trait=t,wavelength_nm=grid,score=scores,is_center=np.isin(grid,centers).astype(int),
          is_weighted=used.astype(int),weight_ratio=ratio,normalized_weight=ratio/ratio.mean())))
        groups=np.split(b,np.flatnonzero(np.diff(b)>10)+1)
        ls=', '.join(f'{a[0]}–{a[-1]}' for a in groups)
        assert ls==old_intervals.loc[t,'as_trained_nm']
        intervals.append(dict(trait=t,centers_nm=', '.join(str(i) for i in centers),windows_nm=ls,
            n_weighted=len(b),weight_share_pct=100*ratio[used].sum()/ratio.sum()))
    assert checked==130
    write('Fig3_profiles',pd.concat(profiles))
    write('Fig3_weights',pd.concat(weights))
    write('Fig3_windows',pd.DataFrame(intervals))
    print('Fig. 3 verified against',checked,'training files and',13*200,'airborne coefficient vectors.')

def primary():
    splits=get(IN5,'split_scores'); pairs=get(IN5,'pairs'); ct=get(IN5,'trait_contrasts')
    intervals=get(IN5,'location_intervals')
    overview=get(IN5,'overview')
    seeds=get(IN5,'seeds')
    assert len(splits)==1300 and len(pairs)==130 and len(ct)==26 and len(intervals)==56
    assert not splits.duplicated(['architecture','trait','weighted','split','seed']).any()
    assert sorted(splits.split.unique())==list(range(5))
    stats=splits.groupby(['architecture','trait','seed','weighted'])[['R2','NRMSE_pct','RMSE']].mean()
    for q in pairs.itertuples():
        b,g=[stats.loc[(q.architecture,q.trait,q.seed,h)].to_numpy() for h in [0,1]]
        close(b,[q.base_R2,q.base_NRMSE_pct,q.base_RMSE])
        close(g,[q.weighted_R2,q.weighted_NRMSE_pct,q.weighted_RMSE])
        close([g[0]-b[0],g[1]-b[1],gain(b[2],g[2])],[q.delta_R2,q.delta_NRMSE_pp,q.RMSE_reduction_pct],atol=1e-11)
        assert q.both==int(g[0]>b[0] and g[1]<b[1])
    for a in ARCH:
        v=ct[ct.architecture==a]
        assert list(v.trait)==traits
        for t in v.itertuples():
            f=pairs[(pairs.architecture==a)&(pairs.trait==t.trait)]
            assert sorted(f.seed)==list(range(5)) and f.both.sum()==t.n_seeds_both
            close([f.delta_R2.mean(),f.delta_NRMSE_pp.mean(),gain(f.base_RMSE.mean(),f.weighted_RMSE.mean())],
              [t.delta_R2,t.delta_NRMSE_pp,t.RMSE_reduction_pct],atol=1e-11)
            close([exact(f.delta_R2),exact(f.delta_NRMSE_pp),exact(f.RMSE_reduction_pct)],[t.p_R2,t.p_NRMSE,t.p_RMSE])
        for m in ['R2','NRMSE','RMSE']:
            close(holm(v['p_'+m].to_numpy()),v['p_'+m+'_Holm13'])
        seedmed=pairs[pairs.architecture==a].groupby('seed').RMSE_reduction_pct.median()
        close(seedmed,seeds[seeds.architecture==a].sort_values('seed').median_RMSE_reduction_pct)
        o=overview[overview.architecture==a].iloc[0]
        close([v.delta_R2.median(),v.delta_NRMSE_pp.median(),v.RMSE_reduction_pct.median(),exact(seedmed)],
          [o.median_delta_R2,o.median_delta_NRMSE_pp,o.median_RMSE_reduction_pct,o.p_seed_medians],atol=1e-10)
        assert v.both.sum()==o.n_traits_both and (v.n_seeds_both==5).sum()==o.n_both_every_seed
    close(holm(overview.p_seed_medians.to_numpy()),overview.p_Holm_architectures)
    iv=intervals.set_index(['architecture','trait','block_km'])
    assert iv.index.is_unique and (iv.n_boot==1000).all()
    def add_iv(row):
        for km in (1,2):
            x=iv.loc[(row['architecture'],row['trait'],km)]
            close(x.RMSE_reduction_pct,row['RMSE_reduction_pct'],atol=1.e-10)
            assert x.lo_pct<x.hi_pct and x.n_blocks=={1:351,2:97}[km]
            for side in ['lo','hi']:row[f'{side}_{km}km_pct']=x[side+'_pct']
        return row
    tab=pd.DataFrame([add_iv(r) for r in ct.to_dict('records')])
    med=[]
    for a in overview.to_dict('records'):
        rec=dict(architecture=a['architecture'],trait='Median',delta_R2=a['median_delta_R2'],delta_NRMSE_pp=a['median_delta_NRMSE_pp'],
                 RMSE_reduction_pct=a['median_RMSE_reduction_pct'],p_seed_medians=a['p_seed_medians'],p_Holm_architectures=a['p_Holm_architectures'])
        med.append(add_iv(rec))
    for name,table in [('Fig10_pairs',pairs),('TableS10_traits',tab),('TableS10_medians',pd.DataFrame(med)),
            ('TableS10_seeds',seeds),('validation_splits',splits),('primary_reconstruction',get(IN5,'spectral_windows'))]:
        write(name,table)
    print('Fig. 10 and S10 checked against all 1,300 split scores, 78 trait tests, two overall tests and 56 bootstrap point estimates.')
    return pairs

def sensitivity(primary_pairs):
    p=get(IN3,'paired_seeds')
    keys=['N','W','R']; unit=keys+['trait','seed']
    assert len(p)==312 and not p.duplicated(unit).any() and sorted(p.seed.unique())==[0,1,2]
    v=get(IN3,'windows')
    v=v[v.seed<3].copy()
    v['mode']=np.where(v.run.str.startswith('baseline_'),'base_spectral_RMSE','weight_spectral_RMSE')
    z=v.pivot(index=unit,columns='mode',values='window_mean_band_RMSE')
    p=p.merge(z.reset_index(),on=unit,validate='one_to_one')
    assert len(p)==312 and p.notna().all().all()
    close(p.window_reduction_pct,gain(p.base_spectral_RMSE,p.weight_spectral_RMSE),atol=1.e-10)
    close(p.RMSE_reduction_pct,gain(p.base_RMSE,p.weight_RMSE),atol=1.e-10)
    for m in ['base_RMSE','weight_RMSE','delta_R2','delta_NRMSE_pp','RMSE_reduction_pct','window_reduction_pct']:
        if m=='window_reduction_pct':
            main=get(IN5,'spectral_windows')
        else: main=primary_pairs
        match=main.query("architecture=='MSAHFNet' and seed<3").sort_values(['seed','trait'])
        sub=p.query('N==10 and W==20 and R==3').sort_values(['seed','trait'])
        assert np.array_equal(sub[['seed','trait']].values,match[['seed','trait']].values)
        close(match[m.replace('weight_','weighted_')],sub[m],atol=1.e-10)
    sc=p.groupby(keys+['seed'])[['window_reduction_pct','RMSE_reduction_pct']].median().reset_index()
    m=p.groupby(keys+['trait'])[['base_RMSE','weight_RMSE','base_spectral_RMSE','weight_spectral_RMSE']].mean()
    m['window_reduction_pct']=gain(m.base_spectral_RMSE,m.weight_spectral_RMSE)
    m['RMSE_reduction_pct']=gain(m.base_RMSE,m.weight_RMSE)
    comb=m.groupby(level=keys)[['window_reduction_pct','RMSE_reduction_pct']].median().reset_index()
    original=get(IN3,'settings').sort_values(keys)
    assert len(comb)==8 and len(m)==104 and len(sc)==24
    for k in ['window_reduction_pct','RMSE_reduction_pct']:
        close(comb[k],original['median_'+k],atol=1.e-10)
    for name,df in [('FigS19_pairs',p.drop(columns='outside_reduction_pct')),('FigS19_trait_means',m.reset_index()),
                  ('FigS19_seed_medians',sc),('FigS19_overall',comb)]:
        write(name,df)
    print('Fig. S19 checked against 312 pairs and 8 setting summaries. The shared 39 pairs match the five-seed analysis.')
if __name__=='__main__':
    bands()
    sensitivity(primary())
