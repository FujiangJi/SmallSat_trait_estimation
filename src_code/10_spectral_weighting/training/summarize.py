"""Paired seed contrasts on five shared PLSR splits. Conditional spatial resampling and exact two-sided P values."""
from design import *
import numpy as np,pandas as pd
from itertools import product
from openpyxl import load_workbook
from openpyxl.styles import PatternFill,Font,Alignment
from openpyxl.utils import get_column_letter
def exact(x):
    x=np.array(x,float)
    perms=np.array(list(product((-1,1),repeat=len(x))))@x
    return float(np.mean(np.abs(perms)>=abs(x.sum())-1.e-12))
def holm(x):
    p=np.asarray(x); n=len(p);idx=np.argsort(p)
    return np.minimum(1,np.maximum.accumulate(p[idx]*np.arange(n,0,-1))[np.argsort(idx)])
def contrast(b,g):
    return dict(delta_R2=g[0]-b[0],delta_NRMSE_pp=g[1]-b[1],RMSE_reduction_pct=100*(1-g[2]/b[2]))
def read_inputs(arches,seeds):
    geo=[];sqerr=[];split_rows=[];spectral=[]
    for arch in arches:
        for s in seeds:
            bj=job(arch,s,'')
            b=jload(Path(bj['folder'])/'run_summary.json')
            bf=Path(bj['folder'])/(bj['tag']+'_test_rmse_per_band.csv')
            spec=pd.read_csv(bf)
            for raw in TRAITS:
                gj=job(arch,s,raw)
                assert all(train_ok(j) and pls_ok(j) for j in [bj,gj]),(arch,s,raw)
                g=jload(Path(gj['folder'])/'run_summary.json')
                assert b['args']['seed']==g['args']['seed']==s
                if 'init_hash' in b:assert b['init_hash']==g['init_hash'],gj
                meta=jload(Path(gj['folder'])/(gj['tag']+'_band_weights.json'))
                assert [meta[k] for k in ['n_bands','window_nm','ratio']]==[10,20,3]
                pred=pd.read_csv(Path(gj['folder'])/(gj['tag']+'_test_rmse_per_band.csv'))
                mask=pred.in_window.to_numpy(dtype=bool)
                assert len(pred)==len(spec)==162 and mask.sum()==meta['n_window_bands']
                x=spec.rmse.to_numpy()[mask].mean()
                y=pred.rmse.to_numpy()[mask].mean()
                spectral.append(dict(architecture=arch,trait=LABEL[raw],seed=s,n_bands=int(mask.sum()),
                    baseline_window_RMSE=x,weighted_window_RMSE=y,window_reduction_pct=100*(1-y/x),baseline_epoch=b['best_epoch'],weighted_epoch=g['best_epoch']))
    for k in range(5):
        mat=np.zeros((3831,len(arches),13,len(seeds),2))
        ids=None; refs={}
        for i,a in enumerate(arches):
            for t,raw in enumerate(TRAITS):
                for j,s in enumerate(seeds):
                    for h,tr in enumerate(['',raw]):
                        model=job(a,s,tr)
                        path=Path(model['pls'])/model['source']/f'{raw}_split{k}_df.csv'
                        v=pd.read_csv(path,usecols=['point_id','x','y',raw,'mean']).sort_values('point_id')
                        if ids is None:
                            assert len(v)==3831 and v.point_id.is_unique
                            ids=v.point_id.to_numpy()
                            geo.append(v[['point_id','x','y']])
                        assert np.array_equal(ids,v.point_id)
                        x,y=v['mean'].to_numpy(),v[raw].to_numpy()
                        if raw=='LWC':x,y=100-x,100-y
                        if raw not in refs:refs[raw]=y
                        np.testing.assert_allclose(refs[raw],y,atol=1e-10,rtol=0)
                        e=(x-y)**2;mat[:,i,t,j,h]=e
                        rm=np.mean(e)**.5
                        split_rows.append(dict(architecture=a,trait=LABEL[raw],seed=s,weighted=h,split=k,model=model['tag'],
                           R2=np.corrcoef(x,y)[0,1]**2,NRMSE_pct=100*rm/np.ptp(y),RMSE=rm))
        sqerr.append(mat)
        print('checked PLSR split',k,flush=True)
    result=pd.DataFrame(split_rows)
    assert result.notna().all().all()
    return result,pd.DataFrame(spectral),geo,sqerr
def spatial(geo,errors,arches,seeds):
    """Resample the union of held-out blocks jointly across all products, splits, traits and seeds."""
    loc=pd.concat(geo,ignore_index=True).drop_duplicates('point_id').set_index('point_id').sort_index()
    assert len(loc)==12808
    rows=[]
    for km in [1,2]:
        groups,ix=np.unique(np.floor(loc[['x','y']].to_numpy()/(1000*km)),axis=0,return_inverse=True)
        nb=len(groups);assert nb=={1:351,2:97}[km]
        act=pd.Series(ix,index=loc.index)
        nboot=1000
        weights=np.vstack([np.ones((1,nb)),np.random.default_rng(86010+km).multinomial(nb,np.ones(nb)/nb,nboot)])
        avg=np.zeros((len(weights),len(arches),13,len(seeds),2))
        for v,err in zip(geo,errors):
            codes=act.loc[v.point_id].to_numpy()
            count=weights@np.bincount(codes,minlength=nb)
            block=np.zeros((nb,err.size//len(v)))
            np.add.at(block,codes,err.reshape(len(v),-1))
            avg+=np.sqrt((weights@block)/count[:,None]).reshape(avg.shape)/5
        z=avg.mean(axis=3)
        gains=100*(1-z[:,:,:,1]/z[:,:,:,0])
        for i,a in enumerate(arches):
            for k,t in enumerate(list(LABEL.values())+['Median']):
                d=gains[:,i,k] if k<13 else np.median(gains[:,i,:],axis=1)
                lo,hi=np.percentile(d[1:],[2.5,97.5])
                rows.append(dict(architecture=a,trait=t,block_km=km,n_blocks=nb,n_boot=nboot,RMSE_reduction_pct=d[0],lo_pct=lo,hi_pct=hi))
    return pd.DataFrame(rows)
def analyze(arches,seeds):
    rows,windows,geo,errors=read_inputs(arches,seeds)
    grouped=rows.groupby(['architecture','trait','seed','weighted'])[['R2','NRMSE_pct','RMSE']].mean()
    bootstrap=spatial(geo,errors,arches,seeds)
    paired=[];traits=[];seed_stats=[];headline=[]
    for arch in arches:
        for trait in LABEL.values():
            pairs=[]
            for s in seeds:
                b,g=[grouped.loc[(arch,trait,s,h)].values for h in [0,1]]
                q=contrast(b,g)
                pairs.append(dict(architecture=arch,trait=trait,seed=s,base_R2=b[0],weighted_R2=g[0],base_NRMSE_pct=b[1],
                    weighted_NRMSE_pct=g[1],base_RMSE=b[2],weighted_RMSE=g[2],**q,both=int(q['delta_R2']>0 and q['delta_NRMSE_pp']<0)))
            paired.extend(pairs)
            u=pd.DataFrame(pairs)
            b,g=[u[[f'{k}_{val}' for val in ['R2','NRMSE_pct','RMSE']]].mean().values for k in ['base','weighted']]
            z=contrast(b,g)
            traits.append(dict(architecture=arch,trait=trait,n_seeds=len(seeds),base_R2=b[0],weighted_R2=g[0],base_NRMSE_pct=b[1],weighted_NRMSE_pct=g[1],
                **z,both=int(z['delta_R2']>0 and z['delta_NRMSE_pp']<0),n_seeds_both=u.both.sum(),
                min_delta_R2=u.delta_R2.min(),max_delta_R2=u.delta_R2.max(),min_delta_NRMSE_pp=u.delta_NRMSE_pp.min(),max_delta_NRMSE_pp=u.delta_NRMSE_pp.max(),
                p_RMSE=exact(u.RMSE_reduction_pct),p_R2=exact(u.delta_R2),p_NRMSE=exact(u.delta_NRMSE_pp)))
        v=pd.DataFrame(traits[-13:]);m=pd.DataFrame(paired[-13*len(seeds):])
        for s,g in m.groupby('seed'):
            seed_stats.append(dict(architecture=arch,seed=s,n_both=g.both.sum(),median_delta_R2=g.delta_R2.median(),
                median_delta_NRMSE_pp=g.delta_NRMSE_pp.median(),median_RMSE_reduction_pct=g.RMSE_reduction_pct.median()))
        d=pd.DataFrame(seed_stats[-len(seeds):])
        headline.append(dict(architecture=arch,n_seeds=len(seeds),n_traits_both=v.both.sum(),n_both_every_seed=(v.n_seeds_both==len(seeds)).sum(),
            median_delta_R2=v.delta_R2.median(),median_delta_NRMSE_pp=v.delta_NRMSE_pp.median(),median_RMSE_reduction_pct=v.RMSE_reduction_pct.median(),
            seed_min_pct=d.median_RMSE_reduction_pct.min(),seed_max_pct=d.median_RMSE_reduction_pct.max(),
            p_seed_medians=exact(d.median_RMSE_reduction_pct)))
    h=pd.DataFrame(headline);q=pd.DataFrame(traits)
    h['p_Holm_architectures']=holm(h.p_seed_medians)
    for key in ['p_R2','p_NRMSE','p_RMSE']:
        q[key+'_Holm13']=q.groupby('architecture')[key].transform(holm)
    for t in q.itertuples():
        np.testing.assert_allclose(bootstrap[(bootstrap.architecture==t.architecture)&(bootstrap.trait==t.trait)].RMSE_reduction_pct,t.RMSE_reduction_pct,atol=1.e-9)
    return {'Overview':h,'Trait contrasts':q,'Seeds':pd.DataFrame(seed_stats),'Location intervals':bootstrap,'Pairs':pd.DataFrame(paired),
            'Spectral windows':windows,'Split scores':rows}

def export(tabs,destination,trial):
    destination.mkdir(exist_ok=True,parents=True)
    name='archived_3_seed_check' if trial else 'Group7_five_seeds'
    d1=destination/(name+'.partial.xlsx')
    info=[
        ('Scope','Archived three-seed verification only' if trial else 'Nominal setting for MSAHFNet and TFNet with five paired training seeds each.'),
        ('Design','Top 10 fusion bands, ±20 nm, 3 to 1. An unweighted model is shared among all 13 traits for each architecture and seed.'),
        ('Scoring','Mean of five split scores for each training. R² is squared Pearson r. NRMSE is 100 × RMSE divided by the reference range in each split.'),
        ('Direction','Differences are weighted minus unweighted. Positive RMSE reduction indicates improvement. NRMSE changes are in percentage points.'),
        ('Summary','Calculate each trait’s RMSE reduction after averaging scores over seeds. Then take the median across traits.'),
        ('Inference','Exact two-sided sign flips use the mean of paired seed differences or relative RMSE reductions. Symmetric signs are assumed under the null.'),
        ('Overall test','Within each seed take the median reduction across 13 traits. Test the mean of those seed medians. This order differs from the descriptive summary.'),
        ('Multiplicity','Holm adjustments are per metric and architecture across 13 traits. The two overall tests use a separate family.'),
        ('Resolution','Five paired seeds allow a minimum exact two-sided P of 0.0625. Failure to reject cannot establish equivalence.' if not trial else 'Three paired seeds allow a minimum exact two-sided P of 0.25.'),
        ('Location intervals','Conditional 2.5th and 97.5th percentiles from 1,000 shared block resamples, with all fitted models fixed. They exclude retraining uncertainty.'),
        ('Windows','Mean per-band RMSE in the same spectral window on the fusion test image.'),
        ('LDMC','The stored water-per-fresh-mass percentage is transformed to 100 minus the percentage. Area-based LWC is separate.')]
    sheets={'Readme':pd.DataFrame(info,columns=['Topic','Definition']),**tabs}
    with pd.ExcelWriter(d1,engine='openpyxl') as writer:
        for title,d in sheets.items():
            assert d.notna().all().all()
            assert np.isfinite(d.select_dtypes(include='number').to_numpy()).all()
            d.to_excel(writer,sheet_name=title,index=False)
            if title!='Readme':
                csv=destination/(title.lower().replace(' ','_')+'.csv')
                write_text(csv,d.to_csv(index=False))
            ws=writer.sheets[title]
            ws.sheet_view.showGridLines=False;ws.sheet_view.zoomScale=85
            ws.freeze_panes='C2' if title!='Readme' else 'A2'
            if title!='Readme':ws.auto_filter.ref=ws.dimensions
            ws.row_dimensions[1].height=34
            for i,head in enumerate(d.columns,1):
                width=112 if title=='Readme' and i==2 else max(17,min(35,len(head)+6))
                if head=='model':width=56
                if title=='Readme' and i==1:width=23
                ws.column_dimensions[get_column_letter(i)].width=width
                c=ws.cell(1,i);c.value=head.replace('_',' ')
                c.font=Font(name='Calibri',color='FFFFFF',bold=True)
                c.fill=PatternFill('solid',fgColor='174A5D')
                c.alignment=Alignment(horizontal='center',vertical='center',wrap_text=True)
            for i in range(2,len(d)+2):
                ws.row_dimensions[i].height=39 if title=='Readme' else 20
                for c in ws[i]:
                    c.fill=PatternFill('solid',fgColor='EFF6F7' if i%2==0 else 'FFFFFF')
                    c.font=Font(name='Calibri',color='183747',bold=c.column==1)
                    c.alignment=Alignment(vertical='center',wrap_text=title=='Readme',indent=1)
                    if isinstance(c.value,float):c.number_format='0.00000;-0.00000;0.00000'
    v=load_workbook(d1,read_only=True)
    assert v['Split scores'].max_row==len(tabs['Split scores'])+1
    assert v['Pairs'].max_row==len(tabs['Pairs'])+1
    v.close()
    os.replace(d1,destination/(name+'.xlsx'))
    save(destination/'complete.json',dict(generated=now(),archived_preflight_only=trial,workbook=name+'.xlsx',counts={k:len(v) for k,v in tabs.items()}))
if __name__=='__main__':
    trial=sys.argv[1:]==['--preflight']
    if trial:
        tabs=analyze(['MSAHFNet'],range(3))
        ref=pd.read_csv(H/'part1/data/nominal.csv').set_index('trait')
        new=tabs['Trait contrasts'].set_index('trait')
        for key in ('delta_R2','delta_NRMSE_pp','RMSE_reduction_pct','p_RMSE','p_R2','p_NRMSE','n_seeds_both'):
            np.testing.assert_allclose(new[key],ref.loc[new.index,key],atol=1.e-9)
        z=tabs['Location intervals'].set_index(['trait','block_km'])
        y=pd.read_csv(H/'part1/data/conditional_blocks.csv').query('N==10 and R==3 and W==20').set_index(['trait','km'])
        for key in ['lo_pct','hi_pct']:
            np.testing.assert_allclose(z[key],y.loc[z.index,key],atol=1.e-8)
        export(tabs,STATUS/'preflight'/'summary',True)
    else:
        assert all(pls_ok(j) and train_ok(j) for j in ALL)
        tabs=analyze(list(FUSION),range(5))
        assert len(tabs['Pairs'])==130 and len(tabs['Split scores'])==1300
        export(tabs,STATS,False)
    print(tabs['Overview'].round(7).to_string(index=False),flush=True)
