"""Report draw-wise medians and paired outcomes. Run with --main to omit extra checks."""
from formal_inputs import *
J=R/'7_temporal_revision'
G=R/'9_spatial_independence'
TAGS=['primary','bound_S3','spatial_main','matched_random','low_change','mixed']
MODES=('Fixed','Refitted')
REF=['EMIT','PlanetScope','Fused HR-HSI']
SOURCES=['EMIT','PlanetScope','DSSFNet','MSHFNet','MSAHFNet','SSFCNN','TFNet','ConSSFCNN','ResTFNet','MSDCNN','SSRNet']
def quant(a):
    return np.quantile(a,[.025,.50,.975],axis=0)
def short(a,key):
    v=quant(a)
    return {key:v[1],key+'_lo':v[0],key+'_hi':v[2]}
def sections(tag):
    yield 'Original',0,slice(0,1)
    if tag=='bound_S3':
        for m in range(2):yield 'S3',m,slice(1,D+1)
    else:
        for i,name in enumerate(SC):
            for m in range(2):yield name,m,slice(2+i*D,2+(i+1)*D)
def main_data():
    frames=[];qa=[];reference=[]
    for src in S:
        splits=[]
        for j in range(5):
            with np.load(FIT/f'{src}_{j}.npz') as f:
                z=f['stats']
                assert z.shape==(2,2+3*D,13,5) and int(f['n'])==D and int(f['offset'])==0
                np.testing.assert_allclose(z[0,0],z[1,0],rtol=1e-10,atol=1e-10)
                if src!='EMIT':np.testing.assert_allclose(z[:,0],z[:,1],rtol=1e-9,atol=1e-9)
                if src=='EMIT':reference.append((f['train'],f['test']))
                else:
                    for vals,vals2 in zip(reference[j],(f['train'],f['test'])):np.testing.assert_array_equal(vals,vals2)
                qa.append(dict(source=src,split=j,max_prediction_delta=float(f['delta']),max_relative_PRESS_delta=float(f['press_error']),
                               min_k=f['components'].min(),max_k=f['components'].max()))
                splits.append(z)
        frames.append(np.stack(splits))
    stats=np.stack(frames)
    assert np.isfinite(stats).all()
    pd.DataFrame(qa).to_csv(QC/'model_baseline.csv',index=False)
    assert len(np.unique(np.concatenate([te for tr,te in reference])))==12808
    return stats
def load_extra(tag):
    z=[];weights=[];ref=[];index=ftab().index
    for src in S[1:]:
        stack=[]
        for j in range(5):
            with np.load(FIT/f'{tag}_{src}_{j}.npz') as f:
                stack.append(f['mse'])
                tr,te=f['train'],f['test']
                if src=='Planet':
                    weights.append(len(te)); ref.append((tr,te))
                else:
                    for v,u in zip(ref[j],(tr,te)):np.testing.assert_array_equal(v,u)
                if tag=='mixed':
                    with np.load(FIT/f'low_change_{src}_{j}.npz') as g:
                        np.testing.assert_array_equal(np.sort(te),np.sort(g['test']))
                        assert len(tr)==len(g['train'])
        z.append(np.stack(stack))
    mse=np.stack(z)
    assert np.isfinite(mse).all() and np.min(mse)>0
    if tag in ('spatial_main','matched_random'):
        assert sum(weights)==3478 and len(set(np.concatenate([te for tr,te in ref])))==3478
        return np.sqrt(np.average(mse,axis=1,weights=weights))
    return np.sqrt(mse).mean(1)
def check_baseline(tag,arr):
    if tag in ['spatial_main','matched_random']:
        df=pd.read_csv(G/'summary.csv').set_index('analysis').loc[tag]
        old,ct=df.median_reduction_pct,df.lower_RMSE
        table=pd.read_csv(G/'by_pair.csv')
        prior=table.loc[table.analysis.eq(tag)].pivot(index='product',columns='trait',values='reduction_pct').loc[SOURCES[2:],NAMES]
        np.testing.assert_allclose(arr,prior.values,rtol=0,atol=1e-5)
    else:
        g=dict(primary='full',bound_S3='full',low_change='refit',mixed='control')[tag]
        df=pd.read_csv(J/'tables/contrasts.csv')
        df=df.loc[(df.group==g)&(df.baseline=='Planet')].pivot(index='source',columns='trait',values='reduction_pct').loc[S[2:],T]
        old,ct=np.median(df),np.sum(df.values>0)
        np.testing.assert_allclose(arr,df.values,rtol=0,atol=1e-5)
    np.testing.assert_allclose(np.median(arr),old,rtol=0,atol=1e-5)
    assert int((arr>0).sum())==ct
def main():
    stats=main_data()
    metrics=dict(RMSE=np.sqrt(stats[...,0]).mean(1),R2=stats[...,1].mean(1),
                 NRMSE_draw_pct=stats[...,2].mean(1),NRMSE_pct=stats[...,3].mean(1),bias=stats[...,4].mean(1))
    summaries=[];bytrait=[];byproduct=[];all_draws=[];convergence=[];all_sources=[];paired=[];source_draws=[]
    tasks=TAGS[:1] if '--main' in sys.argv else (TAGS[:4] if '--spatial' in sys.argv else TAGS)
    for tag in tasks:
        rm=metrics['RMSE'][1:] if tag=='primary' else load_extra(tag)
        red=100*(1-rm[1:]/rm[0])
        check_baseline(tag,red[:,0,0])
        for sc,m,ix in sections(tag):
            mode=MODES[m] if sc!='Original' else 'Original'
            meta=dict(design=tag,scenario=sc,PLSR=mode)
            r=red[:,m,ix,:].transpose(1,0,2)
            n=len(r)
            val=np.median(r,axis=(1,2));win=(r>0).sum((1,2))
            names=np.arange(1,n+1) if n>1 else np.array([0])
            summaries.append(dict(**meta,n=n,**short(val,'reduction_pct'),**short(win,'wins'),draws_positive=(val>0).sum(),
                                  all_pairs_lower=(r.min(0)>0).sum(),pairs_median_lower=(np.median(r,axis=0)>0).sum(),
                                  min_median=val.min(),max_median=val.max()))
            all_draws.append(pd.DataFrame(dict(**meta,draw=names,reduction_pct=val,wins=win)))
            for h,label in enumerate(NAMES):
                x=np.median(r[:,:,h],axis=1)
                wh=(r[:,:,h]>0).sum(1)
                bytrait.append(dict(**meta,trait=label,**short(x,'reduction_pct'),**short(wh,'wins'),draws_positive=(x>0).sum(),n=n))
                for i,src in enumerate(SOURCES[2:]):
                    z=r[:,i,h]
                    paired.append(dict(**meta,source=src,trait=label,**short(z,'reduction_pct'),draws_positive=(z>0).sum(),n=n))
            if sc!='Original':
                for first,end in [(0,100),(0,250),(250,500),(0,500)]:
                    q=quant(val[first:end]);d=q-quant(val)
                    convergence.append(dict(**meta,first=first+1,last=end,median=q[1],lo=q[0],hi=q[2],delta_pp=d[1],
                                            max_endpt_delta_pp=max(abs(d[0]),abs(d[2]))))
            if tag!='primary':continue
            for i,src in enumerate(SOURCES):
                for h,label in enumerate(NAMES):
                    v=dict(**meta,source=src,metres=(60 if i==0 else 5),trait=label,units=UNITS[h])
                    for key,data in metrics.items():v.update(short(data[i,m,ix,h],key))
                    all_sources.append(v)
            for i,grp in enumerate(REF):
                vals=dict(**meta,source=grp,metres=(60 if i==0 else 5),n_pairs=(117 if i==2 else 13))
                raw=dict(**vals,draw=names)
                for key in ['R2','NRMSE_pct','NRMSE_draw_pct']:
                    u=metrics[key][slice(i,i+1 if i<2 else None),m,ix]
                    v=np.median(u,axis=(0,2))
                    raw[key]=v
                    vals.update(short(v,key))
                byproduct.append(vals);source_draws.append(pd.DataFrame(raw))
        print('checked',tag,flush=True)
    pd.concat(source_draws,ignore_index=True).to_csv(OUT/'metric_draws.csv',index=False)
    pd.concat(all_draws,ignore_index=True).to_csv(OUT/'draws.csv',index=False)
    for nme,rows in [('overall',summaries),('by_trait',bytrait),('pairs',paired),('source_metrics',all_sources),
                     ('product_groups',byproduct),('convergence',convergence)]:
        df=pd.DataFrame(rows)
        df.to_csv(OUT/(nme+'.csv'),index=False)
        if nme=='overall':
            print(df[['design','scenario','PLSR','reduction_pct','reduction_pct_lo','reduction_pct_hi','wins','draws_positive']].round(4).to_string(index=False))
    em=metrics['RMSE'][0]
    r2=metrics['R2'][0]
    em_control=[]
    for m in range(2):
        for h,t in enumerate(NAMES):
            em_control.append(dict(PLSR=MODES[m],trait=t,RMSE_delta_pct=100*(em[m,1,h]/em[m,0,h]-1),R2_delta=r2[m,1,h]-r2[m,0,h]))
    pd.DataFrame(em_control).to_csv(QC/'EMIT_control.csv',index=False)
if __name__=='__main__':main()
