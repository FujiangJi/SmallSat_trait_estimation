"""Verified paired scale comparisons at 5 m and 60 m."""
from prepare import *
u=dict(np.load(CACHE/'support.npz'))
ids,n=u['ids'],u['n']
with np.load(T/'figures/Fig_S2/source_data/validation_pairs.npz') as w:
    assert list(w['sources'])==sources
    p5=w['predicted'][1:]
    y5=w['reference'][0]
    loc=w['location_code']
    np.testing.assert_array_equal(np.unique(np.stack([ids[v] for v in u['val']]),return_inverse=True)[1].reshape(loc.shape),loc)
old4=pd.read_csv(T/'figures/Fig_4/source_data/validation_splits.csv').set_index(['source','trait','split'])
stats=[]
direct=[]
def record(design,j,s,count,r2,rmse,nrmse=None):
    assert np.isfinite(r2).all() and np.isfinite(rmse).all() and (rmse>0).all()
    for k,l in enumerate(labels):
        stats.append([design,j+1,names[s],l,int(count),r2[k],rmse[k],nrmse[k] if nrmse is not None else None])
def score(design,j,s,y,p,weights=None):
    assert y.shape==p.shape and p.shape[1]==13 and np.isfinite(p).all() and np.isfinite(y).all()
    w=np.ones(len(y)) if weights is None else weights
    w=w[:,None]
    r=y-(y*w).sum(0)/w.sum()
    q=p-(p*w).sum(0)/w.sum()
    r2=(r*q*w).sum(0)**2/((r*r*w).sum(0)*(q*q*w).sum(0))
    rmse=np.sqrt(((y-p)**2*w).sum(0)/w.sum())
    record(design,j,s,len(y),r2,rmse,100*rmse/np.ptp(y,axis=0))
    return r2,rmse
def read_models():
    for s,source in enumerate(sources):
        with np.load(CACHE/f'{source}.npz') as w:
            assert np.array_equal(w['ids'],ids)
            x=w['x60']
            if s:
                a5=w['all_pixel_stats']
                x5=w['x5']
                xfull=w['xfull']
        for j,val in enumerate(u['val']):
            test=ids[val]
            nb=n[val]
            ref=u['y60'][val]
            assert len(test)==3831
            for arm in ['full','valid']:
                typ=arm if s else 'full'
                with np.load(FITS/f'{typ}_{source}_{j}.npz') as m:
                    assert np.array_equal(test,m['test']) and np.array_equal(m['train'],ids[~val])
                    assert not np.intersect1d(m['train'],test).size
                    assert np.array_equal(m['truth'],ref)
                    assert np.array_equal(m['selected'],m['press'].argmin(1)+1)
                    pred=m['pred']
                    coef=m['beta']
                    np.testing.assert_allclose(pred,(xfull if s and arm=='full' else x)[val]@coef[:,:-1].T+coef[:,-1],atol=1.e-7,rtol=1.e-7)
                    if arm=='full':
                        for tr,k,er,ep in m['direct']:
                            direct.append([names[s],labels[int(tr)],j+1,int(k),er,ep])
                score('refit_60m_'+arm,j,s,ref,pred)
                if arm=='full':
                    ok=nb==144
                    score('refit_60m_complete_test',j,s,ref[ok],pred[ok])
            if not s:continue
            np.testing.assert_allclose(u['y5'][val],y5[j],rtol=1e-7)
            r2,err=score('original_5m',j,s,y5[j],p5[s-1,j])
            old=old4.loc[[(source,tr,j) for tr in traits]]
            np.testing.assert_allclose(old.r2.values,r2,atol=1e-10)
            np.testing.assert_allclose(old.RMSE.values,err,atol=1e-10)
            with np.load(R/f'8_protocol_check/fits/clean_{source}_{j}.npz') as w:
                assert np.array_equal(test,w['test']) and np.array_equal(w['train'],ids[~val])
                coef=w['betas'][0].copy()
                coef[2]*=-1
                coef[2,-1]+=100
            np.testing.assert_allclose(x5[val]@coef[:,:-1].T+coef[:,-1],p5[s-1,j],rtol=1e-6,atol=1e-5)
            yhat=x[val]@coef[:,:-1].T+coef[:,-1]
            assert (a5[j,2]==nb.sum()).all()
            record('fixed_5m_pixels',j,s,nb.sum(),a5[j,0],a5[j,1])
            _,rm=score('fixed_60m_weighted',j,s,ref,yhat,nb)
            # Arithmetic averaging reduces or preserves SSE at fixed weights.
            assert (rm<=a5[j,1]+1e-8).all()
            score('fixed_60m_equal',j,s,ref,yhat)
def simple(df,arm):
    return df[df.design==arm].drop(columns='design').set_index(['product','trait'])
def summary(df):
    x=simple(df,'refit_60m_full')
    g=simple(df,'original_5m')
    def sep(m):
        z=m.loc[names[2:]].copy()
        for base,lab in [('PlanetScope','ps'),('EMIT','em')]:
            if base not in m.index.get_level_values(0):continue
            t=m.loc[base].reindex(z.index.get_level_values(1))
            z['R2gain_'+lab]=z.R2.to_numpy()-t.R2.to_numpy()
            z['reduction_'+lab]=100*(1-z.RMSE.to_numpy()/t.RMSE.to_numpy())
        return z
    frames=[]
    winners=[]
    for arm in ['original_5m','refit_60m_full','refit_60m_valid','refit_60m_complete_test']:
        q=simple(df,arm)
        zz=sep(q).reset_index()
        zz.insert(0,'design',arm)
        frames.append(zz)
        a=q.reset_index()
        for l in labels:
            t=a[a.trait==l]
            w=t.loc[t.R2.idxmax()]
            v=t.loc[t.RMSE.idxmin()]
            winners.append([arm,l,w['product'],w.R2,v['product'],v.RMSE])
        print(arm,flush=True)
        for lab in ['ps','em']:
            if 'reduction_'+lab in zz:
                k=zz['reduction_'+lab]
                print(lab,(k>0).sum(),np.round([k.min(),k.median(),k.max()],4),'median gain',round(zz['R2gain_'+lab].median(),4),flush=True)
    pairs=pd.concat(frames,ignore_index=True)
    pairs.to_csv(DATA/'comparison_by_trait.csv',index=False)
    winners=pd.DataFrame(winners,columns=['design','trait','highest_R2','R2','lowest_RMSE','RMSE'])
    winners.to_csv(DATA/'rankings.csv',index=False)
    print(winners[winners.design=='refit_60m_full'].to_string(index=False))
    print(x.groupby('product').R2.agg(['min','median','max']).round(4))
    def diffs(q,t):
        result=q[['R2','RMSE']].join(t[['R2','RMSE']],lsuffix='_5m',rsuffix='_60m',how='left')
        assert result.shape==(130,4) and result.notna().all().all()
        result['delta_R2']=result.R2_60m-result.R2_5m
        result['RMSE_reduction_pct']=100*(1-result.RMSE_60m/result.RMSE_5m)
        return result
    A=diffs(g,x)
    B=diffs(simple(df,'fixed_5m_pixels'),simple(df,'fixed_60m_weighted'))
    C=diffs(simple(df,'fixed_5m_pixels'),simple(df,'fixed_60m_equal'))
    for q,file in [(A,'scale_refit'),(B,'scale_fixed'),(C,'scale_fixed_equal')]:
        print(file,(q.delta_R2>0).sum(),(q.RMSE_reduction_pct>0).sum(),q[['delta_R2','RMSE_reduction_pct']].agg(['min','median','max']).round(5))
        q.to_csv(DATA/f'{file}.csv')
    g2=pairs[pairs.design=='refit_60m_full'].groupby('product').agg(n_better_PS=('reduction_ps',lambda s:(s>0).sum()),median_vs_PS=('reduction_ps','median'),n_better_EMIT=('reduction_em',lambda s:(s>0).sum()),median_vs_EMIT=('reduction_em','median'))
    g2.to_csv(DATA/'by_fusion_product.csv')
    print(g2.round(3))
    q=x.loc['EMIT'].join(x.loc['PlanetScope'],lsuffix='_EMIT',rsuffix='_PS')
    print('EMIT vs PlanetScope',np.sum(q.RMSE_EMIT<q.RMSE_PS),np.median(100*(1-q.RMSE_EMIT/q.RMSE_PS)))
    fig=df[df.design.isin(['refit_60m_full','original_5m'])].copy()
    fig['resolution_m']=np.where(fig.design=='original_5m',5,60)
    assert len(fig)==273
    fig[['resolution_m','product','trait','R2','RMSE','NRMSE_pct','R2_split_sd','RMSE_split_sd']].sort_values('resolution_m',kind='stable').to_csv(DATA/'Fig_4.csv',index=False)
if __name__=='__main__':
    read_models()
    pd.DataFrame(direct,columns=['source','trait','split','components','max_relative_PRESS_error','max_abs_prediction_error']).to_csv(DATA/'direct_check.csv',index=False)
    raw=pd.DataFrame(stats,columns=['design','split','product','trait','n','R2','RMSE','NRMSE_pct'])
    assert not raw.duplicated(['design','product','trait','split']).any()
    assert raw.groupby(['design','product','trait']).size().eq(5).all()
    raw.to_csv(DATA/'split_metrics.csv',index=False)
    df=raw.groupby(['design','product','trait'],sort=False).agg(R2=('R2','mean'),RMSE=('RMSE','mean'),NRMSE_pct=('NRMSE_pct','mean'),R2_split_sd=('R2','std'),RMSE_split_sd=('RMSE','std')).reset_index()
    df.to_csv(DATA/'mean_metrics.csv',index=False)
    summary(df)
