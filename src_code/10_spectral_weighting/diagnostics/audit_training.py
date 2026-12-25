"""Independent check of 317 run records and the airborne-model wavelength selection."""
from audit_predictions import *
def windows(coef,waves,n,w):
    imp=np.abs(coef.mean(axis=0))
    score=np.array([imp[abs(waves-x)<=5].mean() if (abs(waves-x)<=5).any() else 0 for x in band])
    centers=band[np.argsort(-score)[:n]]
    mask=np.any(abs(band[:,None]-centers[None,:])<=w,axis=1)
    return np.sort(centers),mask
def run():
    mdir=fusion/'2_saved_models'
    files=sorted(mdir.glob('*/run_summary.json'))
    exp={f'baseline_s{i}' for i in range(5)}|{tag(raw,n,w,r,i) for raw in traits for n,w,r in settings for i in range(3)}
    assert len(exp)==317 and exp<={p.parent.name for p in files}
    runs=[];spec={}; info=[];stability=[]; bands={}
    for raw,t in traits.items():
        ps=list((project/'0_shift_hr_traits_paras'/'SHIFT_PLSR_raw_coef').glob(f'PLSR_raw_coef_{raw}_[[]*.json'))
        assert len(ps)==1
        model=load(ps[0])
        waves=np.array(model['wavelengths'])
        beta=np.array(model['model']['coefficients'])
        assert beta.shape==(200,len(waves))
        assert not any('vip' in k.lower() for sub in [model,model['model'],model['model_diagnostics']] for k in sub)
        for n,w in product([10,5],[20,10]):
            centers,mask=windows(beta,waves,n,w)
            bands[(raw,n,w)]=(centers,mask)
        centers,mask=bands[(raw,10,20)]
        # Selection consistency of individual coefficient vectors vs ensemble. Descriptive only.
        single=[windows(x[None,:],waves,10,20) for x in beta]
        overlap=[np.isin(c,centers).sum() for c,_ in single]
        jac=[np.sum(ms&mask)/np.sum(ms|mask) for _,ms in single]
        stability.append(dict(trait=t,n_coefs=len(beta),min_nm=waves.min(),max_nm=waves.max(),centers_nm=', '.join(map(str,centers)),
            n_weighted=mask.sum(),weighted_pct=100*mask.mean(),weighted_in_PLSR=np.isin(band[mask],pls).sum(),
            centers_absent_PLSR=', '.join(str(x) for x in centers if x not in pls) or 'none',
            median_shared_centers=np.median(overlap),median_window_Jaccard=np.median(jac),median_window_overlap_pct=100*np.median([np.sum(ms&mask)/np.sum(mask) for _,ms in single]),
            min_single_overlap=min(overlap),max_single_overlap=max(overlap)))
    for u in sorted(exp):
        p=mdir/u
        j=load(p/'run_summary.json')
        a=j['args']
        assert a['tag']==j['tag']==u and j['n_bands_model']==len(band)==162 and not a['skip_train']
        assert (a['epochs'],a['min_epochs'],a['patience'],a['lr'],a['patch'])==(500,100,50,.0001,120)
        assert u.endswith('_s'+str(a['seed']))
        log=pd.read_csv(p/f'{u}_training_log.csv')
        epoch=log.loc[log.val_loss.idxmin(),'epoch']
        assert epoch==j['best_epoch'] and np.isclose(log.val_loss.min(),j['best_val_loss'])
        assert (p/f'{u}_best.pth').stat().st_size>0 and (fusion/'4_point_samples'/f'{u}_reflectance.csv').stat().st_size>0
        v=pd.read_csv(p/f'{u}_test_rmse_per_band.csv')
        assert np.array_equal(v.band,np.arange(162)) and np.isfinite(v.rmse).all()
        spec[u]=v.rmse.to_numpy()
        if a['variant']=='guided':
            raw=a['traits']
            n,w,r=map(int,[a['n_bands'],a['window'],a['ratio']])
            assert j['traits']==[raw] and tag(raw,n,w,r,a['seed'])==u
            meta=load(p/f'{u}_band_weights.json')
            centers,mask=bands[(raw,n,w)]
            assert np.array_equal(meta['per_trait'][raw]['top_bands_nm'],centers)
            assert np.array_equal(meta['window_bands_nm'],band[mask]) and meta['ratio']==r and meta['window_nm']==w and meta['n_bands']==n
            assert np.array_equal(v.in_window,mask)
            assert np.isclose(meta['window_share_of_loss_weight'],(r*mask.sum())/(r*mask.sum()+(~mask).sum()))
        else:
            assert a['variant']=='baseline'
        runs.append(dict(run=u,seed=a['seed'],variant=a['variant'],epochs=len(log),best_epoch=epoch,logged_hours=j['hours'],test_tile_RMSE=float(j['test']['RMSE']),test_tile_SAM=float(j['test']['SAM'])))
    for raw,t in traits.items():
        for n,w,r in settings:
            centers,mask=bands[(raw,n,w)]
            for i in range(5):
                b=f'baseline_s{i}'
                for u in ([b,tag(raw,n,w,r,i)] if i<3 else [b]):
                    info.append(dict(trait=t,N=n,W=w,R=r,seed=i,run=u,weighted_bands=mask.sum(),window_mean_band_RMSE=np.mean(spec[u][mask]),outside_mean_band_RMSE=np.mean(spec[u][~mask])))
    pd.DataFrame(runs).to_csv(out/'runs.csv',index=False)
    pd.DataFrame(info).to_csv(out/'windows.csv',index=False)
    df=pd.DataFrame(stability)
    df.to_csv(out/'coefficient_check.csv',index=False)
    print('Verified',len(runs),'models',len(info),'in-window checks')
    print(df[['trait','n_weighted','weighted_in_PLSR','centers_absent_PLSR','median_shared_centers','median_window_Jaccard']].round(3).to_string(index=False))
if __name__=='__main__':run()
