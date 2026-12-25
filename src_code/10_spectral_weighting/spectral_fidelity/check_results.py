"""Cross-check the constant channels, saved coefficients and summary values."""
import study_paths as study
from pathlib import Path
import sys,hashlib, json
import numpy as np,pandas as pd
from scipy.stats import spearmanr
p=study.output_dir('15_spectral_fidelity/paired_analysis')
root=p.parents[2]
redo=root/'redo_experiments'
rr=pd.read_csv(p/'raster_band_audit.csv')
zero=rr[rr.sample_zeros_of_19152==19152]
cols=['CONSSFCNN_model_%d_nm'%n for n in zero.wavelength_nm]
assert len(cols)==16
tlist='chl_area LWC_area LWC LMA lignin cellulose hemicellulose %C nitrogen phenolics_mg_g phosphorus potassium sulfur'.split()
beta_records=[]
for t in tlist:
    for k in range(5):
        path=redo/'5_random_modeling_clean'/'CONSSFCNN'/f'{t}_split{k}_coefficients.csv'
        b=pd.read_csv(path)
        assert len(b)==20
        data=b[cols].to_numpy()
        assert np.isfinite(data).all()
        beta_records.append(dict(trait=t,split=k+1,n_fits=len(b),n_zero_band_coefficients=data.size,
                        max_abs_coefficient=np.max(abs(data)),nonzero=int(np.count_nonzero(data))))
checks=pd.DataFrame(beta_records)
checks.to_csv(p/'coefficient_checks.csv',index=False)
print(checks[['n_fits','n_zero_band_coefficients','nonzero']].sum().to_dict(),checks.max_abs_coefficient.max())
with np.load(p/'paired_inputs.npz',allow_pickle=False) as a:
    use=a['validation']&a['interior']
    ids=a['point_id'];nam=a['products'];objects=a['traits']
    ref=a['reference'];pred=a['holdout'];nm=a['wl_nm']
with np.load(p/'spectral_inputs.npz',allow_pickle=False) as b:
    w=b['nm'];truth=b['aligned'];spec=b['product_spectra']
    np.testing.assert_array_equal(ids,b['point_id'])
# Rebuild all primary scores by direct sums and scalar correlations.
ans=pd.read_csv(p/'paired_products.csv').set_index('product')
per=pd.read_csv(p/'rank_by_trait.csv').set_index('trait')
bysplit=pd.read_csv(p/'splits.csv').query("design=='Random'").set_index(['product','trait','split'])
tmean=np.zeros((9,13));rmean=tmean.copy()
for j,prod in enumerate(nam):
    for k,v in enumerate(use):
        for g,t in enumerate(objects):
            pair=bysplit.loc[prod,t,k]
            y,yhat=ref[v,g],pred[k,v,j,g]
            rmse=np.linalg.norm(y-yhat)/np.sqrt(v.sum())
            r2=np.corrcoef(y,yhat)[0,1]**2
            np.testing.assert_allclose([rmse,r2],[pair.trait_RMSE,pair.trait_R2],atol=1.e-11,rtol=0)
            tmean[j,g]+=rmse/5
            rmean[j,g]+=r2/5
assert np.all(ans.loc[nam].wins_RMSE==np.bincount(tmean.argmin(0),minlength=9))
assert np.all(ans.loc[nam].wins_R2==np.bincount(rmean.argmax(0),minlength=9))
for n,remove in [(160,[]),(144,zero.wavelength_nm.to_numpy())]:
    inc=np.isin(w,nm)&~np.isin(w,remove)
    assert inc.sum()==n
    vals=np.array([np.mean([np.linalg.norm((spec[v,j]-truth[v])[:,inc])/np.sqrt(v.sum()*n) for v in use]) for j in range(9)])
    np.testing.assert_allclose(vals,ans.loc[nam,str(n)],atol=1e-12,rtol=0)
    for omit in ([False,True] if n==160 else [False]):
        tag='Omit ConSSFCNN' if omit else ('Common 144' if n==144 else 'All 160')
        eligible=nam!='ConSSFCNN' if omit else np.ones(9,dtype=bool)
        rho=np.array([spearmanr(vals[eligible],column[eligible]).statistic for column in tmean.T])
        np.testing.assert_allclose(per.loc[objects,tag],rho,atol=1e-11,rtol=0)
        print(tag,np.median(rho))
# Compare the five-fold full-area rankings, paired subset and the independent 60 m comparison.
ff=pd.read_csv(redo/'12_spatial_scale/source_data/mean_metrics.csv')
for design in ['original_5m','refit_60m_full']:
    scores=ff[ff.design==design].pivot(index='product',columns='trait',values='R2')
    print(design,'winning R2',scores.idxmax().value_counts().to_dict())
print('All 585 trait RMSEs and R2s and the paired ranks reproduced from arrays.')
