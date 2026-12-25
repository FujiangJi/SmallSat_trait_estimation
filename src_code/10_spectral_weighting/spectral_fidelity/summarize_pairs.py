"""Independent checks, spatial resampling, product omission and 60 m comparisons.
Use the original five random holdouts in the test tile. No model is refitted.
Run audit_bands.py, rebuild_pairs.py and check_forward.py first. All paths are local.
"""
import study_paths as study
import os,sys,json
from pathlib import Path
for var in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[var]='1'
import numpy as np,pandas as pd,scipy
from scipy.stats import rankdata,spearmanr
p=study.output_dir('15_spectral_fidelity/paired_analysis')
r=p.parents[1]
def get(name):
    with np.load(p/name,allow_pickle=False) as z: return {k:z[k] for k in z.files}
a=get('paired_inputs.npz')
b=get('spectral_inputs.npz')
assert (a['point_id']==b['point_id']).all()
products=a['products']; traits=a['traits']; con='ConSSFCNN'; ic=products.tolist().index(con)
audit=pd.read_csv(p/'raster_band_audit.csv')
allzero=audit.wavelength_nm[audit.ConSSFCNN_zero==audit.ConSSFCNN_total].values
assert len(allzero)==14
np.testing.assert_array_equal(a['allzero_nm'],audit.wavelength_nm[audit.sample_zeros_of_19152==19152])
assert (audit.loc[audit.sample_zeros_of_19152==19152,['EMIT_min','AVIRIS_NG_test_min']]>0).all().all()
bands=np.isin(b['nm'],a['wl_nm']); valid=bands&~np.isin(b['nm'],a['allzero_nm'])
assert bands.sum()==160 and valid.sum()==144
v=a['validation']&a['interior']
site=v.any(axis=0)
assert np.unique(a['point_id'][site]).size==968 and v.sum()==1466
X=b['product_spectra']
Y=b['aligned']
assert np.isfinite(X).all() and np.isfinite(Y).all()
assert (X[:,ic,np.isin(b['nm'],a['allzero_nm'])][site]==0).all()
mask=np.arange(len(products))
sq=(X-Y[:,None,:])**2
se=np.mean(sq[:,:,bands],axis=2)
np.testing.assert_allclose(se**.5,a['spec_rmse'],rtol=1e-11)
err2=(a['holdout']-a['reference'][None,:,None,:])**2
fits=pd.read_csv(p/'products.csv').query("design=='Random' and scenario=='PLSR160'").set_index('product').loc[products]
# All raster and holdout predictions have already been matched in rebuild_pairs.py.
table=pd.read_csv(p/'product_traits.csv').query("design=='Random' and scenario=='PLSR160'")
truth_rank=pd.read_csv(p/'ranks.csv').query("design=='Random' and scenario=='PLSR160' and group=='All'").set_index('trait').loc[traits]
def bytrait(name):
    return table.pivot(index='product',columns='trait',values=name).loc[products,traits].to_numpy()
rmse=bytrait('trait_RMSE')
r2=bytrait('trait_R2')
np.testing.assert_allclose(rmse,np.mean([np.sqrt(err2[k,idx].mean(axis=0)) for k,idx in enumerate(v)],axis=0))
assert np.all(np.diff(np.sort(rmse,axis=0),axis=0)>0) and np.all(np.diff(np.sort(r2,axis=0),axis=0)>0)
def paired_rho(sp,tr):
    """One rho per trait per replicate. Only the product axis is ranked."""
    x=rankdata(sp,axis=1)[:,:,None]
    y=rankdata(tr,axis=1)
    x=x-x.mean(axis=1,keepdims=True);y=y-y.mean(axis=1,keepdims=True)
    return (x*y).sum(axis=1)/np.sqrt((x**2).sum(axis=1)*(y**2).sum(axis=1))
def ranks(x,y):
    return np.array([spearmanr(x,y[:,i]).statistic for i in range(len(traits))])
def summarize(name,x,y,ix):
    spec=x[:,ix]; target=y[:,ix,:]
    rho=paired_rho(spec,target)
    med=np.median(rho,axis=1)
    np.testing.assert_allclose(rho[0],ranks(spec[0],target[0]),atol=1e-10)
    top=spec[0].argmin()
    rec={'comparison':name,'n_products':len(ix),'best_spec':products[ix[top]],
        'same_winner':int((target[0].argmin(axis=0)==top).sum()),
        'median_rho':med[0],'min_rho':rho[0].min(),'max_rho':rho[0].max(),
        'positive':int((rho[0]>0).sum())}
    if len(med)>1:
        rec['lo'],rec['hi']=np.quantile(med[1:],[.025,.975])
    return rec,rho[0],med
# Use identical resampled blocks for the original holdouts, all products and traits.
# No row gets an independent weight the second time that its point is held out.
nboot=1000
result=[]; by_trait=[]; boots={}; blocks=[]
met={}
for km in [1,2]:
    grids,inv=np.unique(np.floor(a['xy'][site]/(1000*km)).astype(int),axis=0,return_inverse=True)
    nb=len(grids); inv=inv.ravel()
    bid=np.full(len(site),-1,int);bid[site]=inv
    mult=np.random.default_rng(81100+km).multinomial(nb,np.repeat(1/nb,nb),size=nboot)
    w=np.vstack((np.ones(nb),mult))
    records=np.zeros((nboot+1,9,13)); spectra={}
    modes={'160':se,'144':sq[:,:,valid].mean(axis=2),'146':sq[:,:,bands&~np.isin(b['nm'],allzero)].mean(axis=2),
           '162':sq.mean(axis=2),'Nearest':np.mean((X[:,:,bands]-b['nearest_center'][:,None,bands])**2,axis=2)}
    for key in modes:spectra[key]=np.zeros((nboot+1,9))
    for k,idx in enumerate(v):
        weights=w[:,bid[idx]]
        n=weights.sum(axis=1,keepdims=True)
        assert n.min()>0
        records+=np.sqrt((weights@err2[k,idx].reshape(idx.sum(),-1))/n).reshape(nboot+1,9,13)/5
        for key,data in modes.items():
            spectra[key]+=np.sqrt((weights@data[idx])/n)/5
    np.testing.assert_allclose(records[0],rmse)
    np.testing.assert_allclose(spectra['160'][0],fits.spec_RMSE)
    blocks.append([km,nb])
    scenarios=[('All 160','160',mask),('Common 144','144',mask),('Omit ConSSFCNN','160',mask[mask!=ic]),
        ('Common 146','146',mask),('Reconstruction 162','162',mask),('Nearest centre','Nearest',mask),
        ('Common 144 omit ConSSFCNN','144',mask[mask!=ic])]
    for tag,key,ix in scenarios:
        rec,rho,med=summarize(tag,spectra[key],records,ix)
        result.append({'block_km':km,'occupied_blocks':nb,**rec})
        boots[tag+'_'+str(km)+'km']=med[1:]
        if km==1:
            by_trait.append(pd.Series(rho,index=traits,name=tag))
            if tag=='All 160':np.testing.assert_allclose(rho,truth_rank.rho_RMSE,atol=1e-10)
    if km==1:
        for j,name in enumerate(products):
            rec,rho,med=summarize('Without '+name,spectra['160'],records,mask[mask!=j])
            result.append({'block_km':km,'occupied_blocks':nb,**rec})
        met={key:data[0] for key,data in spectra.items()}
        met['winner_fraction_160']=(spectra['160'][1:].argmin(axis=1)[:,None]==mask).mean(axis=0)
pertrait=pd.concat(by_trait,axis=1)
pertrait.index.name='trait'
pertrait['min_RMSE_product']=products[rmse.argmin(axis=0)]
pertrait['max_R2_product']=products[r2.argmax(axis=0)]
pertrait.to_csv(p/'rank_by_trait.csv')
np.savez_compressed(p/'block_resamples.npz',**boots)
summary=pd.DataFrame(result);summary.to_csv(p/'rank_summary.csv',index=False)
print(summary[summary.block_km.eq(1)][['comparison','n_products','best_spec','same_winner','median_rho','lo','hi']].round(4).to_string(index=False))
print('occupied blocks',blocks)
# Additional diagnostics use the same predictions. One over each unique site to
# check possible influence of repeated validation, and one split at a time.
alt=[]
def extra(tag,x,y):
    for grp,ix in [('All',mask),('OmitCon',mask[mask!=ic])]:
        rec,_,_=summarize(tag,x[None],y[None],ix)
        alt.append({'products':grp,**rec})
for k,idx in enumerate(v):
    extra('Split '+str(k+1),np.sqrt(se[idx].mean(0)),np.sqrt(err2[k,idx].mean(0)))
ue2=np.nansum(err2[:,site],axis=0)/v[:,site].sum(axis=0)[:,None,None]
extra('Each site once (mean held-out squared error)',np.sqrt(se[site].mean(0)),np.sqrt(ue2.mean(0)))
for selected in (bands,valid,np.ones(len(bands),dtype=bool)):
    # Different metric used in the spectral weighting experiment. Do not conflate.
    avg=np.mean([np.sqrt(sq[idx][:,:,selected].mean(0)).mean(1) for idx in v],axis=0)
    extra('Mean of band RMSE '+str(sum(selected)),avg,rmse)
    met['mean_band_rmse_'+str(sum(selected))]=avg
extra('Spectral angle',fits.SAM_deg.to_numpy(),rmse)
pd.DataFrame(alt).to_csv(p/'additional_checks.csv',index=False)
prods=pd.DataFrame(met,index=products)
prods.index.name='product'
for key in ['wins_RMSE','wins_R2','SAM_deg','mean_trait_RMSE_rank','median_site_rho']:
    prods[key]=fits[key]
prods['fraction_sse_in_16_bands']=sq[site][:,:,bands&~valid].sum((0,2))/sq[site][:,:,bands].sum((0,2))
prods.to_csv(p/'paired_products.csv')
print(prods[['160','144','wins_RMSE','wins_R2','fraction_sse_in_16_bands']].round(5).to_string())
# Independent cross-check against the original feasibility run.
pilot=p.parent/'feasibility'/'paired_pilot.npz'
if pilot.exists():
    with np.load(pilot,allow_pickle=False) as old:
        for key in ['point_id','interior','validation','spec_rmse','holdout','reference']:
            np.testing.assert_allclose(old[key],a[key],equal_nan=True,rtol=1e-11)
# Check full-sample 5 m and 60 m comparisons and separate aggregation and map analyses.
scale=r/'12_spatial_scale/source_data'
mm=pd.read_csv(scale/'mean_metrics.csv')
mf=pd.read_csv(r/'7_temporal_revision/figures/Fig_5/source_data/map_metrics_60m.csv')
fd=pd.read_csv(scale/'scale_fixed.csv')
va=pd.read_csv(scale/'reference_variance.csv')
comparisons=[]
for name,df,base in [('5 m original',mm[mm.design=='original_5m'],'PlanetScope'),
                     ('60 m refit',mm[mm.design=='refit_60m_full'],'PlanetScope'),
                     ('60 m refit',mm[mm.design=='refit_60m_full'],'EMIT')]:
    wide=df.pivot(index='product',columns='trait',values='RMSE')
    for omit in [False,True]:
        pr=products[products!=con] if omit else products
        imp=100*(1-wide.loc[pr]/wide.loc[base])
        row=[name,base,'OmitCon' if omit else 'All',imp.size,int((imp>0).to_numpy().sum()),float(np.median(imp))]
        print(row)
        comparisons.append(row)
pd.DataFrame(comparisons,columns=['design','baseline','group','total','lower','median_gain_pct']).to_csv(p/'check_scales.csv',index=False)
def wins(df,col,lowest):
    w=df.pivot(index='product',columns='trait',values=col)
    return (w.idxmin() if lowest else w.idxmax()).to_dict()
fs=mm[mm.design=='original_5m']
assert list(wins(fs,'R2',False).values()).count(con)==10
all_map=pd.DataFrame({k:wins(mf,k,k!='R2') for k in ['R2','RMSE','NRMSE_pct']})
print('Full map top',[(col,all_map[col].value_counts().to_dict()) for col in all_map])
all_map.index.name='trait';all_map.to_csv(p/'map_rank_check.csv')
assert len(fd)==130 and round(fd.RMSE_reduction_pct.median(),2)==27.40
assert round(va.within_pct.min(),1)==24.0 and round(va.within_pct.max(),1)==41.6
assert [row[4] for row in comparisons]==[117,104,117,104,18,5]
import rasterio,pyogrio,shapely
info=dict(Python=sys.version.split()[0],NumPy=np.__version__,pandas=pd.__version__,SciPy=scipy.__version__,rasterio=rasterio.__version__,pyogrio=pyogrio.__version__,shapely=shapely.__version__,sample=len(a['point_id']),cropped=int(a['interior'].sum()),paired=int(site.sum()),per_split=v.sum(1).tolist(),blocks=blocks,seed_rule='81100 + block width in km',resamples=nboot)
(p/'analysis_metadata.json').write_text(json.dumps(info,indent=2))
