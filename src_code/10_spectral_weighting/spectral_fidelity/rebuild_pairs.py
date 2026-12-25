"""Rebuild the paired data used for S1.11, including independent checks, without refitting models."""
import study_paths as study
import os
os.environ['GDAL_CACHEMAX']='256'
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
os.environ['GDAL_PAM_ENABLED']='NO'
import numpy as np
import pandas as pd
import rasterio as rio
import shapely
import pyogrio
from scipy.stats import rankdata

out = study.output_dir('15_spectral_fidelity/paired_analysis')
root = out.parents[2]
redo = root/'redo_experiments'
geo = redo/'9_spatial_independence'
tile = redo/'6_retrain_fusion_model/data/2_testing_imagery'
ref = tile/'2_test_HR_HSI_resampled.tif'
sample_file = redo/'4_sample_table_clean/sample_table.csv'
bundle = redo/'7_temporal_revision/figures/Fig_S2/source_data/validation_pairs.npz'
shape_file = root/'2_high_resolution_trait_maps/5_extract_training_samples/2_extracted_points_filter.shp'
products = ['DSSFNet','MSHFNet','MSAHFNet','SSFCNN','TFNet','ConSSFCNN','ResTFNet','MSDCNN','SSRNet']
codes = [s.upper() for s in products]
alias = {'MSHFNET':'Fusion3','MSAHFNET':'Fusion5'}
traits = 'chl_area LWC_area LWC LMA lignin cellulose hemicellulose %C nitrogen phenolics_mg_g phosphorus potassium sulfur'.split()
wl = np.arange(400,2401,10)
bands160 = ((wl<1320)|(wl>1440)) & ((wl<1770)|(wl>2040))
bands162 = ((wl<1320)|(wl>1440)) & ((wl<1790)|(wl>2040))
assert (bands160.sum(), bands162.sum()) == (160,162)
loc = pd.read_csv(geo/'locations.csv',index_col='point_id')
main = loc.index[loc.main]
sites = loc.loc[loc.main & loc['2_testing_imagery']].copy()
ids = sites.index
assert ids.is_unique and len(main)==19152
assert not sites[['inside','1_training_imagery','3_validating_imagery','strict']].any().any()
# Point IDs are the original row numbers. Load unrounded coordinates to match the
# original floor operation, important where a point lies on a grid boundary.
meta,_,wkb,_ = pyogrio.raw.read(shape_file)
assert rio.crs.CRS.from_user_input(meta['crs']).to_epsg()==32611
xy = shapely.get_coordinates(shapely.from_wkb(wkb))[ids]
np.testing.assert_allclose(xy,sites[['x','y']],rtol=0,atol=1e-7)
requested = set(ids)
tab = pd.read_csv(sample_file,skiprows=lambda i:i!=0 and i-1 not in requested).set_index('point_id')
np.testing.assert_array_equal(tab.index,ids)
np.testing.assert_allclose(tab[['x','y']],xy,rtol=0,atol=1e-7)
assert tab.keep_main.eq(1).all() and tab.veg60_ok.eq(1).all()
y0 = tab[['HR_'+t for t in traits]].to_numpy()
def ldmc(y):
    y = y.copy()
    y[...,2] = 100-y[...,2]
    return y
truth = ldmc(y0)
def image(s):
    return root/'1_imagery_data/1_fused_imagery'/f'{alias.get(s,s)}_model_fused_imagery.tif'
def inspect(path):
    with rio.open(path) as ds:
        t = ds.transform
        assert ds.crs.to_epsg()==32611 and (t.a,t.e,t.b,t.d)==(5,-5,0,0)
        assert ds.count==201 and list(ds.descriptions)==[f'{n} nm' for n in wl]
        return t,ds.shape
def rc(t,x,y):
    return np.floor((y-t.f)/t.e).astype(int),np.floor((x-t.c)/t.a).astype(int)
def read_rows(file,i,j):
    with rio.open(file) as ds:
        assert i.min()>=0 and j.min()>=0 and i.max()<ds.height and j.max()<ds.width
        a = np.empty((len(i),ds.count))
        for row in np.unique(i):
            k = i==row
            a[k] = ds.read(window=rio.windows.Window(0,int(row),ds.width,1))[:,0,j[k]].T
        return a
ft,fshape = inspect(image(codes[0]))
rt,rshape = inspect(ref)
fi,fj = rc(ft,*xy.T)
assert len(np.unique(np.c_[fi,fj],axis=0))==len(ids)
cx,cy = ft*(fj+.5,fi+.5)
# The reference grid is offset. Four-cell overlap weights equal bilinear weights
# at the fused cell centre for two north-up square grids of equal resolution.
p,q = (cy-rt.f)/rt.e-.5,(cx-rt.c)/rt.a-.5
i,j = np.floor(p).astype(int),np.floor(q).astype(int)
di,dj = p-i,q-j
rows,cols = np.c_[i,i,i+1,i+1],np.c_[j,j+1,j,j+1]
wt = np.c_[(1-di)*(1-dj),(1-di)*dj,di*(1-dj),di*dj]
np.testing.assert_allclose(wt.sum(axis=1),1)
with rio.open(tile/'2_test_Planet_resampled.tif') as ps, rio.open(tile/'2_test_EMIT_resampled.tif') as em:
    assert ps.transform==rt and ps.shape==rshape and em.res[0]/ps.res[0]==12
    size = np.lcm(8,12)
    h,w = np.array(ps.shape)//size*size
interior = (i>=0)&(j>=0)&(i+1<h)&(j+1<w)
all_tile = np.ones(len(ids),dtype=bool)
R4 = read_rows(ref,rows.ravel(),cols.ravel()).reshape(len(ids),4,len(wl))
assert np.isfinite(R4[:,:,bands162]).all() and (R4[:,:,bands162]>0).all()
R = np.einsum('ij,ijk->ik',wt,R4)
R_near = R4[np.arange(len(ids)),wt.argmax(axis=1)]
R_point = read_rows(ref,*rc(rt,*xy.T))
assert np.isfinite(R_point[:,bands162]).all()
# Rebuild the validation IDs as in the Fig. S2 export, then verify all references.
splits = []
for k in range(5):
    df = pd.read_csv(redo/f'5_random_modeling_clean/splits/split{k}_ids.csv')
    assert df.point_id.is_unique and set(df.point_id)==set(main)
    assert set(df['set'])=={'cal','val'}
    splits.append(np.sort(df.loc[df['set']=='val','point_id']))
val = np.array(splits)
with np.load(bundle,allow_pickle=False) as a:
    assert a['sources'][2:].tolist()==codes and a['scales_m'].tolist()==[5,60]
    labels = a['trait_labels'].tolist()
    assert labels==['Chl a+b','LWC','LDMC','LMA','Lignin','Cellulose','Hemicellulose','Carbon','Nitrogen','Phenolics','Phosphorus','Potassium','Sulfur']
    np.testing.assert_array_equal(a['location_code'],np.unique(val,return_inverse=True)[1].reshape(val.shape))
    val_y,val_p = a['reference'][0],a['predicted'][2:]
hold = np.full((5,len(ids),9,13),np.nan)
for k,v in enumerate(val):
    match = np.isin(v,ids)
    pos = ids.get_indexer(v[match])
    np.testing.assert_allclose(val_y[k,match],truth[pos],rtol=0,atol=1e-9)
    hold[k,pos] = val_p[:,k][:,match].transpose(1,0,2)
    assert np.isfinite(hold[k,pos]).all()
seen = np.isfinite(hold[:,:,0,0])
# An alternative with one prediction per site, calibrated only inside the
# fusion training area. This is a separate design from the strict 3478 sites.
checks,fused,transfer = [],[],[]
for s,display in zip(codes,products):
    file = image(s)
    assert inspect(file)==(ft,fshape)
    x = read_rows(file,fi,fj)
    assert np.isfinite(x[:,bands162]).all() and np.all(np.linalg.norm(x[:,bands160],axis=1)>0)
    tabx = tab[[f'{s}_model_{n}_nm' for n in wl[bands160]]].to_numpy()
    max_dx = np.abs(x[:,bands160]-tabx).max()
    assert max_dx<1e-10
    fused.append(x)
    with np.load(geo/f'fits/transfer_main_{s}_0.npz',allow_pickle=False) as a:
        np.testing.assert_array_equal(a['train'],loc.index[loc.main&loc.inside])
        np.testing.assert_array_equal(a['test'],loc.index[loc.main&~loc.inside])
        assert not np.intersect1d(a['train'],ids).size
        index = pd.Index(a['test']).get_indexer(ids)
        assert index.min()>=0 and a['pred'].shape[0]==1
        np.testing.assert_allclose(y0,a['truth'][index],atol=1e-9,rtol=0)
        beta = a['betas'][0]
        model_p = a['pred'][0,index]
        max_dp = np.abs(tabx@beta[:,:160].T+beta[:,160]-model_p).max()
        assert max_dp<1e-8 and np.isfinite(model_p).all()
        transfer.append(ldmc(model_p))
        checks.append(dict(product=display,file=file.name,max_input_gap=max_dx,max_replay_gap=max_dp,
                           calibration=len(a['train']),overlap_with_test_tile=0,
                           zero_bands_nm=', '.join(map(str,wl[bands160&(x[interior]==0).all(axis=0)]))))
X = np.stack(fused,axis=1)
transfer = np.stack(transfer,axis=1)
zeros = (X[interior]==0).all(axis=0).any(axis=0)&bands160
common = bands160&~zeros
assert common.sum()>0 and np.isfinite(truth).all()
print('Tile, interior, unique random validations, split counts',len(ids),interior.sum(),
      (seen.any(axis=0)&interior).sum(),seen[:,interior].sum(axis=1))
print('Common band exclusions',wl[zeros])

def corr(x,y):
    """Column-wise Pearson correlation along the first axis, allowing broadcasting."""
    xc,yc = x-x.mean(axis=0),y-y.mean(axis=0)
    den = np.sqrt(np.sum(xc*xc,axis=0)*np.sum(yc*yc,axis=0))
    assert np.all(den>0)
    return np.sum(xc*yc,axis=0)/den
def spearman(x,y):
    return corr(rankdata(x,axis=0),rankdata(y,axis=0))
def scores(yhat,idx,sq,angle):
    y = truth[idx,None,:]
    err = yhat-y
    rmse = np.sqrt(np.mean(err**2,axis=0))
    r2 = corr(yhat,y)**2
    spectral = np.sqrt(sq[idx].mean(axis=0))
    sam = angle[idx].mean(axis=0)
    # Within-product diagnostic, pairing both errors at individual sites.
    local = spearman(np.sqrt(sq[idx])[:,:,None],np.abs(err))
    return spectral,sam,rmse,r2,local

rows_summary,rows_pair,rows_fold,rows_rank,rows_sens = [],[],[],[],[]
cases = [
    ('PLSR160',interior,R,bands160),
    ('CommonNonzero',interior,R,common),
    ('Fusion162',interior,R,bands162),
    ('Excl14',interior,R,bands160&~(zeros&~np.isin(wl,[1150,1240]))),
    ('NearestCentre',interior,R_near,bands160),
    ('NearestPoint',interior,R_point,bands160),
    ('WholeTile',all_tile,R,bands160),
]
for scenario,keep,r,mask in cases:
    xx,rr = X[:,:,mask],r[:,None,mask]
    se = np.mean((xx-rr)**2,axis=2)
    cos = (xx*rr).sum(axis=2)/(np.linalg.norm(xx,axis=2)*np.linalg.norm(rr,axis=2))
    angles = np.rad2deg(np.arccos(cos.clip(-1.,1.)))
    assert np.isfinite(se).all() and np.isfinite(angles).all()
    if scenario=='PLSR160':
        site_rmse,site_sam = np.sqrt(se),angles
    for design in ['Random','Transfer']:
        if design=='Random':
            folds = [(k,keep&seen[k],hold[k]) for k in range(len(seen))]
        else:
            folds = [(0,keep,transfer)]
        unique = np.logical_or.reduce([idx for _,idx,_ in folds])
        base = dict(design=design,scenario=scenario,bands=int(mask.sum()),unique_sites=int(unique.sum()),
                    predictions_per_product_trait=int(sum(idx.sum() for _,idx,_ in folds)))
        metrics = []
        for k,idx,phat in folds:
            s = scores(phat[idx],idx,se,angles)
            metrics.append(s)
            if scenario=='PLSR160':
                for a,product in enumerate(products):
                    for b,trait in enumerate(labels):
                        rows_fold.append(dict(design=design,split=k,sites=int(idx.sum()),product=product,trait=trait,
                                              spec_RMSE=s[0][a],SAM_deg=s[1][a],trait_RMSE=s[2][a,b],
                                              trait_R2=s[3][a,b],site_rho=s[4][a,b]))
        spec,sam,rmse,r2,local = [np.mean(s,axis=0) for s in zip(*metrics)]
        sr,ar = rankdata(spec),rankdata(sam)
        tr,rrank = rankdata(rmse,axis=0),rankdata(-r2,axis=0)
        for a,product in enumerate(products):
            rows_summary.append(dict(**base,product=product,spec_RMSE=spec[a],spec_rank=sr[a],
                                     SAM_deg=sam[a],SAM_rank=ar[a],wins_RMSE=int((tr[a]==1).sum()),
                                     wins_R2=int((rrank[a]==1).sum()),mean_trait_RMSE_rank=tr[a].mean(),
                                     mean_trait_R2_rank=rrank[a].mean(),median_site_rho=np.median(local[a])))
            for b,trait in enumerate(labels):
                rows_pair.append(dict(**base,product=product,trait=trait,spec_RMSE=spec[a],SAM_deg=sam[a],
                                      trait_RMSE=rmse[a,b],trait_R2=r2[a,b],trait_RMSE_rank=tr[a,b],
                                      trait_R2_rank=rrank[a,b],site_rho=local[a,b]))
        for group,use in [('All',np.ones(len(products),bool)),('OmitCon',np.array(products)!='ConSSFCNN')]:
            spectral = spec[use,None]
            rho = spearman(spectral,rmse[use])
            rho2 = spearman(spectral,-r2[use])
            rho_sam = spearman(sam[use,None],rmse[use])
            best = np.array(products)[use][np.argmin(spectral)]
            best_angle = np.array(products)[use][np.argmin(sam[use])]
            winners = np.array(products)[use][np.argmin(rmse[use],axis=0)]
            winners2 = np.array(products)[use][np.argmax(r2[use],axis=0)]
            rows_sens.append(dict(**base,group=group,n_products=int(use.sum()),best_spec=best,
                                  best_SAM=best_angle,same_winner_RMSE=int((winners==best).sum()),
                                  same_winner_R2=int((winners2==best).sum()),median_rho_RMSE=np.median(rho),
                                  median_rho_R2=np.median(rho2),median_rho_SAM=np.median(rho_sam),
                                  median_site_rho=np.median(local[use])))
            for b,trait in enumerate(labels):
                rows_rank.append(dict(**base,group=group,trait=trait,best_spec=best,best_SAM=best_angle,
                                      best_trait_RMSE=winners[b],best_trait_R2=winners2[b],
                                      rho_RMSE=rho[b],rho_R2=rho2[b],rho_SAM=rho_sam[b]))
summary,pair,fold,rank,sens = map(pd.DataFrame,(rows_summary,rows_pair,rows_fold,rows_rank,rows_sens))
focus = summary.query("scenario=='PLSR160'").sort_values(['design','spec_rank'])
print(focus[['design','product','spec_RMSE','spec_rank','SAM_deg','SAM_rank','wins_RMSE','wins_R2','median_site_rho']].round(4).to_string(index=False))
print(sens.loc[sens.group.eq("All")|sens.scenario.eq("PLSR160"),['scenario','design','group','best_spec','best_SAM','same_winner_RMSE','same_winner_R2','median_rho_RMSE','median_rho_R2','median_site_rho']].round(3).to_string(index=False))
print(summary.query("scenario=='CommonNonzero' and product=='ConSSFCNN'")[['design','spec_rank','SAM_rank']].to_string(index=False))

# Double-check the primary validation bundle against the original holdout rows.
# Validate IDs and per-split reference values, including the LWC to LDMC change.
for a,code in enumerate(codes):
    gap = 0.
    for b,t in enumerate(traits):
        for k,v in enumerate(val):
            raw = pd.read_csv(redo/f'5_random_modeling_clean/{code}/{t}_split{k}_df.csv',
                              usecols=['point_id',t,'mean']).sort_values('point_id')
            np.testing.assert_array_equal(raw.point_id.to_numpy(),v)
            both = raw[[t,'mean']].to_numpy()
            if t=='LWC':
                both = 100-both
            reference = np.c_[val_y[k,:,b],val_p[a,k,:,b]]
            np.testing.assert_allclose(both,reference,atol=1e-9,rtol=0)
            gap = max(gap,np.abs(both-reference).max())
    checks[a]['max_holdout_gap'] = gap
full_r2 = np.mean([corr(val_p[:,k].transpose(1,0,2),val_y[k,:,None,:])**2 for k in range(5)],axis=0)
print('Full-domain R2 winners, used only for checking the source files',dict(zip(products,(rankdata(-full_r2,axis=0)==1).sum(axis=1).tolist())))
for design in ['Random','Transfer']:
    frame = focus[focus.design==design]
    assert len(frame)==9 and frame.wins_RMSE.sum()==13 and frame.wins_R2.sum()==13
assert not pair.isna().any().any() and len(pair)==len(cases)*2*9*13
assert len(fold)==(len(seen)+1)*9*13 and not fold.isna().any().any()
summary_checks = pd.DataFrame(checks)
site_table = pd.DataFrame({'point_id':ids,'in_interior':interior,'fused_row':fi,'fused_col':fj,
                           'ref_row_top':i,'ref_col_left':j,'ref_frac_y':di,'ref_frac_x':dj,
                           'n_random_holdouts':seen.sum(axis=0)})
for k in range(len(seen)):
    site_table[f'held_out_{k}'] = seen[k]
out.mkdir(exist_ok=True,parents=True)
site_table.to_csv(out/'sites.csv',index=False)
# The lightweight cache keeps product, location and trait indices explicit.
# Holdout rows unavailable for a split are NaN, never in-sample predictions.
np.savez_compressed(out/'paired_inputs.npz',xy=xy,point_id=ids.to_numpy(),products=products,traits=labels,
                    interior=interior,validation=seen,wl_nm=wl[bands160],allzero_nm=wl[zeros],
                    spec_rmse=site_rmse,sam_deg=site_sam,reference=truth,holdout=hold,transfer=transfer)

# Keep distinct spectral summaries and the raw fold indices for independent QA.
for name,frame in {'products':summary,'product_traits':pair,'splits':fold,'ranks':rank,'checks':summary_checks,'designs':sens}.items():
    frame.to_csv(out/(name+'.csv'),index=False)
keep_index=seen.any(0)&interior
assert keep_index.sum()==968 and (seen&interior).sum()==1466 and len(ids)==1525
np.testing.assert_array_equal((X[keep_index][:,codes.index('CONSSFCNN')]==0).all(axis=0)&bands160,zeros)
assert not ((X[keep_index][:,np.array(codes)!='CONSSFCNN']==0).all(axis=0)&bands160).any()
np.savez_compressed(out/'spectral_inputs.npz',point_id=ids.to_numpy(),nm=wl[bands162],
                    product_spectra=X[:,:,bands162],aligned=R[:,bands162],
                    nearest_center=R_near[:,bands162],nearest_point=R_point[:,bands162])
print('Saved product and split summaries. The separate Transfer output is for internal comparison only.')
