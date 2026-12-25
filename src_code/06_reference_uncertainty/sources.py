"""Inputs shared by the reference-map diagnostics and the S1 pilot."""
import study_paths as study
from pathlib import Path
import os, sys, json, importlib.util
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[v]='1'
os.environ["GDAL_PAM_ENABLED"]="NO"
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
HERE=study.output_dir('10_reference_uncertainty')
R=HERE.parent
ROOT=R.parent
CLEAN=R/'5_random_modeling_clean'
MAP=ROOT/'2_high_resolution_trait_maps/3_clipped_trait_maps'
REPORT=ROOT/'0_shift_hr_traits_paras/field_model_summary.csv'
TABLE=R/'4_sample_table_clean/sample_table.csv'
spec=importlib.util.spec_from_file_location('base', study.PLSR)
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
T=base.TRAITS
S=['EMIT','Planet']+base.FUSED
NAMES=['Chl a+b','LWC','LDMC','LMA','Lignin','Cellulose','Hemicellulose','Carbon','Nitrogen','Phenolics','Phosphorus','Potassium','Sulfur']
UNITS=['µg cm⁻²','mol m⁻²','% FW','g m⁻²']+['mg g⁻¹']*3+['% DM']+['mg g⁻¹']*5
assert T==['chl_area','LWC_area','LWC','LMA','lignin','cellulose','hemicellulose','%C','nitrogen','phenolics_mg_g','phosphorus','potassium','sulfur']
assert len(S)==11 and len(T)==13
FIG=HERE/'figures/Fig_S18'
QA=HERE/'qa'
P=HERE/'pilot_S1'
A=HERE/'experiment_1'
CACHE=HERE/'cache'
def read_table(spectra=False):
    cols=['point_id','x','y','keep_main','veg60_ok']
    for t in T:cols.extend([f'HR_{t}',f'HR_{t}_sd',f'upscaled_{t}'])
    if spectra:
        for s in S:cols.extend(base.refl_columns(s))
    f=pd.read_csv(TABLE,usecols=cols).set_index('point_id').sort_index()
    assert f.index.is_unique and len(f)==21209
    f=f.loc[f.keep_main.eq(1)&f.veg60_ok.eq(1)].copy()
    assert len(f)==19152 and not f[['x','y']].duplicated().any()
    assert np.isfinite(f.to_numpy()).all()
    return f
def trait_value(a,t):
    return 100.-a if t=='LWC' else a
def split_indices(idx,j):
    df=pd.read_csv(CLEAN/f'splits/split{j}_ids.csv')
    assert df.point_id.is_unique and set(df.point_id)==set(idx)
    tr,te=[np.sort(idx.get_indexer(df.loc[df.set==name,'point_id'])) for name in ('cal','val')]
    assert len(tr)==15321 and len(te)==3831 and not np.intersect1d(tr,te).size
    return tr,te
def fill_subpixels(tab,t):
    """Map all original sites to their 12 x 12 subpixel supports, recheck both archived scales."""
    import rasterio
    with rasterio.open(MAP/f'20220420_{t}_clipped_exclude_vege.tif') as ds:
        assert ds.res==(5.,5.) and ds.crs.to_epsg()==32611 and ds.descriptions==('mean','uncertainty')
        i,j=map(np.asarray,rasterio.transform.rowcol(ds.transform,tab.x.to_numpy(),tab.y.to_numpy()))
        assert i.min()>=0 and j.min()>=0 and i.max()<ds.height and j.max()<ds.width
        ids=(i%12)*12+j%12
        rr=i//12*12
        cc=j//12*12
        assert len(set(zip(rr,cc)))==len(tab)
        inc=np.arange(144)
        ii=rr[:,None]+inc//12
        jj=cc[:,None]+inc%12
        assert ii.max()<ds.height and jj.max()<ds.width
        mu=ds.read(1)[ii,jj].astype(float)
        sd=ds.read(2)[ii,jj].astype(float)
    take=np.arange(len(ids))
    ok=np.isfinite(mu)&(mu>=0)
    assert ok[take,ids].all() and np.all(np.isfinite(sd[take,ids])&(sd[take,ids]>0))
    rawmean=np.sum(np.where(ok,mu,0.),axis=1)/ok.sum(1)
    np.testing.assert_allclose(mu[take,ids],tab[f'HR_{t}'],rtol=2e-7,atol=1e-7)
    np.testing.assert_allclose(sd[take,ids],tab[f'HR_{t}_sd'],rtol=2e-7,atol=1e-7)
    np.testing.assert_allclose(rawmean,tab[f'upscaled_{t}'],rtol=2e-7,atol=1e-7)
    return trait_value(mu,t),sd,ok,ids
