"""Check regional within-cell agreement and map-level sensitivity to reference range.

Reads the existing map products
and Fig. 5 source tables. Outputs two CSVs under tables/map_checks. No model fitting.
"""
import study_paths as study
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import rasterio as rio
from rasterio.windows import Window

TRAITS = ['Chla+b','LWC','LDMC','LMA','Lignin','Cellulose','Hemicellulose',
          'Carbon','Nitrogen','Phenolics','Phosphorus','Potassium','Sulfur']
FIELDS = ['chl_area','LWC_area','LWC','LMA','lignin','cellulose','hemicellulose',
          '%C','nitrogen','phenolics_mg_g','phosphorus','potassium','sulfur']
SOURCES = ['Planet','DSSFNET','MSHFNET','MSAHFNET','SSFCNN','TFNET','CONSSFCNN',
           'RESTFNET','MSDCNN','SSRNET']
HERE = study.output_dir('7_temporal_revision')

def normalize(a):
    a -= a.mean(axis=1,keepdims=True)
    den = np.sqrt(np.einsum('ij,ij->i',a,a))
    assert (den>0).all() and np.isfinite(den).all()
    a /= den[:,None]
    return a

def raster_cells(path, grid, rows, cols):
    # Use the 12 by 12 subpixel centers within each native EMIT cell.
    with rio.open(path) as ds:
        assert ds.crs.to_epsg()==32611 and ds.res==(5,5)
        tr = ds.transform
        assert tr.b==tr.d==0.0
        nr,nc = 5400,3720
        arr = ds.read(1, window=Window(0,0,nc,nr))
        ir = np.floor((grid[5]-tr.f+5*(np.arange(nr)+.5))/60).astype(int)
        ic = np.floor((tr.c-grid[2]+5*(np.arange(nc)+.5))/60).astype(int)
        top = np.searchsorted(ir,rows)
        left = np.searchsorted(ic,cols)
        assert np.all((ir[top]==rows)&(ir[top+11]==rows))
        assert np.all((ic[left]==cols)&(ic[left+11]==cols))
        sub = arr[top[:,None,None]+np.arange(12)[None,:,None],
                  left[:,None,None]+np.arange(12)[None,None,:]]
        return sub.reshape(len(rows),144).astype(np.float64)

def run(root, out):
    out.mkdir(parents=True,exist_ok=True)
    rev = root / 'redo_experiments/7_temporal_revision'
    refs = root / '2_high_resolution_trait_maps/3_clipped_trait_maps'
    within, ranges = [], []
    for trait, field in zip(TRAITS,FIELDS):
        with np.load(rev / f'figures/Fig_5/source_data/pairs_{trait}.npz') as data:
            v = data['values'].astype(float)
            names = data['columns']
            keep = data['subpixels']==144
            rows,cols = data['em_row'][keep],data['em_col'][keep]
            grid = data['transform']
            assert names[0]=='SHIFT' and names[2]=='PlanetScope' and len(names)==12
        ref = v[:,0]
        low,high = np.quantile(ref,[.005,.995])
        # The central 99% is a diagnostic subset only. It is not the paper's training filter.
        for desc,ix in [('full',np.ones(len(ref),dtype=bool)),
                        ('central_99pct_by_trait',(ref>=low)&(ref<=high))]:
            y = ref[ix]
            for k,name in enumerate(names[1:],1):
                x = v[ix,k]
                rmse = np.sqrt(np.mean((x-y)**2))
                ranges.append(dict(trait=trait,product=name,subset=desc,n=len(y),
                                   min_ref=y.min(),median_ref=np.median(y),max_ref=y.max(),
                                   R2=np.corrcoef(x,y)[0,1]**2,RMSE=rmse,
                                   NRMSE_pct=100*rmse/np.ptp(y)))
        y = raster_cells(refs/f'20220420_{field}_clipped_exclude_vege.tif',grid,rows,cols)
        if trait=='LDMC':
            y = 100-y
        assert (y>0).all()
        np.testing.assert_allclose(y.mean(1),ref[keep],rtol=2e-6,atol=1e-5)
        yrange = np.ptp(y,axis=1)
        normalize(y)
        for ix,src in enumerate(SOURCES,2):
            x = raster_cells(rev/f'maps/Fig_S3/{src}/{trait}.tif',grid,rows,cols)
            np.testing.assert_allclose(x.mean(1),v[keep,ix],rtol=2e-6,atol=1e-5)
            narrower = np.ptp(x,axis=1)<yrange
            r = np.einsum('ij,ij->i',y,normalize(x))
            del x
            if src=='Planet':
                baseline = r
            within.append(dict(trait=trait,product=names[ix],n=len(r),
                               median_r=np.median(r),median_planet_r=np.median(baseline),
                               negative_pct=100*np.mean(r<0),le_minus_0_5_pct=100*np.mean(r<=-.5),
                               narrower_range_pct=100*narrower.mean(),
                               median_paired_delta_r=np.median(r-baseline),
                               pct_r_gt_planet=100*np.mean(r>baseline)))
        del y
        print(trait,len(rows),flush=True)
    a = pd.DataFrame(within)
    b = pd.DataFrame(ranges)
    check = root / 'redo_experiments/10_reference_uncertainty/spatial_maps/results/regional_sign.csv'
    if check.is_file():
        old = pd.read_csv(check)
        old = old[old.scenario=='Original'].set_index('trait')
        c = a[a['product']=='ConSSFCNN'].set_index('trait')
        np.testing.assert_allclose(c['median_r'],old.loc[c.index,'median_cell_mean_r'],atol=1e-4)
        np.testing.assert_array_equal(c['n'],old.loc[c.index,'n'])
    q = a[a['product']!='PlanetScope']
    print('Positive paired medians',sum(q.median_paired_delta_r>0),'of',len(q))
    print('Higher separate medians',sum(q.median_r>q.median_planet_r),'of',len(q))
    print('Median paired difference',q.median_paired_delta_r.median())
    a.to_csv(out/'within_pixel_agreement.csv',index=False)
    b.to_csv(out/'full_map_ranges.csv',index=False)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=HERE.parents[1])
    parser.add_argument('--out', type=Path, default=HERE/'tables/map_checks')
    args=parser.parse_args()
    run(args.root, args.out)
