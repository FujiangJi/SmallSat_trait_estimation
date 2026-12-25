"""Geographic exclusion diagnostics for the frozen 5 m products. No change to old fits."""
import study_paths as study
import os, sys
from pathlib import Path
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[v]='1'
sys.dont_write_bytecode=True
P=study.output_dir('9_spatial_independence')
R=P.parent
sys.path.insert(0,str(study.MODELING))
import audit_pls as engine
import numpy as np, pandas as pd, geopandas as gpd, rasterio
from shapely.geometry import box
from shapely.ops import unary_union
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from joblib import Parallel, delayed
FITS=P/'fits'
engine.D=FITS
S=engine.S
T=engine.T
DISPLAY=['Chl a+b','LWC','LDMC','LMA','Lignin','Cellulose','Hemicellulose',
         'Carbon','Nitrogen','Phenolics','Phosphorus','Potassium','Sulfur']
LABEL=['EMIT','PlanetScope','DSSFNet','MSHFNet','MSAHFNet','SSFCNN','TFNet',
       'ConSSFCNN','ResTFNet','MSDCNN','SSRNet']
assert S==['EMIT','Planet','DSSFNET','MSHFNET','MSAHFNET','SSFCNN','TFNET','CONSSFCNN','RESTFNET','MSDCNN','SSRNET']
assert T==['chl_area','LWC_area','LWC','LMA','lignin','cellulose','hemicellulose','%C','nitrogen','phenolics_mg_g','phosphorus','potassium','sulfur']
GAP=1000.
def table():
    cols=['point_id','x','y','keep_main','veg60_ok','in_fusion_train_area','hls_mean_abs_z',
          'refl_ok','veg5_ok','trait_ok','HR_LWC','upscaled_LWC','HR_%C','upscaled_%C']
    for s in S:
        cols.extend(engine.m.refl_columns(s)+[engine.m.ref_column(s,t) for t in T])
    t=pd.read_csv(R/'4_sample_table_clean/sample_table.csv',usecols=list(set(cols))).set_index('point_id').sort_index()
    assert np.array_equal(t.index,np.arange(len(t))) and not t[['x','y']].duplicated().any()
    return t

def geography(t):
    a=t[['x','y','hls_mean_abs_z']].copy()
    a['main']=t.keep_main.eq(1)&t.veg60_ok.eq(1)
    a['no_trim']=t.refl_ok.eq(1)&t.veg5_ok.eq(1)&t.trait_ok.eq(1)&t.veg60_ok.eq(1)&t[
        ['HR_LWC','upscaled_LWC','HR_%C','upscaled_%C']].le(100).all(axis=1)
    assert a.main.sum()==19152 and a.no_trim.sum()==20335 and not (a.main&~a.no_trim).any()
    pts=gpd.GeoSeries(gpd.points_from_xy(t.x,t.y),crs=32611,index=t.index)
    train=unary_union(gpd.read_file(R.parent/'1_imagery_data/shp/2_whole_training_shp.shp').to_crs(32611).geometry)
    a['inside']=pts.intersects(train)
    assert (a.inside[a.main]==t.in_fusion_train_area[a.main].astype(bool)).all()
    tiles=[train]
    logs=[]
    for d in sorted((R/'6_retrain_fusion_model/data').glob('*imagery')):
        sub=[]
        for f in sorted(d.glob('*.tif')):
            with rasterio.open(f) as ds:
                assert ds.crs.to_epsg()==32611
                b=ds.bounds
            sub.append(box(*b))
            logs.append(dict(directory=d.name,tile=f.name,epsg=32611,**b._asdict()))
        assert len(sub)==3
        tile=unary_union(sub)
        a[d.name]=pts.intersects(tile)
        tiles.append(tile)
    assert len(tiles)==4 and (a.inside[a.main]==a['1_training_imagery'][a.main]).all()
    pd.DataFrame(logs).to_csv(P/'bounds.csv',index=False)
    a['distance_m']=pts.distance(unary_union(tiles))
    a['strict']=a.distance_m>GAP
    assert (a.main&a.strict).sum()==3478 and (a.main&a.inside).sum()==9742
    return a

def designs(a):
    xy=a[['x','y']].to_numpy()
    plans={}; info=[]
    # Regions are defined only by coordinates. Assign extra, untrimmed sites to the same centers.
    centers=KMeans(n_clusters=5,n_init=20,random_state=0).fit(xy[a.main&a.strict])
    a['region']=-1
    z=a.no_trim&a.strict
    a.loc[z,'region']=centers.predict(xy[z])
    def add(tag,k,tr,te):
        dmin=cKDTree(xy[tr]).query(xy[te])[0].min()
        assert not np.intersect1d(tr,te).size and dmin>0
        if tag.startswith('spatial'):
            assert dmin>GAP and a.strict.iloc[np.r_[tr,te]].all()
        inn=engine.folds(tr,k)
        draws=engine.draws(tr)
        for x,y in inn:
            assert np.array_equal(np.sort(np.r_[x,y]),tr)
        for draw in draws:
            assert np.isin(draw,tr).all() and len(draw)==len(tr)-int(np.ceil(.30*len(tr)))
        plans[tag,k]=(tr,te,inn,draws)
        info.append(dict(design=tag,fold=k,calibration=len(tr),per_fit=len(draws[0]),
                         validation=len(te),min_cal_to_val_m=dmin,
                         cal_inside=a.inside.iloc[tr].sum(),val_inside=a.inside.iloc[te].sum(),
                         min_val_to_tiles_m=a.distance_m.iloc[te].min()))
    for flag in ['main','no_trim']:
        use=a[flag].to_numpy()
        inside=a.inside.to_numpy()
        tr,te=np.flatnonzero(use&inside),np.flatnonzero(use&~inside)
        add('transfer_'+flag,0,tr,te)
        strict=np.flatnonzero(use&a.strict)
        held=[]
        for k in range(5):
            test=np.flatnonzero(use&(a.region==k))
            keep=cKDTree(xy[test]).query(xy[strict])[0]>GAP
            train=strict[keep]
            add('spatial_'+flag,k,train,test)
            held.extend(test)
        assert np.array_equal(sorted(held),strict)
    # A matched random control. Permute the site IDs once, so that exclusions,
    # split sizes and the number of times a site can be held out are preserved.
    u=np.flatnonzero(a.main&a.strict)
    perm=np.arange(len(a))
    perm[u]=np.random.default_rng(41702).permutation(u)
    a['random_fold']=-1
    for k in range(5):
        tr,te,_,_=plans['spatial_main',k]
        add('matched_random',k,np.sort(perm[tr]),np.sort(perm[te]))
        a.loc[perm[te],'random_fold']=k
    assert (a.random_fold.iloc[u]>=0).all()
    pd.DataFrame(info).to_csv(P/'split_audit.csv',index=False)
    a.to_csv(P/'locations.csv')
    return plans
def fit():
    FITS.mkdir(exist_ok=True)
    t=table()
    a=geography(t)
    plans=designs(a)
    print(pd.read_csv(P/'split_audit.csv').to_string(index=False),flush=True)
    Z={s:engine.source_array(t,s) for s in S}
    for s,z in Z.items():
        assert np.isfinite(z[a.no_trim]).all()
    # A single worker process with independent fits and single-threaded BLAS.
    jobs=[delayed(engine.run)(Z[s],s,tag,k,parts) for (tag,k),parts in plans.items() for s in S]
    done=Parallel(n_jobs=int(os.getenv('SPATIAL_JOBS','9')),backend='threading',verbose=5,batch_size=1)(jobs)
    print('Fitted or verified',len(done),'source/split combinations.',flush=True)
if __name__=='__main__':
    fit()
