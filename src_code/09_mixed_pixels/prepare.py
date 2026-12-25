"""Reconstruct the manually paired sample using the original GIS layers and image grids.
This is separate from the fractional-cover screen for the main study.
"""
import study_paths as study
from shared import *
import pyproj
os.environ["PROJ_DATA"]=pyproj.datadir.get_data_dir()
import pyogrio.raw as raw
import shapely, rasterio as rio, sklearn
from rasterio.windows import Window
from concurrent.futures import ThreadPoolExecutor
MAPPER=runpy.run_path(str(study.MAPPING/'apply_fig_s3_models.py'))
file_for=MAPPER['image_path']
D=BASE/'2_high_resolution_trait_maps'
GIS=D/'5_extract_training_samples/0_sparse_vagetated_area'
assert MAPPER['SOURCES']==SOURCE and MAPPER['TRAITS']==TRAITS
def geo(name):
    meta,_,geom,attr=raw.read(GIS/(name+'.shp'))
    assert meta['crs']=='EPSG:32611'
    return shapely.from_wkb(geom),dict(zip(meta['fields'],attr))
def match_raw(grid,width):
    cells,att=geo('2_selected_EMIT_points')
    pts,ph=geo('2_selected_HR_points')
    assert len(cells)==len(pts)==368 and set(att['mixed'])=={'yes'}
    assert np.allclose(shapely.area(cells),3600)
    point,cell=shapely.STRtree(cells).query(pts,predicate='within')
    assert len(point)==len(set(point))==len(set(cell))==368
    j=point[np.argsort(cell)]
    x,y=shapely.get_coordinates(shapely.centroid(cells)).T
    a,b=shapely.get_coordinates(pts[j]).T
    row,col=coords(grid,x,y)
    r,c=coords(grid,a,b)
    assert np.array_equal(row,r) and np.array_equal(col,c)
    frame=pd.DataFrame(dict(emit_cell=row*width+col,emit_row=row,emit_col=col,
        gis_poly_row=np.arange(len(cells)),gis_point_row=j,gis_point_label=ph['id'][j],
        polygon_x=x,polygon_y=y,emit_x=grid.c+60*(col+.5),emit_y=grid.f-60*(row+.5),hr_x=a,hr_y=b))
    assert frame.emit_cell.is_unique
    return frame.sort_values('emit_cell').reset_index(drop=True)
def prepare_sources():
    with rio.open(file_for('EMIT')) as ds:
        grid=ds.transform
        width=ds.width
        assert ds.crs.to_epsg()==32611
    sites=match_raw(grid,width)
    row=sites.emit_row.values
    col=sites.emit_col.values
    x=sites.hr_x.values
    y=sites.hr_y.values
    with rio.open(file_for('Planet')) as ps:
        assert ps.crs.to_epsg()==32611
        t=ps.transform
        r,c=coords(t,x,y)
        rr,cc=region(t,grid,row,col)
        red,nir=ps.read([6,8]).astype('float64')
    assert ((rr==r[:,None])&(cc==c[:,None])).sum()==len(sites)
    red=red[rr,cc]; nir=nir[rr,cc]
    assert (nir+red>0).all() and np.isfinite(nir+red).all()
    vals=(nir-red)/(nir+red)
    which=np.argmax((rr==r[:,None])&(cc==c[:,None]),axis=1)
    focal=vals[np.arange(len(x)),which]
    base=np.median(vals,axis=1)
    leave=np.median(vals[np.arange(144)[None,:]!=which[:,None]].reshape(-1,143),axis=1)
    sites['ps_row']=r
    sites['ps_col']=c
    sites['ndvi_selected']=focal
    sites['ndvi_cell_median']=base
    sites['ndvi_diff']=focal-base
    sites['ndvi_other143_median']=leave
    sites['ndvi_percentile']=100*((vals<focal[:,None]).sum(1)+.5*(vals==focal[:,None]).sum(1))/144
    sites['above_cell_median']=focal>base
    # The archived 5 m point response is from the original (unmasked) trait map.
    pts=[]
    sub=[]
    sd5=[]
    sd_sub=[]
    rt=None
    for tr in TRAITS:
        with rio.open(D/f'3_clipped_trait_maps/20220420_{tr}_clipped.tif') as ds:
            assert ds.crs.to_epsg()==32611
            if rt is None:
                rt=ds.transform
                rf,cf=coords(rt,x,y)
                rr0,cc0=region(rt,grid,row,col)
            assert ds.transform==rt
            z=ds.read(1)[rf,cf]
            s=ds.read(2)[rf,cf]
        pts.append(z)
        sd5.append(s)
        with rio.open(D/f'3_clipped_trait_maps/20220420_{tr}_clipped_exclude_vege.tif') as ds:
            assert ds.transform==rt and ds.crs.to_epsg()==32611
            sub.append(ds.read(1)[rr0,cc0])
            sd_sub.append(ds.read(2)[rr0,cc0])
    sites['ref_row']=rf
    sites['ref_col']=cf
    assert ((rr0==rf[:,None])&(cc0==cf[:,None])).sum()==len(sites)
    raw5=np.stack(pts,axis=1).astype(float)
    valid5=np.isfinite(raw5)&(raw5>=0)
    valid5[:,2] &= raw5[:,2]<=100
    keep=valid5.all(1)
    assert keep.sum()==367 and np.where(~valid5)[1].tolist()==[TRAITS.index('phenolics_mg_g')]
    sites['retained']=keep
    sites['reason']=np.where(keep,'retained','negative 5 m phenolics')
    sites['phenolics_raw']=raw5[:,TRAITS.index('phenolics_mg_g')]
    # Common vegetated reference support within each native EMIT footprint as in the spatial-scale analysis.
    y5=raw5.copy()
    y5[:,2]=100-y5[:,2]
    ysub=np.stack(sub,axis=-1).astype(float)
    pos=np.isfinite(ysub).all(2) & (ysub>=0).all(2)
    ysub[:,:,2]=100-ysub[:,:,2]
    positive=np.isfinite(ysub)&(ysub>0)
    pos &= positive.all(2)
    n=pos.sum(1)
    assert (n[keep]>0).all()
    sites['n_ref_60m']=n
    y60=np.where(pos[:,:,None],ysub,0.).sum(1)/n[:,None]
    assert np.isfinite(y60[keep]).all() and np.isfinite(y5[keep]).all()
    sites.to_csv(DATA/'gis_audit_368.csv',index=False)
    print('Visual pairs',len(sites),'retained',keep.sum(),'excluded',sites.loc[~keep,['emit_cell','phenolics_raw']].to_dict('records'),flush=True)
    print('5 m NDVI above cell median',int((focal[keep]>base[keep]).sum()),'medians',np.median(focal[keep]),np.median(base[keep]),np.median(focal[keep]-base[keep]),'60 m reference count range',n[keep].min(),n[keep].max(),flush=True)
    v=sites[keep].reset_index(drop=True)
    v.to_csv(DATA/'paired_sites_367.csv',index=False)
    # Compare point observations against the archives, keyed by EMIT grid cell, never by row or GIS label.
    check=np.isfinite(np.stack(sd5,axis=1)[keep]).all()
    np.savez_compressed(DATA/'reference_support.npz',ids=v.emit_cell.values,ndvi=vals[keep],selected=which[keep],
        ysub=ysub[keep],sdsub=np.stack(sd_sub,axis=-1)[keep],valid=pos[keep],
        sd5=np.stack(sd5,axis=1)[keep],subrow=rr0[keep],subcol=cc0[keep])
    print('5 m reference SD complete',check,'5 m grid row differences at identical geographic coordinates',np.sum(r[keep]!=rf[keep]),flush=True)
    return v,y5[keep],y60[keep],grid,t

def build():
    v,y5,y60,grid,t=prepare_sources()
    def extract(s):
        nm=CLEAN['refl_columns'](s)
        with rio.open(file_for(s)) as ds:
            assert ds.crs.to_epsg()==32611
            if s=='EMIT':
                assert ds.transform==grid
                row,col=v.emit_row.to_numpy(),v.emit_col.to_numpy()
            else:
                assert ds.transform==t
                row,col=v.ps_row.to_numpy(),v.ps_col.to_numpy()
            waves=CLEAN['PLANET_WVL'] if s=='Planet' else [int(bb.split()[0]) for bb in ds.descriptions]
            idx=[waves.index(int(q.split('_')[-2])) for q in nm]
            assert len(idx)==len(set(idx))==(8 if s=='Planet' else 160)
            data=np.empty((len(v),len(idx)), dtype=float)
            for i in np.unique(row):
                take=np.flatnonzero(row==i)
                lo=int(col[take].min())
                hi=int(col[take].max())
                line=ds.read(window=Window(lo,int(i),hi-lo+1,1))[:,0,:]
                data[take]=line[:,col[take]-lo].T[:,idx]
        assert np.isfinite(data).all() and (data!=0).any(1).all()
        print(s,'verified',data.shape,flush=True)
        return data,dict(source=s,n=len(data),bands=len(idx))
    with ThreadPoolExecutor(max_workers=3) as pool:
        results=list(pool.map(extract,SOURCE))
    pd.DataFrame([q[1] for q in results]).to_csv(QA/'verified_inputs.csv',index=False)
    X={s:q[0] for s,q in zip(SOURCE,results)}
    out=pd.DataFrame({'emit_cell':v.emit_cell})
    for j,k in enumerate(TRAITS):
        out['ref5_'+LABEL[k]]=y5[:,j]
        out['ref60_'+LABEL[k]]=y60[:,j]
    out.to_csv(DATA/'paired_reference_values.csv',index=False)
    ids=v.emit_cell.to_numpy()
    np.savez_compressed(DATA/'modelling_data.npz',ids=ids,y5=y5,y60=y60,**X)
    tab=pd.DataFrame({'emit_cell':ids})
    masks=[]
    for split in SEEDS:
        cal,val=make_split(len(ids),split)
        assert (len(cal),len(val))==(293,74) and not np.intersect1d(cal,val).size
        role=np.full(len(ids),'cal',dtype='<U3')
        role[val]='val'
        tab[f'split_{split}']=role
        folds=np.full(len(ids),-1,int)
        for fi,(_,test) in enumerate(KFold(5,shuffle=True,random_state=split).split(cal)):
            folds[cal[test]]=fi
        assert np.array_equal(np.flatnonzero(folds<0),val)
        tab[f'inner_fold_{split}']=folds
        idx=[train_test_split(cal,test_size=.3,random_state=m)[0] for m in range(N_REP)]
        assert not np.isin(idx,val).any() and np.asarray(idx).shape==(20,205)
        masks.append(ids[np.array(idx)])
    tab['n_validations']=(tab[[f'split_{s}' for s in SEEDS]]=='val').sum(axis=1)
    tab.to_csv(DATA/'shared_splits.csv',index=False)
    np.savez_compressed(DATA/'resampled_calibration_ids.npz',ids=masks)
    store_json(QA/'design.json',dict(pairs=367,unfiltered_pairs=368,crs='EPSG:32611',
        native_EMIT_grid=list(grid)[:6],selected_point_reflectance_grid=list(t)[:6],
        unique_validation_locations=int((tab.n_validations>0).sum()),source_order=SOURCE,
        traits=LABEL,hyperspectral_bands=CLEAN['KEEP_WVL'].tolist(),planet_bands=CLEAN['PLANET_WVL'],
        split_seeds=list(SEEDS),calibration=293,validation=74,folds=5,repetitions=N_REP,
        subsample_seeds=list(range(20)),subsample_n=205,version=dict(python=sys.version.split()[0],
        numpy=np.__version__,pandas=pd.__version__,rasterio=rio.__version__,sklearn=sklearn.__version__)))
    print('All inputs validated.',len(ids),'paired sites,',int((tab.n_validations>0).sum()),'distinct sites in validation.',flush=True)
if __name__=='__main__':
    build()
