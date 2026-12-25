"""Extract paired supports without modifying any upstream file."""
import study_paths as study
from pathlib import Path
import os, runpy, time, sys
for v in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[v]='1'
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
import rasterio as rio
from rasterio.windows import Window
from concurrent.futures import ProcessPoolExecutor

HERE=study.output_dir('12_spatial_scale')
R=HERE.parent
T=R/'7_temporal_revision'
M=R/'5_random_modeling_clean'
CACHE=HERE/'cache'
FITS=HERE/'fits'
DATA=HERE/'source_data'
for d in [CACHE,FITS,DATA]:
    d.mkdir(exist_ok=True)
a=runpy.run_path(str(study.MAPPING/'apply_fig_s3_models.py'))
b=runpy.run_path(str(study.PLSR))
traits=a['TRAITS']
labels=a['LABELS']
sources=a['SOURCES']
names=['EMIT','PlanetScope','DSSFNet','MSHFNet','MSAHFNet','SSFCNN','TFNet','ConSSFCNN','ResTFNet','MSDCNN','SSRNet']
assert traits==b['TRAITS'] and sources[2:]==b['FUSED']
with rio.open(a['image_path']('EMIT')) as ds:
    grid=ds.transform
    shape=ds.shape
    assert ds.crs.to_epsg()==32611 and ds.res==(60.,60.)
def pixels(tr,xy):
    return np.array(rio.transform.rowcol(tr,xy[:,0],xy[:,1]),dtype=int)
def cell_indices(tr):
    assert tr.b==tr.d==0 and tr.a==5 and tr.e==-5
    return (np.floor(((grid.f-tr.f)+5*(np.arange(5400)+.5))/60).astype(int),
            np.floor(((tr.c-grid.c)+5*(np.arange(3720)+.5))/60).astype(int))
def save(f,**data):
    tmp=f.with_suffix('.pending.npz')
    np.savez(tmp,**data)
    tmp.replace(f)
def read_sites():
    cols=['point_id','x','y','veg60_ok','keep_main','vege_frac']+[pre+t for pre in ['HR_','upscaled_'] for t in traits]
    tab=pd.read_csv(R/'4_sample_table_clean/sample_table.csv',usecols=cols)
    return tab.query('keep_main==1 and veg60_ok==1').set_index('point_id').sort_index()
def prepare():
    tab=read_sites()
    xy=tab[['x','y']].values
    row,col=pixels(grid,xy)
    ids=tab.index.values
    assert len(ids)==len(np.unique(row*shape[1]+col))==19152
    val=[]
    for j in range(5):
        m=pd.read_csv(M/f'splits/split{j}_ids.csv').set_index('point_id').sort_index()
        assert np.array_equal(m.index,ids) and (m.set=='cal').sum()==15321 and (m.set=='val').sum()==3831
        val.append(m.set.values=='val')
    val=np.array(val)
    with rio.open(a['REF']/'3_clipped_trait_maps/20220420_LMA_clipped_exclude_vege.tif') as ds:
        rr,cc=cell_indices(ds.transform)
        fine=pixels(ds.transform,xy)
        geo=ds.transform
    top=np.searchsorted(rr,row)
    left=np.searchsorted(cc,col)
    r=top[:,None,None]+np.arange(12)[None,:,None]
    c=left[:,None,None]+np.arange(12)[None,None,:]
    assert (rr[r]==row[:,None,None]).all() and (cc[c]==col[:,None,None]).all()
    pos=(fine[0]-top)*12+fine[1]-left
    assert np.all(rr[fine[0]]==row) and np.all(cc[fine[1]]==col)
    y=np.zeros((len(ids),144,13),np.float64)
    valid=np.ones((len(ids),144),bool)
    for k,tr in enumerate(traits):
        with rio.open(a['REF']/f'3_clipped_trait_maps/20220420_{tr}_clipped_exclude_vege.tif') as ds:
            assert ds.transform==geo and ds.crs.to_epsg()==32611 and ds.shape==(5400,3720)
            z=ds.read(1,masked=True).filled(np.nan)[r,c].reshape(len(ids),144).astype(float)
        np.testing.assert_allclose(z[np.arange(len(ids)),pos],tab['HR_'+tr],rtol=1.e-7)
        valid &= np.isfinite(z)&(z>=0)
        if tr=='LWC': z=100-z
        valid &= z>0
        y[:,:,k]=z
    assert np.all(valid[np.arange(len(ids)),pos])
    n=valid.sum(axis=1)
    y[~valid]=0.
    y60=y.sum(axis=1)/n[:,None]
    y5=y[np.arange(len(ids)),pos]
    ymean=y.sum(axis=(0,1))/n.sum()
    within=((y**2).sum(axis=1)-n[:,None]*y60**2).sum(axis=0)
    between=(n[:,None]*(y60-ymean)**2).sum(axis=0)
    total=((y[valid]-ymean)**2).sum(axis=0)
    np.testing.assert_allclose(total,within+between,rtol=1e-9)
    pd.DataFrame(dict(trait=labels,n_cells=len(ids),n_pixels=n.sum(),mean=ymean,
                 pooled_sd_5m=np.sqrt(total/n.sum()),weighted_sd_60m=np.sqrt(between/n.sum()),
                 within_pct=100*within/total,between_pct=100*between/total)).to_csv(DATA/'reference_variance.csv',index=False)
    cells=tab[['x','y','vege_frac']].copy()
    cells['row_EMIT']=row
    cells['col_EMIT']=col
    cells['n_valid_5m']=n
    for j in range(5): cells['split_'+str(j)]=np.where(val[j],'val','cal')
    cells.to_csv(DATA/'supports.csv')
    save(CACHE/'support.npz',xy=xy,ids=ids,row=row,col=col,rr=rr,cc=cc,top=top,left=left,
         fine=fine,pos=pos,valid=valid,n=n,y60=y60,y5=y5,val=val)
    np.save(CACHE/'subpixel_y.npy',y)
    print('valid pixels, cells, complete cells, minimum',n.sum(),len(n),sum(n==144),n.min(),flush=True)
def extract(src):
    start=time.monotonic()
    f=CACHE/(src+'.npz')
    if f.exists():
        return src
    u=dict(np.load(CACHE/'support.npz'))
    ids=u['ids']
    cols=b['refl_columns'](src)
    with np.load(a['CACHE']/f'{src}_weights.npz') as w:
        assert list(w['bands'])==cols and np.allclose(w['xy'],u['xy'],atol=1e-5,rtol=0)
    expected=pd.read_csv(R/'4_sample_table_clean/sample_table.csv',usecols=['point_id']+cols).set_index('point_id').loc[ids,cols].values
    print('extracting',src,flush=True)
    with rio.open(a['image_path'](src)) as ds:
        nm=b['PLANET_WVL'] if src=='Planet' else [int(q.split()[0]) for q in ds.descriptions]
        idx=[nm.index(int(x.split('_')[-2])) for x in cols]
        assert ds.crs.to_epsg()==32611 and len(set(idx))==len(cols) and ds.dtypes[0]=='float32'
        if src=='EMIT':
            assert ds.transform==grid
            cube=ds.read([i+1 for i in idx])
            x=cube[:,u['row'],u['col']].T.astype(float)
            assert np.isfinite(x).all() and np.any(x!=0,axis=1).all()
            np.testing.assert_allclose(x,expected,rtol=1.e-7,atol=1.e-10)
            save(f,ids=ids,x60=x)
            return src
        rr,cc=cell_indices(ds.transform)
        assert (rr==u['rr']).all() and (cc==u['cc']).all()
        assert np.array_equal(pixels(ds.transform,u['xy']),u['fine'])
        x5=np.zeros_like(expected)
        x60=np.zeros_like(x5)
        xfull=np.zeros_like(x5)
        seen=np.zeros(len(ids),bool)
        # Only store the subpixels needed to test the fixed 5 m fits, one source at a time.
        sub=np.empty((len(ids),144,len(cols)),dtype=np.float32)
        for j in range(int(u['top'].min()),int(u['top'].max())+1,48):
            ix=np.flatnonzero((u['top']>=j)&(u['top']<j+48))
            if not len(ix): continue
            h=min(48,ds.height-j)
            cube=np.empty((h,ds.width,ds.count),dtype='float32')
            ds.read(window=Window(0,j,ds.width,h),out=cube.transpose(2,0,1))
            rows=u['top'][ix,None,None]-j+np.arange(12)[None,:,None]
            cl=u['left'][ix,None,None]+np.arange(12)[None,None,:]
            z=np.ascontiguousarray(cube[rows,cl].reshape(len(ix),144,ds.count)[:,:,idx])
            assert np.isfinite(z).all() and np.any(z!=0,axis=2).all(),(src,j,'invalid spectrum')
            sub[ix]=z
            x5[ix]=z[np.arange(len(ix)),u['pos'][ix]]
            xfull[ix]=np.mean(z,axis=1,dtype=np.float64)
            z[~u['valid'][ix]]=0
            x60[ix]=np.sum(z,axis=1,dtype=np.float64)/u['n'][ix,None]
            seen[ix]=True
    assert seen.all()
    np.testing.assert_allclose(x5,expected,rtol=1.e-7,atol=1.e-10)
    np.testing.assert_array_equal(xfull[u['n']==144],x60[u['n']==144])
    y=np.load(CACHE/'subpixel_y.npy',mmap_mode='r')
    qa=[]
    for j in range(5):
        with np.load(R/f'8_protocol_check/fits/clean_{src}_{j}.npz') as arch:
            take=np.flatnonzero(u['val'][j])
            assert np.array_equal(ids[take],arch['test']) and np.array_equal(ids[~u['val'][j]],arch['train'])
            assert arch['caps'][0]==min(30,len(cols))
            coef=arch['betas'][0].copy()
            np.testing.assert_allclose(x5[take]@coef[:,:-1].T+coef[:,-1],arch['pred'][0],atol=1.e-7,rtol=1.e-7)
            coef[2]*=-1
            coef[2,-1]+=100.
            true=arch['truth'].copy()
            true[:,2]=100-true[:,2]
            np.testing.assert_allclose(true,u['y5'][take],rtol=1.e-7,atol=1.e-7)
        sums=np.zeros((6,13))
        npx=0
        for q in range(0,len(take),150):
            rows=take[q:q+150]
            mask=u['valid'][rows]
            x=sub[rows][mask].astype(float)
            pred=x@coef[:,:-1].T+coef[:,-1]
            ref=y[rows][mask]
            sums+=np.stack([arr.sum(0) for arr in [ref,pred,ref**2,pred**2,ref*pred,(ref-pred)**2]])
            npx+=len(ref)
            # Linear PLSR predictions commute with arithmetic averaging.
            means=np.add.reduceat(pred,np.r_[0,u['n'][rows].cumsum()[:-1]],axis=0)/u['n'][rows,None]
            np.testing.assert_allclose(means,x60[rows]@coef[:,:-1].T+coef[:,-1],atol=2e-7,rtol=1e-7)
        assert npx==u['n'][take].sum()
        sy,sp,syy,spp,syp,sse=sums
        r2=(syp-sy*sp/npx)**2/((syy-sy**2/npx)*(spp-sp**2/npx))
        qa.append(np.stack([r2,np.sqrt(sse/npx),np.full(13,npx)]))
    save(f,ids=ids,x5=x5,x60=x60,xfull=xfull,all_pixel_stats=np.stack(qa))
    print(src,'seconds',round(time.monotonic()-start,1),flush=True)
    return src

if __name__=='__main__':
    if not (CACHE/'support.npz').exists() or not (CACHE/'subpixel_y.npy').exists(): prepare()
    srcs=sys.argv[1:] or sources
    with ProcessPoolExecutor(max_workers=2) as pool:
        for src in pool.map(extract,srcs): print('verified',src,flush=True)
