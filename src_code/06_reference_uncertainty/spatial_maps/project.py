"""Paths and geometry for the full-scene map sensitivity analysis."""
import study_paths as study
from pathlib import Path
import sys,os,importlib.util
import numpy as np
import pandas as pd
import rasterio as rio
HERE=study.output_dir('10_reference_uncertainty/spatial_maps')
UNC=HERE.parent; FR=UNC/'formal'; R=UNC.parent
ROOT=R.parent; J=R/'7_temporal_revision'
OUT=HERE/'results'; PRE=HERE/'cache'; QC=HERE/'checks'; PART=HERE/'parts'
for d in (OUT,PRE,QC,PART):d.mkdir(exist_ok=True,parents=True)
sys.path[:0] = [str(study.UNCERTAINTY/'formal'), str(study.UNCERTAINTY)]
import formal_inputs as fi
def load_script(name,file):
    spec=importlib.util.spec_from_file_location(name,file)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod
apply=load_script('original_inputs',study.MAPPING/'apply_fig_s3_models.py')
orig=load_script('original_fig5',study.VIZ/'main_figures/prepare_fig_5_s5.py')
T,S,L,P=orig.FIELDS,orig.SOURCES,orig.LABELS,orig.NAMES
assert T==fi.T and S==fi.S
H,W=5400,3720
D=fi.D
M5=J/'tables/Tables_S1_S2/source_data'
M60=J/'figures/Fig_5/source_data'
MPT=J/'figures/Fig_6_8_S6_S15/source_data'
G=PRE/'geometry.npz'
def refpath(h):
    return fi.MAP/f'20220420_{T[h]}_clipped_exclude_vege.tif'
def geometry():
    import hashlib
    mref=refpath(3)
    with rio.open(mref) as ds:
        a=ds.read(1)
        reftr=ds.transform
    em,grid=orig.checked_read('EMIT','LMA')
    active=np.isfinite(em)
    fine,fgrid=orig.checked_read('SSFCNN','LMA')
    fine=np.isfinite(fine)
    assert fine.sum()==11988121 and (fine & ~(a>0)).sum()==0
    rr,cc=orig.indices(reftr,grid)
    rr1,cc1=orig.indices(fgrid,grid)
    np.testing.assert_array_equal(rr,rr1);np.testing.assert_array_equal(cc,cc1)
    assert np.all(cc==np.arange(W)//12) and np.all(rr==(np.arange(H)+8)//12)
    rows,cols=np.where(fine)
    code=(rr[rows]*em.shape[1]+cc[cols]).astype(np.int32)
    order=np.argsort(code,kind='stable')
    base=(rows[order]*W+cols[order]).astype(np.int32)
    cells,counts=np.unique(code[order],return_counts=True)
    ptr=np.r_[0,counts.cumsum()].astype(np.int32)
    assert counts.max()<=144
    y,x=base//W,base%W
    bk=(np.floor((reftr.c+x*5+2.5)/1000).astype(np.int32)*10000+np.floor((reftr.f-y*5-2.5)/1000).astype(np.int32))
    key,block=np.unique(bk,return_inverse=True)
    tab=fi.ftab()
    ids,bk0,known=fi.grid(tab)
    iy,ix=map(np.asarray,rio.transform.rowcol(reftr,tab.x.values,tab.y.values))
    ctr=iy*W+ix
    assert np.isin(ctr,base).sum()>=19000
    loc=pd.read_csv(MPT/'subpixels.csv').query('trait=="LMA"').sort_values(['point','subrow','subcol'])
    ptflat=loc.ref_row.values*W+loc.ref_col.values
    assert np.isin(ptflat,base).sum()==loc.paired.sum()
    dat=pd.read_csv(MPT/'point_metrics.csv')
    pc=dat.query('trait=="LMA"').sort_values('point')
    pointcell=np.searchsorted(cells,pc.em_row.values*em.shape[1]+pc.em_col.values)
    assert np.array_equal(counts[pointcell],pc.n.to_numpy())
    # Original 12 x 12 reference windows used by the upstream EMIT calibration.
    rr0=(iy//12*12).astype(np.int32);cc0=(ix//12*12).astype(np.int32)
    location=np.full((H//12,W//12),-1,dtype=np.int32)
    location[iy//12,ix//12]=np.arange(len(tab))
    site=location[y//12,x//12]
    which=(y%12)*12+(x%12)
    seen=site>=0
    assert np.array_equal(known[bk0[site[seen],which[seen]]],bk[seen])
    baseix=np.flatnonzero(seen)
    linked=(site[seen]*144+which[seen]).astype('int32')
    # Keep the same block permutations as the formal run and extend them for new blocks.
    for h in range(13):
        perm=fi.ranks(h,len(known))
        match=pd.Index(known).get_indexer(key)
        extra=np.argsort(fi.gen(h,97).random(((match<0).sum(),D)),axis=1)
        rank=perm[match];rank[match<0]=extra
        np.save(PRE/f'rank_{h}.npy',rank.astype('int32'))
    np.savez(G,base=base,ptr=ptr,cells=cells,active=active.ravel()[cells],
        shape=em.shape,grid=tuple(grid)[:6],reftr=tuple(reftr)[:6],
        block=block.astype('int32'),key=key,point=pointcell,center=ctr,
        baseix=baseix.astype('int32'),linked=linked,ids=ids,rr0=rr0,cc0=cc0)
    print('grid',em.shape,tuple(reftr)[:6],tuple(grid)[:6],'5m',len(base),'60m',len(cells),active.ravel()[cells].sum(),
          'points',counts[pointcell],'covered',len(linked),'blocks',len(key),'new',len(extra),flush=True)
if __name__=='__main__':geometry()
