"""Read-only consistency check of the saved outputs and the local forward() code.
This is an algebraic diagnostic, not a reconstruction of the weights or a
demonstration of the cause of any zero. No fusion or trait models are trained.
The archived code uses bilinear upsampling by 12 on each stripe. Away from
bilinear breakpoints and with positive output, an affine 5x5 filter followed
by a ReLU must give horizontal second differences in the span of the second
differences of the corresponding 5x5 PlanetScope patches (the low-resolution
term is linear on the horizontal segment and its second difference vanishes).
This necessary condition is also evaluated for SSFCNN as a comparison.
"""
import study_paths as study
import os
os.environ['GDAL_PAM_ENABLED']='NO'
from pathlib import Path
import numpy as np, pandas as pd, rasterio as rio
from numpy.lib.stride_tricks import sliding_window_view
out=study.output_dir('15_spectral_fidelity/paired_analysis')
p=out.parents[2]/'1_imagery_data'
wl=np.arange(400,2401,10)
use=((wl<1320)|(wl>1440))&((wl<1770)|(wl>2040))
ps=p/'PlanetScope_RFL_20230422_clipped_resampled.tif'
def read_box(file,y,c,h=50,w=960):
    with rio.open(file) as a:
        return a.read(window=rio.windows.Window(c,y,w,h)).transpose(1,2,0).astype(float)
rows=[]
for y,c in [(2440,1080),(2720,1200),(2900,840)]:
    px=read_box(ps,y,c)
    r,j=np.indices((px.shape[0]-4,px.shape[1]-6))
    r=r.ravel()+2
    j=j.ravel()+3
    ok=((j+c-6)%12>=3)&((j+c-6)%12<=8)
    r,j=r[ok],j[ok]
    dxx=sliding_window_view(np.diff(px,n=2,axis=1),(5,5),axis=(0,1))[r-2,j-3].reshape(len(j),200)
    valid=np.isfinite(dxx).all(1)&(np.max(abs(dxx),axis=1)>.0001)&(np.max(abs(dxx),axis=1)<1)
    r,j=r[valid],j[valid]
    dxx=dxx[valid]
    for model in ['CONSSFCNN','SSFCNN']:
        hs=read_box(p/'1_fused_imagery'/f'{model}_model_fused_imagery.tif',y,c)
        left,center,right=(a[:,use] for a in (hs[r,j-1],hs[r,j],hs[r,j+1]))
        ok=(left>0)&(right>0)&(center>0)&np.isfinite(left+right+center)
        pick=ok.all(0)
        dy=(left-2*center+right)[:,pick]
        assert len(dxx)>1000 and pick.sum()>10
        q,_=np.linalg.qr(dxx,mode='reduced')
        resid=dy-q@(q.T@dy)
        ratio=np.linalg.norm(resid,axis=0)/np.linalg.norm(dy,axis=0)
        print(model,y,'triplets',len(j),'channels',pick.sum(),'relative residual percentiles',np.percentile(ratio,[0,50,100]))
        for w,rat in zip(wl[use][pick],ratio):
            rows.append([model,y,c,len(j),w,rat])
pd.DataFrame(rows,columns=['product','row','col','triplets','nm','relative_projection_residual']).to_csv(out/'forward_consistency.csv',index=False)
