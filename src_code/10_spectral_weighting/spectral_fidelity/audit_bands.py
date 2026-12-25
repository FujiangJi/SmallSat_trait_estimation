"""Check raw bands before the trait workflow. Does not change inputs or fit networks."""
import study_paths as study
import os
os.environ['GDAL_PAM_ENABLED']='NO'
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio as rio

out=study.output_dir('15_spectral_fidelity/paired_analysis')
root=out.parents[2]
wl=np.arange(400,2401,10)
use=((wl<1320)|(wl>1440))&((wl<1770)|(wl>2040))
keep=((wl<1320)|(wl>1440))&((wl<1790)|(wl>2040))
sources={
 'ConSSFCNN':root/'1_imagery_data/1_fused_imagery/CONSSFCNN_model_fused_imagery.tif',
 'EMIT':root/'1_imagery_data/EMIT_L2A_RFL_20230422_clipped_resampled.tif',
 'AVIRIS_NG_test':root/'redo_experiments/6_retrain_fusion_model/data/2_testing_imagery/2_test_HR_HSI_resampled.tif'}
df=pd.DataFrame({'wavelength_nm':wl,'PLSR':use,'reconstructed':keep})
for name,f in sources.items():
    with rio.open(f) as ds:
        assert list(ds.descriptions)==[f'{v} nm' for v in wl]
        print(name,ds.shape,ds.dtypes[0],ds.nodata)
        fin=np.zeros(len(wl),int)
        z=fin.copy()
        neg=fin.copy()
        lo=np.full(len(wl),np.inf)
        hi=-lo
        # All pixels. No artificial masking or replacement of NaNs with zeros.
        for i in range(0,ds.height,24):
            arr=ds.read(window=rio.windows.Window(0,i,ds.width,min(24,ds.height-i))).reshape(len(wl),-1)
            valid=np.isfinite(arr)
            fin+=valid.sum(1)
            z+=(arr==0).sum(1)
            neg+=(arr<0).sum(1)
            lo=np.minimum(lo,np.min(arr,where=valid,initial=np.inf,axis=1))
            hi=np.maximum(hi,np.max(arr,where=valid,initial=-np.inf,axis=1))
        print(name,'N pixels',ds.height*ds.width,'all zero',wl[z==ds.height*ds.width].tolist(),
              'no finite',sum(fin==0),'negative',neg[keep].sum(),'zeros over finite',wl[(fin>0)&(z==fin)].tolist())
        for nm,x in [('total',ds.height*ds.width),('finite',fin),('zero',z),('negative',neg),
                     ('min',np.where(fin,lo,np.nan)),('max',np.where(fin,hi,np.nan))]:
            df[name+'_'+nm]=x
# Check the complete main set of downstream locations, not only the test sample.
loc=pd.read_csv(root/'redo_experiments/9_spatial_independence/locations.csv',index_col='point_id')
tabfile=root/'redo_experiments/4_sample_table_clean/sample_table.csv'
cols=[f'CONSSFCNN_model_{a}_nm' for a in wl[use]]
tt=pd.read_csv(tabfile,usecols=cols+['point_id']).set_index('point_id').loc[loc.index[loc.main],cols]
assert np.isfinite(tt.to_numpy()).all()
df.loc[use,'sample_zeros_of_19152']=(tt==0).sum().to_numpy()
df.to_csv(out/'raster_band_audit.csv',index=False)
print('all-zero at the PLSR points',wl[use][(tt==0).all().to_numpy()].tolist())
print('zero channels with positive EMIT and AVIRIS-NG maxima',
      ((df.ConSSFCNN_zero==df.ConSSFCNN_total)&df.PLSR&(df.EMIT_max>0)&(df.AVIRIS_NG_test_max>0)).sum())
