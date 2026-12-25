"""Diagnostics of sign changes and local agreement at native EMIT footprints."""
from summaries import *
from affine import Affine
LAYERS=['original_r','matched_mask_r','S1_mean_r','S1_fraction_r_negative','S1_fraction_valid',
        'S2_mean_r','S2_fraction_r_negative','S2_fraction_valid','S3_mean_r','S3_fraction_r_negative','S3_fraction_valid']
def local_metrics(h,geo,output=True):
    grid=Affine(*geo['grid'])
    dims=geo['shape']
    which=None
    for path in parts(h):
        with np.load(path) as d:
            if 'local' in d.files:
                which=path
                break
    if which is None:return [],[],[]
    with np.load(which) as z:
        a=z['local'];assert (a.shape==(2,len(geo['cells']),11))
        s=z['sums'][list(z['sources']).index(7)]
        plus={k:z[k] for k in ['vs_emit','vs_planet']}
    with np.load(PRE/f'ref{h}.npz') as z:
        n=z['n'];o=z['n_raw']
    keep=(n==144)&geo['active']
    original=(o==144)&geo['active']
    paired=np.isfinite(a[0,:,0])&original
    assert int(s[22,0])==int(paired.sum())
    x=a[1,:,0]
    assert ((x<0)&paired).sum()==s[25,0]
    rows=[];locations=[];mapchecks=[]
    cent=geo['cells']
    r,c=cent//dims[1],cent%dims[1]
    for sc,method,k,sl in groups():
        orig=sc=='Original';base=original if orig else keep
        if sc in ('Original','Matched mask'):
            rbar=a[k,:,int(not orig)];pc=(rbar<0).astype(float);good=base&np.isfinite(rbar)
        else:
            pos=SC.index(sc)*3+2
            rbar=a[k,:,pos];pc=a[k,:,pos+1];good=base&(a[k,:,pos+2]==1)
        # One share per 60 m footprint. Keep signs separate from the magnitude of r.
        val=rbar[good];frac=pc[good]
        z0=dict(trait=L[h],scenario=sc,PLSR=method,n=int(good.sum()),median_cell_mean_r=np.median(val),
                p05_cell_mean_r=np.quantile(val,.05),p95_cell_mean_r=np.quantile(val,.95),
                n_mean_r_below_zero=int((val<0).sum()),n_mean_r_le_minus_0_3=int((val<=-.3).sum()),
                n_mean_r_le_minus_0_5=int((val<=-.5).sum()),pct_mean_r_le_minus_0_5=100*(val<=-.5).mean(),
                pct_negative_in_ge_95pct_draws=100*(frac>=.95).mean(),
                pct_negative_all_draws=100*(frac==1.).mean(),mean_negative_pct=100*frac.mean())
        expected=100*s[23+2*k,sl]/s[22+2*k,sl]
        if int(good.sum())==base.sum():assert abs(z0['mean_negative_pct']-np.mean(expected))<.001
        rows.append(z0)
        if orig or method=='Refitted':
            for p,loc in enumerate(geo['point']):
                assert good[loc]
                locations.append(dict(trait=L[h],point=p+1,scenario=sc,mean_r=float(rbar[loc]),
                    pct_negative=100*pc[loc],rank_below_pct=100*(val<rbar[loc]).mean()))
    if output:
        folder=HERE/'maps';folder.mkdir(exist_ok=True)
        descr=['n_original','n_matched']+LAYERS+['S1_fixed_fraction_r_negative','S2_fixed_fraction_r_negative',
              'S3_fixed_fraction_r_negative']+[f'{sc}_fraction_smaller_absolute_difference_{name}' for name in ['EMIT','PlanetScope'] for sc in SC]
        series=[o,n]+[a[1,:,j] for j in range(11)]+[a[0,:,j] for j in [3,6,9]]+[plus[key][:,j] for key in ['vs_emit','vs_planet'] for j in [3,6,9]]
        path=folder/f'{L[h]}_spatial_60m.tif'
        profile=dict(driver='GTiff',width=int(dims[1]),height=int(dims[0]),count=len(descr),
            dtype='float32',nodata=np.nan,transform=grid,crs='EPSG:32611',tiled=True,compress='deflate',predictor=3)
        with rio.open(path,'w',**profile) as ds:
            ds.update_tags(trait=L[h],model='ConSSFCNN',draws_per_scenario=500,mapping='refitted unless marked fixed',
                           local_r='Pearson correlation among 144 5 m pairs within the native EMIT cell',
                           fraction='0 to 1. Smaller absolute difference uses the common 60 m reference.',
                           support='Original pixels in original_r. Matched mask for all simulations.')
            for i,(name,v) in enumerate(zip(descr,series)):
                arr=np.full(dims,np.nan,dtype='float32')
                mask=(geo['active']&(o>0)) if i<=1 else (original if i==2 else keep)
                if i>=16:mask=geo['active']&(n>0)
                if i in [5,8,11]:mask=mask&(a[1,:,i-1]==1)
                if 13<=i<16:mask=mask&(a[0,:,4+3*(i-13)]==1)
                arr[r[mask],c[mask]]=v[mask]
                ds.write(arr,i+1)
                ds.set_band_description(i+1,name)
        with rio.open(path) as ds:
            assert ds.transform==grid and ds.crs.to_epsg()==32611 and ds.descriptions==tuple(descr)
            for i,tag in enumerate(descr):
                tmp=ds.read(i+1)
                if 'fraction' in tag:assert np.nanmin(tmp)>=0 and np.nanmax(tmp)<=1
                mapchecks.append(dict(trait=L[h],layer=tag,n=int(np.isfinite(tmp).sum()),
                    minimum=np.nanmin(tmp),maximum=np.nanmax(tmp)))
            np.testing.assert_allclose(ds.read(3)[r[paired],c[paired]],a[1,paired,0],atol=0)
    return rows,locations,mapchecks
def run(partial=False):
    with np.load(G) as z:geo={x:z[x] for x in ['grid','shape','active','cells','point']}
    data=[local_metrics(h,geo) for h in range(13)]
    dst=QC/'interim' if partial else OUT
    dst.mkdir(exist_ok=True)
    for name,groups0 in zip(['regional_sign','point_rank','raster_check'],zip(*data)):
        vals=sum(groups0,[])
        if not vals:continue
        df=pd.DataFrame(vals);df.to_csv((QC if name=='raster_check' else dst)/(name+'.csv'),index=False)
        if name=='regional_sign':
            if not partial:assert len(df)==104
            print(df.query('scenario=="Original"')[['trait','n','mean_negative_pct','pct_mean_r_le_minus_0_5']].round(3).to_string(index=False))
if __name__=='__main__':run('--partial' in sys.argv)
