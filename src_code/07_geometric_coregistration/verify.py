"""Checks reported statistics, shift direction, source channel identity and pairing."""
from measure import HERE,DATA,PAIRS,PROFILES,BANDS,SIZES,bandpass,peak
import csv, json, math
from collections import Counter
import numpy as np
import rasterio as rio
from rasterio.windows import Window
import scipy
from scipy.ndimage import fourier_shift,gaussian_filter

def load(name):
    with open(HERE/name,newline='') as f:
        return list(csv.DictReader(f))

def synthetic():
    rng=np.random.default_rng(520267)
    results=[]
    for grid,(w,r) in SIZES.items():
        size=w+2*r
        for x,y in [(0,0),(1,-1),(-2,1),(.4,.8),(-.6,-.4),(1.25,-.15)]:
            d=[]
            for _ in range(12):
                u=gaussian_filter(rng.normal(size=(size+40,size+40)),1.0,mode='wrap')
                v=np.fft.ifftn(fourier_shift(np.fft.fftn(u),(-y,x))).real
                a,b=[bandpass((0.4+0.08*m).astype('float32'))[0][20:-20,20:-20] for m in [u,v]]
                f,g=peak(a,b,r),peak(b,a,r)
                assert f is not None and g is not None
                d.append((f[0]-g[0])/2.-np.array([x,y]))
            errors=np.linalg.norm(d,axis=1)
            assert max(errors)<0.16
            results.append(dict(grid_m=grid,dx_known=x,dy_known=y,replicates=len(d),
                           max_error_px=float(max(errors)),mean_error_px=float(errors.mean())))
    return results

def bands():
    # The clipped raster lacks wavelength labels. Check order against the
    # labelled parent by independently reading several geographic subsets.
    from rasterio.warp import reproject,Resampling
    src=DATA/'SHIFT_RFL_20220420_vnir_reprojection.tif'
    sub=DATA/'SHIFT_RFL_20220420_vnir_reprojection_clipped.tif'
    samples=[]
    with rio.open(src) as t, rio.open(sub) as s:
        assert t.crs==s.crs and t.descriptions==('452 nm','552 nm','673 nm','763 nm')
        for row in (770,2400,4000):
            for col in (700,1700,2750):
                win=Window(col,row,144,144)
                arr=s.read(window=win)
                y,x=t.index(*s.xy(row,col))
                readwin=Window(x-8,y-8,160,160)
                out=np.zeros_like(arr)
                reproject(t.read(window=readwin),out,src_crs=t.crs,dst_crs=s.crs,
                          src_transform=t.window_transform(readwin),dst_transform=s.window_transform(win),
                          resampling=Resampling.bilinear)
                mask=(np.isfinite(arr).all(0)&np.isfinite(out).all(0)&(arr>0).all(0)&(out>0).all(0))
                if mask.sum()>500:
                    samples.append(np.vstack([arr[:,mask],out[:,mask]]))
    corr=np.corrcoef(np.hstack(samples))[:4,4:]
    assert np.min(corr.diagonal())>0.95
    assert (corr.argmax(axis=1)==np.arange(4)).all()
    return dict(n_tiles=len(samples),correlation=corr.tolist())

def stats():
    rows=load('windows.csv')
    summary=load('summary.csv')
    assert len(summary)==len(PAIRS)*len(BANDS)*len(PROFILES)
    assert len(rows)==2*(925+3*77)
    main={}
    for s in summary:
        pair,b,profile=s['pair'],s['band'],s['quality']
        data=[v for v in rows if v['pair']==pair and v['band']==b]
        keep=[z for z in data if z[profile]=='keep']
        assert len(data)==int(s['candidates']) and len(keep)==int(s['accepted'])
        assert len(data)==len({(v['centre_row'],v['centre_col']) for v in data})
        assert len(keep)+sum(int(s[k]) for k in ('invalid','no_peak','weak','ambiguous','inconsistent'))==len(data)
        scale=int(s['grid_m'])
        c,g,t=PROFILES[profile]
        dx,dy=[],[]
        for z in keep:
            assert float(z['min_corr'])>=c and float(z['min_peak_gap'])>=g
            assert float(z['closure_px'])<=t
            for axis,values in [('x',dx),('y',dy)]:
                px=(float(z['forward_'+axis+'_px'])-float(z['reverse_'+axis+'_px']))/2
                assert math.isclose(px*scale,float(z['d'+axis+'_m']),abs_tol=1.e-10)
                values.append(px)
        r=[math.hypot(x,y) for x,y in zip(dx,dy)]
        n=len(r)
        for key,value in [('mean_x',sum(dx)/n),('mean_y',sum(dy)/n),('rmse',math.sqrt(sum(d*d for d in r)/n))]:
            assert math.isclose(float(s[key+'_px']),value,abs_tol=1.e-10)
            assert math.isclose(float(s[key+'_m']),value*scale,abs_tol=1.e-10)
        if b=='red' and profile=='primary':
            main[pair]=dict(kept=n,at_least_1px=sum(d>=1 for d in r),
                            per_quadrant_SW_SE_NW_NE=[sum((float(z['easting'])>=184000)+
                            2*(float(z['northing'])>=3829700)==k for z in keep) for k in range(4)])
    def keyed(pair,b='red'):
        return {(v['centre_row'],v['centre_col']):np.array([float(v['dx_m']),float(v['dy_m'])])
                for v in rows if v['pair']==pair and v['primary']=='keep' and v['band']==b}
    def compare(x,y):
        keys=sorted(x.keys()&y.keys())
        a,b=np.array([x[k] for k in keys]),np.array([y[k] for k in keys])
        def rms(z):
            return float(np.sqrt(np.square(z).sum(1).mean()))
        return dict(common=len(keys),rms1_m=rms(a),rms2_m=rms(b),
                    mean_difference_xy_m=(a-b).mean(0).tolist(),
                    median_vector_difference_m=float(np.median(np.linalg.norm(a-b,axis=1))))
    return dict(checked_summaries=len(summary),red=main,
                map_vs_index=compare(keyed(PAIRS[1]),keyed(PAIRS[3])),
                red_vs_green={pair:compare(keyed(pair),keyed(pair,'green')) for pair in PAIRS})

if __name__=='__main__':
    audit=stats()
    print(json.dumps(audit,indent=2))
    audit['scipy']=scipy.__version__
    audit['synthetic']=synthetic()
    print('Largest error in synthetic test',max(s['max_error_px'] for s in audit['synthetic']))
    audit['band_check']=bands()
    print('Source VNIR',audit['band_check'])
    (HERE/'checks.json').write_text(json.dumps(audit,indent=2)+'\n')
