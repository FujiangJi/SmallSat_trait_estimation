"""Retrospective *measurement*, never fits or applies a registration correction.

Run in the analysis environment. Only writes local CSV/JSON reports.
Direction is target minus reference. East and north are positive.
"""
import study_paths as study
from pathlib import Path
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '1'
os.environ.setdefault('GDAL_CACHEMAX', '96')
import csv
import json
from collections import Counter
import platform
import cv2
import numpy as np
import rasterio as rio
from rasterio.warp import reproject, Resampling

cv2.setNumThreads(1)
HERE = study.output_dir('11_geometric_coregistration')
DATA = HERE.parents[1] / '1_imagery_data'
P = DATA / 'PlanetScope_RFL_20230422_clipped_resampled.tif'
A = DATA / 'SHIFT_RFL_20220420_vnir_reprojection_clipped.tif'
E = DATA / 'EMIT_L2A_RFL_20230422_clipped_resampled.tif'
# Red primary, green sensitivity. A uses band order from the source VNIR file.
BANDS = {'red': (6, 3, 28), 'green': (4, 2, 17)}
# common pixel size: (inner square width, max integer search in pixels)
SIZES = {5: (128, 8), 60: (32, 4)}
PAIRS = ['PS_minus_AV', 'EMIT_minus_PS', 'EMIT_minus_AV','EMIT_minus_PS_index']
PROFILES = {'primary': (0.50, 0.05, 0.50), 'relaxed': (0.35, 0.03, 0.75),
            'strict': (0.65, 0.10, 0.35)}

def csvout(fn, rows):
    with open(HERE / fn, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def read(ds, band):
    x = ds.read(band, masked=True).filled(np.nan)
    x[~np.isfinite(x) | (x <= 0) | (x > 1.2)] = np.nan
    return x

def warp(x, src, dst, method):
    out = np.full(dst.shape, np.nan, np.float32)
    reproject(x, out, src_transform=src.transform, src_crs=src.crs,
              dst_transform=dst.transform, dst_crs=dst.crs, src_nodata=np.nan,
              dst_nodata=np.nan, resampling=method, num_threads=1)
    return out

def bandpass(x):
    ok = np.isfinite(x)
    img = np.where(ok, x, 0.).astype('float32')
    # Preserve the validity mask. Never correlate a filled stripe or nodata edge.
    def blur(sd):
        k = 2 * int(np.ceil(3 * sd)) + 1
        g = lambda a: cv2.GaussianBlur(a, (k,k), sd, borderType=cv2.BORDER_REFLECT_101)
        return g(img) / np.maximum(g(ok.astype('float32')), 1e-6)
    return (blur(0.8) - blur(3.0)) * 1000., ok

def peak(ref, target, radius):
    """Estimate target position relative to a central reference texture."""
    r = radius
    templ = ref[r:-r,r:-r]
    if templ.std() < 1e-3 or target.std() < 1e-3:
        return None
    cc = cv2.matchTemplate(target, templ, cv2.TM_CCOEFF_NORMED).astype('float64')
    y,x = np.unravel_index(cc.argmax(), cc.shape)
    if min(x,y,2*r-y,2*r-x) <= 0:
        return None
    at = cc[y,x]
    # Full quadratic interpolation of the local maximum with mixed derivative.
    gx = (cc[y,x+1] - cc[y,x-1]) / 2
    gy = (cc[y+1,x] - cc[y-1,x]) / 2
    hxx = cc[y,x+1] + cc[y,x-1] - 2*at
    hyy = cc[y+1,x] + cc[y-1,x] - 2*at
    hxy = (cc[y+1,x+1] + cc[y-1,x-1] - cc[y+1,x-1] - cc[y-1,x+1]) / 4
    det = hxx*hyy - hxy*hxy
    if hxx >= 0 or hyy >= 0 or det <= 1e-9:
        return None
    dx = (hxy*gy - hyy*gx) / det
    dy = (hxy*gx - hxx*gy) / det
    if max(abs(dx), abs(dy)) > 1:
        return None
    cc[y-1:y+2,x-1:x+2] = -np.inf
    return np.array([x+dx-r, r-y-dy]), at, at-cc.max()

def reason(m, profile):
    if m['geometry'] != 'ok':
        return m['geometry']
    cc, gap, tol = PROFILES[profile]
    if m['min_corr'] < cc:
        return 'weak'
    if m['min_peak_gap'] < gap:
        return 'ambiguous'
    if m['closure_px'] > tol:
        return 'inconsistent'
    return 'keep'

def match(pair, band, ref, tgt, grid, metres):
    (a, va), (b, vb) = ref, tgt
    assert a.shape == b.shape
    w, r = SIZES[metres]
    # Equal centers for map and array-index comparisons over the actual
    # 5400 x 3720 PS and 450 x 310 EMIT input extent.
    H,W = (5400,3720) if metres == 5 else (450,310)
    assert a.shape[0]>=H and a.shape[1]>=W
    rows = []
    stride = w + 2*r
    for y in range((H%stride)//2, H-stride+1, stride):
        for x in range((W%stride)//2, W-stride+1, stride):
            sl = np.s_[y:y+stride,x:x+stride]
            east, north = grid * (x+stride/2,y+stride/2)
            v = dict(pair=pair, band=band, grid_m=metres, centre_col=x+stride//2,
                     centre_row=y+stride//2, easting=east, northing=north,
                     geometry='invalid', min_corr=None, min_peak_gap=None, closure_px=None,
                     forward_x_px=None, forward_y_px=None, reverse_x_px=None, reverse_y_px=None,
                     dx_px=None, dy_px=None, dx_m=None, dy_m=None)
            if va[sl].all() and vb[sl].all():
                f = peak(a[sl], b[sl], r)
                g = peak(b[sl], a[sl], r)
                v['geometry'] = 'no_interior_peak'
                if f is not None and g is not None:
                    dx,dy = (f[0]-g[0])/2.
                    v.update(geometry='ok',min_corr=min(f[1],g[1]),
                             min_peak_gap=min(f[2],g[2]),closure_px=np.linalg.norm(f[0]+g[0]),
                             forward_x_px=f[0][0],forward_y_px=f[0][1],
                             reverse_x_px=g[0][0],reverse_y_px=g[0][1],
                             dx_px=dx,dy_px=dy,dx_m=metres*dx,dy_m=metres*dy)
            for key in PROFILES:
                v[key] = reason(v,key)
            rows.append(v)
    return rows

def summary(rows, profile):
    ok = [v for v in rows if v[profile]=='keep']
    if not ok:
        raise ValueError('No accepted matches for '+str((rows[0]['pair'], rows[0]['band'], profile)))
    d = np.array([[v['dx_px'], v['dy_px']] for v in ok])
    length = np.linalg.norm(d,axis=1)
    dx,dy = np.mean(d,axis=0)
    rms = np.sqrt(np.mean(length**2))
    m = rows[0]['grid_m']
    c = Counter(v[profile] for v in rows)
    return dict(pair=rows[0]['pair'], band=rows[0]['band'], quality=profile,
                grid_m=m, candidates=len(rows), accepted=len(ok),
                mean_x_m=m*dx,mean_y_m=m*dy,rmse_m=m*rms,
                mean_x_px=dx,mean_y_px=dy,rmse_px=rms,
                median_distance_m=m*np.median(length),p90_distance_m=m*np.percentile(length,90),
                median_corr=np.median([v['min_corr'] for v in ok]),
                invalid=c['invalid'],no_peak=c['no_interior_peak'],
                weak=c['weak'],ambiguous=c['ambiguous'],inconsistent=c['inconsistent'])

def measure(band, p,a,e):
    pi,ai,ei = BANDS[band]
    ps, av, em = read(p,pi), read(a,ai), read(e,ei)
    out = []
    # Reference -> target. Project onto the existing grid ONLY for comparison.
    out += match(PAIRS[0],band,bandpass(warp(av,a,p,Resampling.bilinear)),
                 bandpass(ps),p.transform,5)
    emp = bandpass(em)
    out += match(PAIRS[1],band,bandpass(warp(ps,p,e,Resampling.average)),
                 emp,e.transform,60)
    out += match(PAIRS[2],band,bandpass(warp(av,a,e,Resampling.average)),
                 emp,e.transform,60)
    # Compare sensor inputs as indexed during inference. Never assign the
    # resulting array a new georeference on disk.
    ix = ps[:5400,:3720].reshape(450,12,310,12).mean(axis=(1,3),dtype=np.float64)
    out += match(PAIRS[3],band,bandpass(ix),bandpass(em[:450,:310]),
                 p.transform * rio.Affine.scale(12),60)
    return out

def main():
    allrows = []
    stats = []
    info = {'python':platform.python_version(), 'cv2':cv2.__version__, 'numpy':np.__version__,
            'rasterio':rio.__version__, 'GDAL':rio.__gdal_version__,
            'bands_in_PS_AV_EMIT_order': BANDS, 'window_and_radius': SIZES,
            'quality_min_corr_min_gap_max_closure_px':PROFILES, 'inputs':{}}
    with rio.open(P) as p, rio.open(A) as a, rio.open(E) as e:
        assert all(src.crs.to_epsg()==32611 for src in [p,a,e])
        assert p.res==(5.,5.) and e.res==(60.,60.)
        assert p.descriptions[5]=='red' and p.descriptions[3]=='green'
        assert e.descriptions[27]=='670 nm' and e.descriptions[16]=='560 nm'
        for ds in (p,a,e):
            info['inputs'][Path(ds.name).name] = dict(crs=str(ds.crs),shape=ds.shape,
                   affine=list(ds.transform)[:6],bytes=Path(ds.name).stat().st_size)
        with rio.open(DATA/'SHIFT_RFL_20220420_vnir.tif') as origin:
            info['AV_source_order'] = origin.descriptions
            assert origin.descriptions[1:3] == ('552 nm', '673 nm') and a.count==4
        info['EMIT_minus_PS_grid_origin_m'] = [e.transform.c-p.transform.c,
                                                e.transform.f-p.transform.f]
        for band in BANDS:
            results = measure(band,p,a,e)
            allrows += results
            for key in PROFILES:
                for pair in PAIRS:
                    s=summary([v for v in results if v['pair']==pair],key)
                    stats.append(s)
                    print(band,key,pair,s['accepted'],'/',s['candidates'],
                          'dx dy RMS (m) RMS (px)',*[round(s[k],3) for k in
                          ('mean_x_m','mean_y_m','rmse_m','rmse_px')],flush=True)
    csvout('windows.csv',allrows)
    csvout('summary.csv',stats)
    (HERE/'settings.json').write_text(json.dumps(info, indent=2)+'\n')

if __name__=='__main__':
    main()
