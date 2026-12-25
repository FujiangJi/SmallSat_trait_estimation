"""Prepare daily HLS vegetation indices for 2022 and 2023 using Earth Engine."""
from __future__ import annotations

import study_paths as study
import os

# Use the PROJ data bundled with the active geospatial packages.
from pathlib import Path
# Prefer the projection database shipped with Rasterio when using binary wheels.
from importlib.util import find_spec
import pyproj
_bundle = Path(find_spec("rasterio").origin).parent / "proj_data"
if (_bundle / "proj.db").is_file():
    os.environ.pop("PROJ_LIB", None)
    os.environ["PROJ_DATA"] = str(_bundle)
else:
    os.environ.setdefault("PROJ_DATA", pyproj.datadir.get_data_dir())

import argparse
import csv
import glob
import json
import re
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

import ee
import fiona
import numpy as np
import rasterio
import requests
from rasterio.transform import Affine
from shapely.geometry import mapping, shape
from shapely.ops import unary_union

# ================================== CONFIG ====================================
SHP_DIR = str(study.WORK / 'redo_experiments/1_Temporal_mismatch/research_area')
SHP_PATH = None          # None -> auto-discover the single .shp inside SHP_DIR
OUT_DIR = str(study.WORK / 'redo_experiments/1_Temporal_mismatch/HLS_timeseries')

EE_PROJECT = os.environ.get("EE_PROJECT")

# Study windows (end date INCLUSIVE).
# Extended through July. The first pass ended 31 May and the best 2023 match to
# the 2022-04-20 AVIRIS-NG flight landed ON that boundary, which means the true
# optimum lay outside the window. EMIT has scenes over this site on 2023-05-28
# and 2023-06-01, so the June span is exactly where the actionable answer is.
DATE_WINDOWS = [
    ("2022-01-01", "2022-07-31"),
    ("2023-01-01", "2023-07-31"),
]

# Timezone used to assign an acquisition to a calendar date. HLS product IDs are
# named in UTC, so UTC keeps our filenames matching the granule names. Switch to
# "America/Los_Angeles" if you would rather group by local overpass day.
DATE_TZ = "UTC"

BUFFER_M = 0             # metres to expand the AOI polygon by; 0 = exact boundary

# ---- output grid ----
# None -> use the shapefile's own CRS. The research area is stored in EPSG:32611
# and so are EMIT_*_clipped.tif, PlanetScope_*_clipped_resampled.tif and
# SHIFT_*_clipped.tif, so 32611 keeps this stack co-registered with the paper's
# rasters. The site actually sits in UTM zone 10 (tile T10SGD, EPSG:32610), so one
# reprojection happens on the way out; matching the existing rasters is worth it.
EXPORT_CRS = None
SCALE = 30               # HLS native resolution (m). Do not change without reason.
SNAP_TO_NATIVE_GRID = True   # snap to the HLS tile grid when the CRS already matches
RESAMPLING = "nearest"   # "nearest" keeps original values and clean mask edges;
                         # "bilinear"/"bicubic" smooth across the 32610->32611 shift

# Acquisition dates of the imagery the mismatch is being argued about. Purely
# for reporting: each inventory row gets its offset in days to the nearest one.
REFERENCE_DATES = {
    "SHIFT_airborne": "2022-04-20",
    "EMIT_PlanetScope": "2023-04-22",
}

# ---- masking ----
# Fmask bits (HLS v2.0). Bit 0 (cirrus) is documented as "reserved, not used" in
# v002 but costs nothing to test. Bit 5 (water) is left alone because WorldCover
# already removes water; flip it on only if you want an extra safety net.
MASK_CIRRUS = True       # bit 0
MASK_CLOUD = True        # bit 1
MASK_ADJACENT = True     # bit 2
MASK_SHADOW = True       # bit 3
MASK_SNOW_ICE = True     # bit 4
MASK_WATER_FLAG = False  # bit 5
MASK_HIGH_AEROSOL = False  # bits 6-7 == 3 ; aggressive, off by default

# ESA WorldCover v100 (2020) classes kept as "vegetation".
#   10 tree | 20 shrub | 30 grass | 40 crop | 50 built | 60 bare | 70 snow
#   80 water | 90 herbaceous wetland | 95 mangrove | 100 moss/lichen
VEG_CLASSES = [10, 20, 30, 40]
VEG_FRACTION_MIN = 0.5   # keep a 30 m pixel only if >= this share of its 10 m
                         # WorldCover pixels are vegetated. 0 -> nearest-neighbour.

# ---- scene pre-filter ----
# Deliberately permissive: a mostly-cloudy date is still evidence for the temporal
# mismatch argument. Per-date usable fraction is recorded in the CSV instead.
MAX_SCENE_CLOUD = 90     # drop granules with CLOUD_COVERAGE above this (%)
MIN_VALID_FRACTION = 0.01  # skip WRITING a raster if < this share of vegetated AOI
                           # pixels survive masking (the date still appears in the CSV)

# ---- contents ----
INDEX_BANDS = ["NDVI", "EVI", "NDWI", "NDMI", "NDRE", "DMCI"]
# EE writes masked pixels into a GeoTIFF's internal mask, not as NaN, and
# ds.read() then returns whatever raw value sits underneath -- 0 for much of the
# scene, which is a perfectly legal index value. So masked pixels are explicitly
# filled with a sentinel that clamped indices can never take, and converted to
# NaN after download. Do not set this inside [-1, 1].
NODATA = -9999.0
INCLUDE_REFLECTANCE = False   # also write blue/green/red/rededge/nir/swir1/swir2
CLAMP_INDICES = True          # clip all indices to [-1, 1]; tames EVI blow-ups where
                              # the denominator approaches zero

# Reducer used where several granules cover the same pixel on the same date.
#   "mosaic" - last granule on top (standard HLS practice)
#   "median" / "mean" - blend overlaps; slightly smoother across L30/S30 seams
SAME_DATE_REDUCER = "mosaic"

# ---- reflectance scaling ----
# HLS stores int16 DN; true reflectance = DN * REF_SCALE_FACTOR (0.0001).
# "auto" probes one granule at start-up, prints the decision, then uses one fixed
# value for the whole run. Set to a float to pin it explicitly.
REFL_SCALE = "auto"

# ---- download ----
MAX_REQUEST_BYTES = 32 * 1024 * 1024   # getDownloadURL ceiling (~48 MB); stay under
N_WORKERS = 4            # parallel downloads; EE throttles above ~10
MAX_RETRIES = 5
STATS_CHUNK = 15         # dates per server-side statistics request
OVERWRITE = False
# ==============================================================================

# HLS band -> role. HLS L30 and S30 are already cross-calibrated; S30's B8A (narrow
# NIR, 865 nm) is the one bandpass-adjusted to match Landsat's B5, so B8A is used
# rather than the broad B8.
L30_BANDS = {"blue": "B2", "green": "B3", "red": "B4",
             "nir": "B5", "swir1": "B6", "swir2": "B7"}
S30_BANDS = {"blue": "B2", "green": "B3", "red": "B4", "rededge": "B5",
             "nir": "B8A", "swir1": "B11", "swir2": "B12"}
OPTICAL = ["blue", "green", "red", "rededge", "nir", "swir1", "swir2"]

_print_lock = Lock()


def log(*a):
    with _print_lock:
        print(*a, flush=True)


# ------------------------------- Earth Engine ---------------------------------
def init_ee(authenticate=False, project=None):
    if authenticate:
        ee.Authenticate()
    project = project or os.environ.get("EE_PROJECT")
    if not project:
        raise ValueError("Use --project or set EE_PROJECT to your Earth Engine project ID.")
    ee.Initialize(project=project)
    ee.Number(1).getInfo()


def resolve_shp_path():
    if SHP_PATH:
        return SHP_PATH
    hits = sorted(glob.glob(os.path.join(SHP_DIR, "*.shp")))
    if not hits:
        sys.exit("No .shp found in {}".format(SHP_DIR))
    if len(hits) > 1:
        log("WARNING: {} shapefiles in {}; using {}".format(
            len(hits), SHP_DIR, os.path.basename(hits[0])))
    return hits[0]


def load_aoi():
    """Read the research-area shapefile with fiona/shapely and hand it to EE in its native projected CRS, unreprojected."""
    path = resolve_shp_path()
    with fiona.open(path) as src:
        geoms = [shape(f["geometry"]) for f in src]
        epsg = None
        try:
            epsg = src.crs.to_epsg()
        except Exception:
            pass
        crs_str = "EPSG:{}".format(epsg) if epsg else src.crs_wkt

    geom = unary_union(geoms)
    if BUFFER_M:
        geom = geom.buffer(BUFFER_M)

    # json round-trip turns shapely's coordinate tuples into lists for EE.
    gj = json.loads(json.dumps(mapping(geom)))
    # geodesic=False: the coordinates are projected metres, not lon/lat.
    aoi = ee.Geometry(gj, proj=ee.Projection(crs_str), geodesic=False)
    log("AOI: {}  |  CRS {}  |  bounds {}  |  {:.1f} km2".format(
        os.path.basename(path), crs_str,
        tuple(round(v, 1) for v in geom.bounds), geom.area / 1e6))

    ring = aoi.bounds(1, "EPSG:4326").getInfo()["coordinates"][0]
    lons = [c[0] for c in ring]
    lats = [c[1] for c in ring]
    lonlat = (min(lons), min(lats), max(lons), max(lats))
    log("     lon/lat bounds: {:.4f}, {:.4f} .. {:.4f}, {:.4f}".format(*lonlat))
    return aoi, geom, crs_str, lonlat


# ------------------------------- HLS ingestion --------------------------------
def fmask_keep(img):
    """1 where the pixel is clear. Fmask bits: 0 cirrus, 1 cloud, 2 adjacent to
    cloud/shadow, 3 cloud shadow, 4 snow/ice, 5 water, 6-7 aerosol level."""
    qa = img.select("Fmask")
    bits = 0
    for on, bit in ((MASK_CIRRUS, 0), (MASK_CLOUD, 1), (MASK_ADJACENT, 2),
                    (MASK_SHADOW, 3), (MASK_SNOW_ICE, 4), (MASK_WATER_FLAG, 5)):
        if on:
            bits |= 1 << bit
    # Seeded from qa, not ee.Image.constant -- a constant carries EE's default
    # 1-degree WGS84 projection and would drag the computation off the HLS grid.
    keep = qa.bitwiseAnd(bits).eq(0)
    if MASK_HIGH_AEROSOL:
        keep = keep.And(qa.rightShift(6).bitwiseAnd(3).neq(3))
    return keep.rename("clear")


def _prep(img, band_map, sensor, refl_scale):
    """Scale to reflectance, rename to roles, apply Fmask. Missing roles (red-edge
    on L30) become a fully-masked band so every image carries the same schema."""
    out = []
    for role in OPTICAL:
        if role in band_map:
            out.append(img.select(band_map[role]).multiply(refl_scale).rename(role))
        else:
            ref = img.select(band_map["red"]).multiply(0)
            out.append(ref.updateMask(ref).rename(role))   # mask value 0 -> all masked
    sr = ee.Image.cat(out).float().updateMask(fmask_keep(img))
    t = ee.Date(img.get("system:time_start"))
    # copyProperties(source) copies every non-system property; naming them
    # explicitly would break on L30, which carries no MGRS_TILE_ID.
    return ee.Image(sr.copyProperties(img)).set(
        "system:time_start", img.get("system:time_start"),
        "sensor", sensor,
        "date", t.format("YYYY-MM-dd", DATE_TZ))


def hls_collection(aoi, start, end_exclusive, refl_scale, tfilter):
    cf = ee.Filter.lte("CLOUD_COVERAGE", MAX_SCENE_CLOUD)
    l30 = (ee.ImageCollection("NASA/HLS/HLSL30/v002")
           .filterBounds(aoi).filterDate(start, end_exclusive)
           .filter(tfilter).filter(cf)
           .map(lambda i: _prep(i, L30_BANDS, "L30", refl_scale)))
    s30 = (ee.ImageCollection("NASA/HLS/HLSS30/v002")
           .filterBounds(aoi).filterDate(start, end_exclusive)
           .filter(tfilter).filter(cf)
           .map(lambda i: _prep(i, S30_BANDS, "S30", refl_scale)))
    out = ee.ImageCollection(l30.merge(s30))
    if RESAMPLING and RESAMPLING != "nearest":
        out = out.map(lambda i: i.resample(RESAMPLING))
    return out


def probe_refl_scale(aoi, tfilter):
    """Decide the reflectance multiplier once, from real data, and say so."""
    if REFL_SCALE != "auto":
        log("Reflectance scale: {} (pinned in config)".format(REFL_SCALE))
        return float(REFL_SCALE)

    start, end = DATE_WINDOWS[0]
    probe = (ee.ImageCollection("NASA/HLS/HLSS30/v002")
             .filterBounds(aoi).filterDate(start, _plus_one_day(end))
             .filter(tfilter)                      # else .first() may be a Fiji tile
             .sort("CLOUD_COVERAGE").first())
    try:
        stats = (probe.select(["B4", "B8A"])
                 .reduceRegion(ee.Reducer.median(), aoi, 120,
                               maxPixels=1e9, bestEffort=True)
                 .getInfo())
        nir = stats.get("B8A")
    except Exception as exc:
        log("Reflectance scale: probe failed ({}); assuming 0.0001."
            .format(str(exc)[:120]))
        return 1e-4
    if nir is None:
        log("Reflectance scale: could not probe; assuming 0.0001 (HLS int16 DN).")
        return 1e-4
    scale = 1e-4 if nir > 2.0 else 1.0
    log("Reflectance scale: median raw NIR = {:.4g}  ->  using {:g}".format(nir, scale))
    return scale


# --------------------------------- indices ------------------------------------
def add_indices(img):
    b = {r: img.select(r) for r in OPTICAL}

    ndvi = img.normalizedDifference(["nir", "red"]).rename("NDVI")
    evi = img.expression(
        "2.5 * (nir - red) / (nir + 6*red - 7.5*blue + 1)", b).rename("EVI")
    ndwi = img.normalizedDifference(["green", "nir"]).rename("NDWI")
    ndmi = img.normalizedDifference(["nir", "swir1"]).rename("NDMI")
    ndre = img.normalizedDifference(["nir", "rededge"]).rename("NDRE")
    dmci = img.normalizedDifference(["swir1", "swir2"]).rename("DMCI")

    out = ee.Image.cat([ndvi, evi, ndwi, ndmi, ndre, dmci]).select(INDEX_BANDS)
    if CLAMP_INDICES:
        out = out.clamp(-1, 1)
    if INCLUDE_REFLECTANCE:
        out = out.addBands(img.select(OPTICAL))
    return out.float()


def out_band_names():
    return list(INDEX_BANDS) + (list(OPTICAL) if INCLUDE_REFLECTANCE else [])


# ------------------------------ vegetation mask -------------------------------
def veg_mask(crs, transform):
    """Binary vegetation mask on the OUTPUT grid, from ESA WorldCover v100 (10 m).
    Aggregating before thresholding keeps mixed 30 m pixels out of the time series."""
    wc = ee.ImageCollection("ESA/WorldCover/v100").first().select("Map")
    veg = wc.remap(VEG_CLASSES, [1] * len(VEG_CLASSES), 0).rename("veg")
    if VEG_FRACTION_MIN and VEG_FRACTION_MIN > 0:
        frac = (veg.reduceResolution(ee.Reducer.mean(), maxPixels=1024)
                   .reproject(crs=crs, crsTransform=list(transform)))
        return frac.gte(VEG_FRACTION_MIN)
    return veg.reproject(crs=crs, crsTransform=list(transform)).gt(0)


# ------------------------------- output grid ----------------------------------
def _proj_epsg(proj):
    """EPSG code for an EE projection dict.

    HLS granules come back as bare WKT ("Unknown datum based upon the WGS 84
    ellipsoid") with no EPSG authority, so proj["crs"] is simply absent and a
    naive .get("crs") yields None. Recover the UTM zone from the WKT's central
    meridian and false northing instead.
    """
    if proj.get("crs"):
        return proj["crs"]
    wkt = proj.get("wkt") or ""
    if "Transverse_Mercator" not in wkt:
        return None
    cm = re.search(r'PARAMETER\["central_meridian",\s*(-?[\d.]+)\]', wkt)
    fn = re.search(r'PARAMETER\["false_northing",\s*(-?[\d.]+)\]', wkt)
    if not cm:
        return None
    zone = int(round((float(cm.group(1)) + 183) / 6))
    if not 1 <= zone <= 60:
        return None
    south = bool(fn and float(fn.group(1)) != 0)
    return "EPSG:{}".format((32700 if south else 32600) + zone)


def build_grid(aoi, geom, aoi_crs, tfilter):
    """Output CRS / affine / size.

    The output CRS is ALWAYS the configured one (EXPORT_CRS, else the shapefile's).
    It is never taken from the data: .first() previously handed back a UTM zone 1
    granule and the whole grid silently moved to EPSG:32601, which then blew up as
    "Reprojection output too large". The native projection is consulted only to
    snap the pixel origin, and only when it already matches the output CRS.
    """
    crs = EXPORT_CRS or aoi_crs
    ox, oy = 0.0, 0.0

    if SNAP_TO_NATIVE_GRID:
        try:
            ref = (ee.ImageCollection("NASA/HLS/HLSS30/v002")
                   .filterBounds(aoi).filterDate(DATE_WINDOWS[0][0],
                                                 _plus_one_day(DATE_WINDOWS[-1][1]))
                   .filter(tfilter).first())
            proj = ref.select("B4").projection().getInfo()
            native_crs, tr = _proj_epsg(proj), proj.get("transform")
            if native_crs == crs and tr:
                ox, oy = tr[2], tr[5]
                log("Grid snapped to the native HLS tile origin ({}, {}) in {} "
                    "-- no resampling.".format(ox, oy, crs))
            else:
                log("Native HLS projection is {}, output is {}: pixels will be "
                    "reprojected ({}). This keeps the stack aligned with the "
                    "EMIT/PlanetScope/SHIFT rasters, which are all {}."
                    .format(native_crs, crs, RESAMPLING, crs))
        except Exception as exc:
            log("Could not read the native HLS projection ({}); "
                "using an unsnapped grid.".format(str(exc)[:120]))

    minx, miny, maxx, maxy = geom.bounds
    x0 = ox + math.floor((minx - ox) / SCALE) * SCALE
    y1 = oy + math.ceil((maxy - oy) / SCALE) * SCALE
    width = int(math.ceil((maxx - x0) / SCALE))
    height = int(math.ceil((y1 - miny) / SCALE))
    transform = (SCALE, 0.0, x0, 0.0, -SCALE, y1)

    log("Output grid: {} | {} x {} px @ {} m | origin ({}, {})".format(
        crs, width, height, SCALE, x0, y1))
    return crs, transform, width, height


def _nearest_reference(datestr):
    """(label, signed day offset) for the closest REFERENCE_DATES entry.
    Negative = this acquisition precedes the reference."""
    import datetime as _dt
    if not REFERENCE_DATES:
        return None, None
    d = _dt.datetime.strptime(datestr, "%Y-%m-%d").date()
    best, best_off = None, None
    for label, ref in REFERENCE_DATES.items():
        off = (d - _dt.datetime.strptime(ref, "%Y-%m-%d").date()).days
        if best_off is None or abs(off) < abs(best_off):
            best, best_off = label, off
    return best, best_off


def _plus_one_day(datestr):
    """DATE_WINDOWS ends are inclusive; EE filterDate ends are exclusive."""
    import datetime as _dt
    d = _dt.datetime.strptime(datestr, "%Y-%m-%d") + _dt.timedelta(days=1)
    return d.strftime("%Y-%m-%d")


# ------------------------------- date inventory -------------------------------
_MGRS_BANDS = "CDEFGHJKLMNPQRSTUVWX"   # 8 deg each from -80; X is 12 deg


def _mgrs_zone_band(tile):
    """'T10SGD' -> (10, 'S'); None if it is not an MGRS tile id."""
    m = re.match(r"T(\d{2})([C-HJ-NP-X])[A-Z]{2}$", tile)
    return (int(m.group(1)), m.group(2)) if m else None


def _band_lat_range(letter):
    i = _MGRS_BANDS.index(letter)
    lo = -80 + 8 * i
    return lo, (84 if letter == "X" else lo + 8)


def plausible_tiles(tiles, lonlat_bounds, slack_deg=1.0):
    """Screen out HLS granules that filterBounds matches by mistake.

    Granules whose WGS84 footprint crosses the antimeridian are represented as
    spanning every longitude, so EE reports them as intersecting ANY aoi: a
    filterBounds over this California site also returns Fiji (T01KAA), Siberia
    (T60WWE) and Arctic tiles. Left in, they inflate the granule counts and -- via
    .first() -- hand build_grid a UTM zone 1 projection.

    The MGRS tile id encodes the UTM zone and the latitude band exactly, so the
    check is pure arithmetic on the id and costs no EE calls.
    """
    west, south, east, north = lonlat_bounds
    zmin = int((west + 180) // 6) + 1
    zmax = int((east + 180) // 6) + 1
    # +/-1 zone: Sentinel-2 tiles deliberately overlap zone boundaries
    if zmax >= zmin:
        span = range(zmin - 1, zmax + 2)
    else:
        # the AOI itself straddles the antimeridian -> the zone range wraps
        span = list(range(zmin - 1, 62)) + list(range(0, zmax + 2))
    zones = {((z - 1) % 60) + 1 for z in span}

    keep, drop = set(), set()
    for t in tiles:
        zb = _mgrs_zone_band(t)
        if zb is None:
            drop.add(t)
            continue
        zone, band = zb
        lo, hi = _band_lat_range(band)
        if zone in zones and hi >= south - slack_deg and lo <= north + slack_deg:
            keep.add(t)
        else:
            drop.add(t)
    return sorted(keep), sorted(drop)


def tile_filter(tiles):
    """Server-side filter restricting a collection to the given MGRS tiles.
    GEE ids look like 'T10SGD_20220518T221951' for both L30 and S30."""
    subs = [ee.Filter.stringStartsWith("system:index", t + "_") for t in tiles]
    return subs[0] if len(subs) == 1 else ee.Filter.Or(subs)


def resolve_tiles(aoi, lonlat_bounds):
    """Which MGRS tiles genuinely cover the AOI, plus the filter that enforces it."""
    start, end = DATE_WINDOWS[0][0], _plus_one_day(DATE_WINDOWS[-1][1])
    found = set()
    for cid in ("NASA/HLS/HLSL30/v002", "NASA/HLS/HLSS30/v002"):
        ids = (ee.ImageCollection(cid).filterBounds(aoi).filterDate(start, end)
               .aggregate_array("system:index").getInfo())
        for i in ids:
            m = re.match(r"(T\d{2}[A-Z]{3})_", i)
            if m:
                found.add(m.group(1))
    keep, drop = plausible_tiles(found, lonlat_bounds)
    if not keep:
        sys.exit("No MGRS tile covers the AOI -- check the shapefile/CRS.")
    log("MGRS tiles over the AOI: {}".format(", ".join(keep)))
    if drop:
        log("  dropped {} tile(s) that filterBounds matched across the "
            "antimeridian: {}{}".format(
                len(drop), ", ".join(drop[:6]), " ..." if len(drop) > 6 else ""))
    return keep, tile_filter(keep)


def _tile_from_gid(gid):
    """HLS granule ids embed the MGRS tile, e.g. HLS.L30.T10SFG.2022004T183501.v2.0.
    L30 granules carry no MGRS_TILE_ID property, so recover it from the id."""
    m = re.search(r"T\d{2}[A-Z]{3}", gid or "")
    return m.group(0) if m else ""


def scene_inventory(aoi, tfilter):
    """Granule-level metadata, folded into one record per acquisition date.

    Note: ImageCollection.map() must return an Image, so metadata is pulled with
    aggregate_array rather than by mapping to Features. Every property is given a
    non-null default first -- aggregate_array silently drops nulls, which would
    otherwise misalign the parallel lists (L30 has no MGRS_TILE_ID).
    """
    rows = {}

    def tag(i):
        t = ee.Date(i.get("system:time_start"))
        return i.set({
            "_date": t.format("YYYY-MM-dd", DATE_TZ),
            "_cloud": ee.Number(ee.Algorithms.If(
                i.get("CLOUD_COVERAGE"), i.get("CLOUD_COVERAGE"), -1)),
            "_tile": ee.String(ee.Algorithms.If(
                i.get("MGRS_TILE_ID"), i.get("MGRS_TILE_ID"), "")),
            "_gid": ee.String(i.get("system:index")),
        })

    for start, end in DATE_WINDOWS:
        end_x = _plus_one_day(end)
        for cid, sensor in (("NASA/HLS/HLSL30/v002", "L30"),
                            ("NASA/HLS/HLSS30/v002", "S30")):
            coll = (ee.ImageCollection(cid).filterBounds(aoi)
                    .filterDate(start, end_x)
                    .filter(tfilter)
                    .filter(ee.Filter.lte("CLOUD_COVERAGE", MAX_SCENE_CLOUD))
                    .map(tag))
            info = ee.Dictionary({
                "date": coll.aggregate_array("_date"),
                "cloud": coll.aggregate_array("_cloud"),
                "tile": coll.aggregate_array("_tile"),
                "gid": coll.aggregate_array("_gid"),
            }).getInfo()

            n = len(info["date"])
            log("  {} {}..{}: {} granules".format(sensor, start, end, n))
            for k in range(n):
                date = info["date"][k]
                r = rows.setdefault(date, {
                    "date": date, "n_L30": 0, "n_S30": 0,
                    "tiles": set(), "clouds": [], "granules": []})
                r["n_" + sensor] += 1
                gid = info["gid"][k]
                tile = info["tile"][k] or _tile_from_gid(gid)
                if tile:
                    r["tiles"].add(tile)
                if info["cloud"][k] is not None and info["cloud"][k] >= 0:
                    r["clouds"].append(float(info["cloud"][k]))
                r["granules"].append(gid)

    for r in rows.values():
        sens = [s for s in ("L30", "S30") if r["n_" + s]]
        r["sensors"] = "+".join(sens)
        r["has_rededge"] = r["n_S30"] > 0
        r["scene_cloud_mean"] = (round(sum(r["clouds"]) / len(r["clouds"]), 2)
                                 if r["clouds"] else None)
        r["tiles"] = ",".join(sorted(r["tiles"]))
        r["granules"] = ";".join(sorted(r["granules"]))
        r.pop("clouds")
    return [rows[d] for d in sorted(rows)]


def per_date_valid_fraction(aoi, crs, transform, dates, refl_scale, tfilter):
    """Share of vegetated AOI pixels that survive cloud masking, per date, plus a
    mean NDVI. This is the column the temporal-mismatch argument rests on."""
    vmask = veg_mask(crs, transform)

    veg_total = (vmask.selfMask().rename("veg")
                 .reduceRegion(ee.Reducer.count(), aoi, crs=crs,
                               crsTransform=list(transform), maxPixels=1e10)
                 .get("veg"))
    veg_total = ee.Number(veg_total).getInfo()
    log("Vegetated pixels inside AOI (WorldCover {} @ >= {:.0%}): {}".format(
        VEG_CLASSES, VEG_FRACTION_MIN, veg_total))
    if not veg_total:
        sys.exit("No vegetated pixels in the AOI -- check VEG_CLASSES / the shapefile.")

    start_all, end_all = DATE_WINDOWS[0][0], _plus_one_day(DATE_WINDOWS[-1][1])
    coll = hls_collection(aoi, start_all, end_all, refl_scale, tfilter).map(
        lambda i: i.updateMask(vmask))

    def one(datestr):
        d = ee.String(datestr)
        sub = coll.filter(ee.Filter.eq("date", d))
        ndvi = _reduce_same_date(
            sub.map(lambda i: i.normalizedDifference(["nir", "red"]).rename("NDVI")))
        stats = (ndvi.reduceRegion(
            ee.Reducer.count().combine(ee.Reducer.mean(), "", True),
            aoi, crs=crs, crsTransform=list(transform), maxPixels=1e10))
        return ee.Feature(None, {"date": d,
                                 "n_valid": stats.get("NDVI_count"),
                                 "ndvi_mean": stats.get("NDVI_mean")})

    out = {}
    for i in range(0, len(dates), STATS_CHUNK):
        chunk = dates[i:i + STATS_CHUNK]
        fc = ee.FeatureCollection(ee.List(chunk).map(lambda d: one(d)))
        for attempt in range(MAX_RETRIES):
            try:
                got = fc.getInfo().get("features", [])
                break
            except Exception as exc:
                if attempt == MAX_RETRIES - 1:
                    log("  stats chunk {} failed: {}".format(i, str(exc)[:160]))
                    got = []
                else:
                    time.sleep(2 ** attempt)
        for f in got:
            p = f["properties"]
            n = p.get("n_valid") or 0
            out[p["date"]] = {
                "n_valid_px": int(n),
                "valid_fraction": round(n / veg_total, 4),
                "ndvi_mean": (round(p["ndvi_mean"], 4)
                              if p.get("ndvi_mean") is not None else None),
            }
        log("  usable-fraction stats {}/{}".format(min(i + STATS_CHUNK, len(dates)),
                                                   len(dates)))
    return out, veg_total


def _reduce_same_date(coll):
    """Collapse the granules of one date into one image.

    Always call this on a collection of already-computed INDEX images, never on
    reflectance. mosaic() composites band by band, so reducing reflectance first
    would let one output pixel draw nir from an L30 granule and rededge from an
    S30 granule -- NDRE would then straddle two sensors inside a single ratio.
    """
    if SAME_DATE_REDUCER == "median":
        return coll.median()
    if SAME_DATE_REDUCER == "mean":
        return coll.mean()
    return coll.mosaic()


# --------------------------------- download -----------------------------------
def _fetch(image, bands, crs, transform, win):
    """One getDownloadURL request for a window (col_off, row_off, w, h) -> ndarray."""
    col, row, w, h = win
    tr = [transform[0], transform[1], transform[2] + col * SCALE,
          transform[3], transform[4], transform[5] - row * SCALE]
    params = {"bands": bands, "crs": crs, "crs_transform": tr,
              "dimensions": [w, h], "format": "GEO_TIFF", "filePerBand": False}
    last = None
    for attempt in range(MAX_RETRIES):
        try:
            url = image.getDownloadURL(params)
            resp = requests.get(url, timeout=600)
            resp.raise_for_status()
            with rasterio.MemoryFile(resp.content) as mem, mem.open() as ds:
                return ds.read().astype("float32")
        except Exception as exc:
            last = exc
            time.sleep(min(2 ** attempt, 30))
    raise RuntimeError("download failed after {} tries: {}".format(
        MAX_RETRIES, str(last)[:300]))


def _windows(width, height, n_bands):
    """Split the grid into requests that stay under MAX_REQUEST_BYTES."""
    max_px = max(1, MAX_REQUEST_BYTES // (n_bands * 4))
    if width * height <= max_px:
        return [(0, 0, width, height)]
    rows = max(1, min(height, max_px // max(1, width)))
    return [(0, r, width, min(rows, height - r)) for r in range(0, height, rows)]


def download_date(image, bands, crs, transform, width, height, out_path):
    wins = _windows(width, height, len(bands))
    arr = np.full((len(bands), height, width), np.nan, dtype="float32")
    for win in wins:
        col, row, w, h = win
        arr[:, row:row + h, col:col + w] = _fetch(image, bands, crs, transform, win)

    # EE's mask does not survive ds.read(); the sentinel does.
    arr[arr == NODATA] = np.nan
    valid = float(np.isfinite(arr[0]).mean())

    tmp = out_path + ".part"
    with rasterio.open(
            tmp, "w", driver="GTiff", height=height, width=width, count=len(bands),
            dtype="float32", crs=crs, transform=Affine.from_gdal(*_to_gdal(transform)),
            nodata=np.nan, compress="deflate", predictor=3, tiled=True,
            blockxsize=256, blockysize=256) as dst:
        dst.write(arr)
        dst.descriptions = tuple(bands)
    os.replace(tmp, out_path)
    return len(wins), valid


def _to_gdal(t):
    # our transform is (a, b, c, d, e, f) == GDAL (c, a, b, f, d, e)
    return (t[2], t[0], t[1], t[5], t[3], t[4])


# ----------------------------------- main -------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--authenticate", action="store_true",
                    help="run the interactive EE authorisation flow first")
    ap.add_argument("--inventory-only", action="store_true",
                    help="write scene_inventory.csv and stop (no rasters)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--limit", type=int, default=None,
                    help="only process the first N dates (smoke test)")
    ap.add_argument("--workers", type=int, default=N_WORKERS)
    ap.add_argument("--project", default=None,
                    help="EE Cloud project id (overrides EE_PROJECT), "
                         "e.g. my-project-id")
    args = ap.parse_args()
    overwrite = args.overwrite or OVERWRITE

    init_ee(args.authenticate, args.project)
    aoi, geom, aoi_crs, lonlat = load_aoi()
    tiles, tfilter = resolve_tiles(aoi, lonlat)
    refl_scale = probe_refl_scale(aoi, tfilter)
    crs, transform, width, height = build_grid(aoi, geom, aoi_crs, tfilter)

    idx_dir = os.path.join(OUT_DIR, "indices")
    os.makedirs(idx_dir, exist_ok=True)

    log("\nScanning granules...")
    inv = scene_inventory(aoi, tfilter)
    if not inv:
        sys.exit("No HLS granules found for the AOI and date windows.")
    dates = [r["date"] for r in inv]
    if args.limit:
        dates = dates[:args.limit]
        inv = inv[:args.limit]
    log("{} distinct acquisition dates.".format(len(dates)))

    log("\nComputing per-date usable-pixel fractions...")
    frac, veg_total = per_date_valid_fraction(
        aoi, crs, transform, dates, refl_scale, tfilter)

    n_unknown = 0
    for r in inv:
        if r["date"] in frac:
            r.update(frac[r["date"]])
        else:
            # stats request failed for this date -- unknown, not empty
            r.update({"n_valid_px": None, "valid_fraction": None, "ndvi_mean": None})
            n_unknown += 1
        r["veg_px_total"] = veg_total
        near, off = _nearest_reference(r["date"])
        r["nearest_reference"] = near
        r["days_from_reference"] = off
    if n_unknown:
        log("WARNING: usable-fraction unknown for {} date(s) (stats request "
            "failed); they will be downloaded anyway.".format(n_unknown))

    csv_path = os.path.join(OUT_DIR, "scene_inventory.csv")
    cols = ["date", "sensors", "n_L30", "n_S30", "has_rededge", "tiles",
            "scene_cloud_mean", "veg_px_total", "n_valid_px", "valid_fraction",
            "ndvi_mean", "nearest_reference", "days_from_reference", "granules"]
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in inv:
            w.writerow(r)
    log("Wrote {}".format(csv_path))

    usable = [r for r in inv
              if r["valid_fraction"] is None
              or r["valid_fraction"] >= MIN_VALID_FRACTION]
    log("{}/{} dates clear MIN_VALID_FRACTION={:.0%}".format(
        len(usable), len(inv), MIN_VALID_FRACTION))
    if args.inventory_only:
        return

    # ---- build and download one raster per usable date ----
    start_all, end_all = DATE_WINDOWS[0][0], _plus_one_day(DATE_WINDOWS[-1][1])
    coll = hls_collection(aoi, start_all, end_all, refl_scale, tfilter)
    vmask = veg_mask(crs, transform)
    bands = out_band_names()

    jobs = []
    for r in usable:
        out_path = os.path.join(idx_dir, "HLS_indices_{}.tif".format(r["date"]))
        if os.path.exists(out_path) and not overwrite:
            log("  [exists] {}".format(os.path.basename(out_path)))
            continue
        jobs.append((r, out_path))

    log("\nDownloading {} rasters with {} workers -> {}".format(
        len(jobs), args.workers, idx_dir))

    def run(job):
        r, out_path = job
        sub = coll.filter(ee.Filter.eq("date", r["date"]))
        # indices per granule, THEN mosaic -- see _reduce_same_date docstring
        img = (_reduce_same_date(sub.map(add_indices))
               .updateMask(vmask).clip(aoi)
               .unmask(NODATA, False))   # sameFootprint=False -> fill outside too
        n_win, cover = download_date(img, bands, crs, transform, width, height, out_path)
        return r["date"], r["sensors"], n_win, cover

    ok = fail = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run, j): j for j in jobs}
        for n, fut in enumerate(as_completed(futs), 1):
            r, out_path = futs[fut]
            try:
                date, sensors, n_win, cover = fut.result()
                ok += 1
                log("  [{}/{}] {}  {:<7} {:>5.1%} valid  ({} req)".format(
                    n, len(jobs), date, sensors, cover, n_win))
            except Exception as exc:
                fail += 1
                log("  [{}/{}] {}  FAILED: {}".format(
                    n, len(jobs), r["date"], str(exc)[:200]))
                if os.path.exists(out_path + ".part"):
                    os.remove(out_path + ".part")

    log("\nDone. {} written, {} failed. Rasters: {}".format(ok, fail, idx_dir))
    log("Band order: {}".format(", ".join(bands)))
    log("NDRE is populated only where HLSS30 contributed -- see has_rededge in the CSV.")


if __name__ == "__main__":
    main()
