"""Prepare daily Sentinel-2 vegetation indices for 2022 and 2023 using Earth Engine."""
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
OUT_DIR = str(study.WORK / 'redo_experiments/1_Temporal_mismatch/S2_timeseries')
FILE_PREFIX = "S2_indices_"

EE_PROJECT = os.environ.get("EE_PROJECT")

# Study windows (end date INCLUSIVE). Same as the HLS run so the stacks line up.
DATE_WINDOWS = [
    ("2022-01-01", "2022-07-31"),
    ("2023-01-01", "2023-07-31"),
]

# Sentinel-2 product ids and system:index are named in UTC; grouping by UTC keeps
# filenames matching the granule names. Local overpass is ~10:40 PST, so UTC and
# local calendar dates coincide here anyway.
DATE_TZ = "UTC"

BUFFER_M = 0             # metres to expand the AOI polygon by; 0 = exact boundary

# ---- output grid ----
# None -> the shapefile's CRS (EPSG:32611), which matches EMIT/PlanetScope/SHIFT
# rasters. The site's S2 tile (T10SGD) is EPSG:32610, so one reprojection happens.
EXPORT_CRS = None
SCALE = 20               # m; native for B5/B8A/B11/B12
SNAP_TO_NATIVE_GRID = True   # snap pixel origin to the S2 tile grid IF the CRS matches
RESAMPLING = "nearest"   # resampling used for the 32610 -> 32611 reprojection
AGGREGATE_10M = True     # mean-aggregate B2/B3/B4 (10 m) to 20 m before indices;
                         # False -> EE picks the nearest 10 m sample (noisier)

# Acquisition dates of the imagery the mismatch is being argued about (reporting only)
REFERENCE_DATES = {
    "SHIFT_airborne": "2022-04-20",
    "EMIT_PlanetScope": "2023-04-22",
}

# ---- cloud masking ----
# "csplus"      Cloud Score+ only (recommended by Google for S2 L2A)
# "scl"         L2A scene classification only
# "csplus+scl"  both (default: Cloud Score+ handles cloud/shadow/haze, SCL adds
#               snow and saturated/defective pixels)
CLOUD_MASK = "csplus+scl"
CS_BAND = "cs_cdf"       # "cs" is stricter on haze; "cs_cdf" is the usual choice
CS_THRESHOLD = 0.60      # keep pixels with cs_cdf >= this (Google suggests 0.50-0.65)
# SCL classes to DROP: 1 saturated/defective, 2 dark area, 3 cloud shadow,
# 8 cloud medium prob, 9 cloud high prob, 10 thin cirrus, 11 snow/ice.
# 6 (water) is left to WorldCover; add it here for an extra safety net.
SCL_DROP = [1, 2, 3, 8, 9, 10, 11]

# ESA WorldCover v100 (2020) classes kept as "vegetation".
VEG_CLASSES = [10, 20, 30, 40]
VEG_FRACTION_MIN = 0.5   # keep a 20 m pixel only if >= this share of its 10 m
                         # WorldCover pixels are vegetated. 0 -> nearest-neighbour.

# ---- scene pre-filter ----
MAX_SCENE_CLOUD = 90     # drop granules with CLOUDY_PIXEL_PERCENTAGE above this
MIN_VALID_FRACTION = 0.01  # skip WRITING a raster if < this share of vegetated AOI
                           # pixels survive masking (the date still appears in the CSV)

# ---- contents ----
INDEX_BANDS = ["NDVI", "EVI", "NDWI", "NDMI", "NDRE", "DMCI"]
EXTRA_INDICES = []       # e.g. ["CIRE"]; appended AFTER the six standard bands so the
                         # first six stay identical to the HLS product
NODATA = -9999.0         # EE masks do not survive ds.read(); a sentinel does
INCLUDE_REFLECTANCE = False   # also write the reflectance bands
CLAMP_INDICES = True          # clip normalized-difference indices and EVI to [-1, 1]

# Reducer where several granules (two tiles, two orbits) cover a pixel on one date.
SAME_DATE_REDUCER = "mosaic"   # "mosaic" | "median" | "mean"

# ---- reflectance scaling ----
# S2_SR_HARMONIZED stores int DN; reflectance = DN * 0.0001. "auto" probes one scene.
REFL_SCALE = "auto"

# ---- download ----
MAX_REQUEST_BYTES = 32 * 1024 * 1024   # getDownloadURL ceiling (~48 MB); stay under
N_WORKERS = 4
MAX_RETRIES = 5
STATS_CHUNK = 15         # dates per server-side statistics request
OVERWRITE = False
# ==============================================================================

S2_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
CSPLUS_COLLECTION = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"

# Sentinel-2 band -> role. B8A (narrow NIR, 865 nm) rather than broad B8 (10 m,
# 833 nm): it is the band HLS S30 uses and the one bandpass-matched to Landsat.
S2_BANDS = {"blue": "B2", "green": "B3", "red": "B4", "rededge": "B5",
            "rededge2": "B6", "rededge3": "B7", "nir": "B8A",
            "swir1": "B11", "swir2": "B12"}
TEN_M_ROLES = ["blue", "green", "red"]
OPTICAL = ["blue", "green", "red", "rededge", "nir", "swir1", "swir2"]
if "CIRE" in EXTRA_INDICES:
    OPTICAL = OPTICAL + ["rededge3"]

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
    """Read the research-area shapefile with fiona/shapely and hand it to EE in its
    native projected CRS, unreprojected."""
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

    gj = json.loads(json.dumps(mapping(geom)))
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


# ---------------------------- Sentinel-2 ingestion ----------------------------
def clear_mask(img):
    """1 where the pixel is clear, per CLOUD_MASK."""
    keep = None
    if "csplus" in CLOUD_MASK:
        keep = img.select(CS_BAND).gte(CS_THRESHOLD)
    if "scl" in CLOUD_MASK:
        # remap(from, to, default): listed classes -> 0 (drop), everything else -> 1
        m = img.select("SCL").remap(SCL_DROP, [0] * len(SCL_DROP), 1)
        keep = m if keep is None else keep.And(m)
    if keep is None:
        sys.exit("CLOUD_MASK must contain 'csplus' and/or 'scl'")
    return keep.rename("clear")


def _prep(img, refl_scale):
    """Scale to reflectance, rename to roles, aggregate 10 m bands to the 20 m native
    grid, apply the cloud mask. Every image carries the same band schema."""
    ref20 = img.select("B8A").projection()
    parts = []
    for role in OPTICAL:
        b = img.select(S2_BANDS[role]).multiply(refl_scale).rename(role)
        if AGGREGATE_10M and role in TEN_M_ROLES:
            b = (b.reduceResolution(ee.Reducer.mean(), maxPixels=16)
                  .reproject(ref20))
        parts.append(b)
    sr = ee.Image.cat(parts).float().updateMask(clear_mask(img))
    t = ee.Date(img.get("system:time_start"))
    return ee.Image(sr.copyProperties(img)).set(
        "system:time_start", img.get("system:time_start"),
        "date", t.format("YYYY-MM-dd", DATE_TZ))


def s2_raw(aoi, start, end_exclusive, tfilter):
    """Scene-level filtered S2 collection, with the Cloud Score+ band linked in."""
    coll = (ee.ImageCollection(S2_COLLECTION)
            .filterBounds(aoi).filterDate(start, end_exclusive)
            .filter(tfilter)
            .filter(ee.Filter.lte("CLOUDY_PIXEL_PERCENTAGE", MAX_SCENE_CLOUD)))
    if "csplus" in CLOUD_MASK:
        cs = (ee.ImageCollection(CSPLUS_COLLECTION)
              .filterBounds(aoi).filterDate(start, end_exclusive))
        coll = coll.linkCollection(cs, [CS_BAND])   # joined on system:index
    return coll


def s2_collection(aoi, start, end_exclusive, refl_scale, tfilter):
    out = s2_raw(aoi, start, end_exclusive, tfilter).map(lambda i: _prep(i, refl_scale))
    if RESAMPLING and RESAMPLING != "nearest":
        out = out.map(lambda i: i.resample(RESAMPLING))
    return out


def probe_refl_scale(aoi, tfilter):
    """Decide the reflectance multiplier once, from real data, and say so."""
    if REFL_SCALE != "auto":
        log("Reflectance scale: {} (pinned in config)".format(REFL_SCALE))
        return float(REFL_SCALE)
    start, end = DATE_WINDOWS[0]
    probe = (ee.ImageCollection(S2_COLLECTION)
             .filterBounds(aoi).filterDate(start, _plus_one_day(end))
             .filter(tfilter).sort("CLOUDY_PIXEL_PERCENTAGE").first())
    try:
        stats = (probe.select(["B4", "B8A"])
                 .reduceRegion(ee.Reducer.median(), aoi, 120,
                               maxPixels=1e9, bestEffort=True).getInfo())
        nir = stats.get("B8A")
    except Exception as exc:
        log("Reflectance scale: probe failed ({}); assuming 0.0001."
            .format(str(exc)[:120]))
        return 1e-4
    if nir is None:
        log("Reflectance scale: could not probe; assuming 0.0001 (S2 DN).")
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
    if "CIRE" in EXTRA_INDICES:
        cire = img.expression("re3 / re1 - 1", {"re3": b["rededge3"], "re1": b["rededge"]}).rename("CIRE")
        out = out.addBands(cire)
    if INCLUDE_REFLECTANCE:
        out = out.addBands(img.select(OPTICAL))
    return out.float()


def out_band_names():
    return (list(INDEX_BANDS) + [x for x in EXTRA_INDICES if x == "CIRE"]
            + (list(OPTICAL) if INCLUDE_REFLECTANCE else []))


# ------------------------------ vegetation mask -------------------------------
def veg_mask(crs, transform):
    """Binary vegetation mask on the OUTPUT grid from ESA WorldCover v100 (10 m)."""
    wc = ee.ImageCollection("ESA/WorldCover/v100").first().select("Map")
    veg = wc.remap(VEG_CLASSES, [1] * len(VEG_CLASSES), 0).rename("veg")
    if VEG_FRACTION_MIN and VEG_FRACTION_MIN > 0:
        frac = (veg.reduceResolution(ee.Reducer.mean(), maxPixels=1024)
                   .reproject(crs=crs, crsTransform=list(transform)))
        return frac.gte(VEG_FRACTION_MIN)
    return veg.reproject(crs=crs, crsTransform=list(transform)).gt(0)


# ------------------------------- output grid ----------------------------------
def _proj_epsg(proj):
    """EPSG code for an EE projection dict; falls back to parsing UTM WKT."""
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
    """Output CRS / affine / size. The CRS is ALWAYS the configured one; the native
    S2 projection is consulted only to snap the origin when the CRS already matches."""
    crs = EXPORT_CRS or aoi_crs
    ox, oy = 0.0, 0.0
    if SNAP_TO_NATIVE_GRID:
        try:
            ref = (ee.ImageCollection(S2_COLLECTION)
                   .filterBounds(aoi).filterDate(DATE_WINDOWS[0][0],
                                                 _plus_one_day(DATE_WINDOWS[-1][1]))
                   .filter(tfilter).first())
            proj = ref.select("B8A").projection().getInfo()
            native_crs, tr = _proj_epsg(proj), proj.get("transform")
            if native_crs == crs and tr:
                ox, oy = tr[2], tr[5]
                log("Grid snapped to the native S2 tile origin ({}, {}) in {} "
                    "-- no resampling.".format(ox, oy, crs))
            else:
                log("Native S2 projection is {}, output is {}: pixels will be "
                    "reprojected ({}) to stay aligned with the EMIT/PlanetScope/"
                    "SHIFT rasters.".format(native_crs, crs, RESAMPLING))
        except Exception as exc:
            log("Could not read the native S2 projection ({}); using an unsnapped "
                "grid.".format(str(exc)[:120]))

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


# ------------------------------- tile screening -------------------------------
_MGRS_BANDS = "CDEFGHJKLMNPQRSTUVWX"   # 8 deg each from -80; X is 12 deg


def _mgrs_zone_band(tile):
    """'T10SGD' or '10SGD' -> (10, 'S'); None if it is not an MGRS tile id."""
    m = re.match(r"T?(\d{2})([C-HJ-NP-X])[A-Z]{2}$", tile)
    return (int(m.group(1)), m.group(2)) if m else None


def _band_lat_range(letter):
    i = _MGRS_BANDS.index(letter)
    lo = -80 + 8 * i
    return lo, (84 if letter == "X" else lo + 8)


def plausible_tiles(tiles, lonlat_bounds, slack_deg=1.0):
    """Screen out tiles that filterBounds matches by mistake. Granules whose WGS84
    footprint crosses the antimeridian are stored as spanning every longitude and
    match ANY aoi (Fiji, Siberia, Arctic tiles showed up for this California site
    in the HLS run). The MGRS id encodes zone and latitude band, so the check is
    pure arithmetic."""
    west, south, east, north = lonlat_bounds
    zmin = int((west + 180) // 6) + 1
    zmax = int((east + 180) // 6) + 1
    if zmax >= zmin:
        span = range(zmin - 1, zmax + 2)
    else:
        span = list(range(zmin - 1, 62)) + list(range(0, zmax + 2))
    zones = {((z - 1) % 60) + 1 for z in span}
    keep, drop = set(), set()
    for t in tiles:
        zb = _mgrs_zone_band(t)
        if zb is None:
            drop.add(t); continue
        zone, band = zb
        lo, hi = _band_lat_range(band)
        if zone in zones and hi >= south - slack_deg and lo <= north + slack_deg:
            keep.add(t)
        else:
            drop.add(t)
    return sorted(keep), sorted(drop)


def tile_filter(tiles):
    """Server-side filter on the MGRS_TILE property (S2 stores it WITHOUT the 'T')."""
    return ee.Filter.inList("MGRS_TILE", [t.lstrip("T") for t in tiles])


def resolve_tiles(aoi, lonlat_bounds):
    start, end = DATE_WINDOWS[0][0], _plus_one_day(DATE_WINDOWS[-1][1])
    found = set(ee.ImageCollection(S2_COLLECTION).filterBounds(aoi).filterDate(start, end)
                .aggregate_array("MGRS_TILE").distinct().getInfo())
    keep, drop = plausible_tiles(found, lonlat_bounds)
    if not keep:
        sys.exit("No MGRS tile covers the AOI -- check the shapefile/CRS.")
    log("Sentinel-2 tiles over the AOI: {}".format(", ".join(keep)))
    if drop:
        log("  dropped {} tile(s) matched across the antimeridian: {}{}".format(
            len(drop), ", ".join(drop[:6]), " ..." if len(drop) > 6 else ""))
    return keep, tile_filter(keep)


# ------------------------------- date inventory -------------------------------
def scene_inventory(aoi, tfilter):
    """Granule-level metadata folded into one record per acquisition date."""
    rows = {}

    def tag(i):
        t = ee.Date(i.get("system:time_start"))
        return i.set({
            "_date": t.format("YYYY-MM-dd", DATE_TZ),
            "_cloud": ee.Number(ee.Algorithms.If(
                i.get("CLOUDY_PIXEL_PERCENTAGE"), i.get("CLOUDY_PIXEL_PERCENTAGE"), -1)),
            "_tile": ee.String(ee.Algorithms.If(i.get("MGRS_TILE"), i.get("MGRS_TILE"), "")),
            "_sat": ee.String(ee.Algorithms.If(i.get("SPACECRAFT_NAME"), i.get("SPACECRAFT_NAME"), "")),
            "_pb": ee.String(ee.Algorithms.If(i.get("PROCESSING_BASELINE"), i.get("PROCESSING_BASELINE"), "")),
            "_gid": ee.String(i.get("system:index")),
        })

    for start, end in DATE_WINDOWS:
        end_x = _plus_one_day(end)
        raw = s2_raw(aoi, start, end_x, tfilter)
        n_before = ee.ImageCollection(S2_COLLECTION).filterBounds(aoi).filterDate(start, end_x) \
            .filter(tfilter).filter(ee.Filter.lte("CLOUDY_PIXEL_PERCENTAGE", MAX_SCENE_CLOUD)).size()
        coll = raw.map(tag)
        info = ee.Dictionary({
            "date": coll.aggregate_array("_date"), "cloud": coll.aggregate_array("_cloud"),
            "tile": coll.aggregate_array("_tile"), "sat": coll.aggregate_array("_sat"),
            "pb": coll.aggregate_array("_pb"), "gid": coll.aggregate_array("_gid"),
            "n_before_link": n_before,
        }).getInfo()
        n = len(info["date"])
        log("  S2 {}..{}: {} granules ({} before Cloud Score+ link)".format(
            start, end, n, info["n_before_link"]))
        for k in range(n):
            date = info["date"][k]
            r = rows.setdefault(date, {"date": date, "n_granules": 0, "sats": set(),
                                       "tiles": set(), "baselines": set(), "clouds": [],
                                       "granules": []})
            r["n_granules"] += 1
            if info["sat"][k]:
                r["sats"].add(info["sat"][k].replace("Sentinel-", "S"))
            if info["tile"][k]:
                r["tiles"].add("T" + info["tile"][k])
            if info["pb"][k]:
                r["baselines"].add(info["pb"][k])
            if info["cloud"][k] is not None and info["cloud"][k] >= 0:
                r["clouds"].append(float(info["cloud"][k]))
            r["granules"].append(info["gid"][k])

    for r in rows.values():
        r["sensors"] = "+".join(sorted(r["sats"]))
        r["tiles"] = ",".join(sorted(r["tiles"]))
        r["baselines"] = ",".join(sorted(r["baselines"]))
        r["scene_cloud_mean"] = (round(sum(r["clouds"]) / len(r["clouds"]), 2)
                                 if r["clouds"] else None)
        r["granules"] = ";".join(sorted(r["granules"]))
        r.pop("clouds"); r.pop("sats")
    return [rows[d] for d in sorted(rows)]


def per_date_valid_fraction(aoi, crs, transform, dates, refl_scale, tfilter):
    """Share of vegetated AOI pixels surviving the cloud mask, per date, plus mean NDVI."""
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
    coll = s2_collection(aoi, start_all, end_all, refl_scale, tfilter).map(
        lambda i: i.updateMask(vmask))

    def one(datestr):
        d = ee.String(datestr)
        sub = coll.filter(ee.Filter.eq("date", d))
        ndvi = _reduce_same_date(
            sub.map(lambda i: i.normalizedDifference(["nir", "red"]).rename("NDVI")))
        stats = ndvi.reduceRegion(
            ee.Reducer.count().combine(ee.Reducer.mean(), "", True),
            aoi, crs=crs, crsTransform=list(transform), maxPixels=1e10)
        return ee.Feature(None, {"date": d, "n_valid": stats.get("NDVI_count"),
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
        log("  usable-fraction stats {}/{}".format(min(i + STATS_CHUNK, len(dates)), len(dates)))
    return out, veg_total


def _reduce_same_date(coll):
    """Collapse the granules of one date into one image. Call on INDEX images, not
    reflectance, so a ratio never mixes two granules."""
    if SAME_DATE_REDUCER == "median":
        return coll.median()
    if SAME_DATE_REDUCER == "mean":
        return coll.mean()
    return coll.mosaic()


# --------------------------------- download -----------------------------------
def _fetch(image, bands, crs, transform, win):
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
    raise RuntimeError("download failed after {} tries: {}".format(MAX_RETRIES, str(last)[:300]))


def _windows(width, height, n_bands):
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
    return (t[2], t[0], t[1], t[5], t[3], t[4])


# ----------------------------------- main -------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--authenticate", action="store_true")
    ap.add_argument("--inventory-only", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="only the first N dates")
    ap.add_argument("--workers", type=int, default=N_WORKERS)
    ap.add_argument("--project", default=None, help="EE Cloud project id, e.g. my-project-id")
    args = ap.parse_args()
    overwrite = args.overwrite or OVERWRITE

    init_ee(args.authenticate, args.project)
    aoi, geom, aoi_crs, lonlat = load_aoi()
    tiles, tfilter = resolve_tiles(aoi, lonlat)
    refl_scale = probe_refl_scale(aoi, tfilter)
    crs, transform, width, height = build_grid(aoi, geom, aoi_crs, tfilter)

    idx_dir = os.path.join(OUT_DIR, "indices")
    os.makedirs(idx_dir, exist_ok=True)

    log("\nScanning Sentinel-2 granules (cloud mask: {}, cs_cdf >= {})...".format(
        CLOUD_MASK, CS_THRESHOLD))
    inv = scene_inventory(aoi, tfilter)
    if not inv:
        sys.exit("No Sentinel-2 granules found for the AOI and date windows.")
    dates = [r["date"] for r in inv]
    if args.limit:
        dates = dates[:args.limit]
        inv = inv[:args.limit]
    log("{} distinct acquisition dates.".format(len(dates)))

    log("\nComputing per-date usable-pixel fractions...")
    frac, veg_total = per_date_valid_fraction(aoi, crs, transform, dates, refl_scale, tfilter)

    n_unknown = 0
    for r in inv:
        if r["date"] in frac:
            r.update(frac[r["date"]])
        else:
            r.update({"n_valid_px": None, "valid_fraction": None, "ndvi_mean": None})
            n_unknown += 1
        r["veg_px_total"] = veg_total
        near, off = _nearest_reference(r["date"])
        r["nearest_reference"] = near
        r["days_from_reference"] = off
    if n_unknown:
        log("WARNING: usable-fraction unknown for {} date(s); downloaded anyway.".format(n_unknown))

    csv_path = os.path.join(OUT_DIR, "scene_inventory.csv")
    cols = ["date", "sensors", "n_granules", "tiles", "baselines", "scene_cloud_mean",
            "veg_px_total", "n_valid_px", "valid_fraction", "ndvi_mean",
            "nearest_reference", "days_from_reference", "granules"]
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in inv:
            w.writerow(r)
    log("Wrote {}".format(csv_path))

    usable = [r for r in inv if r["valid_fraction"] is None
              or r["valid_fraction"] >= MIN_VALID_FRACTION]
    log("{}/{} dates clear MIN_VALID_FRACTION={:.0%}".format(len(usable), len(inv), MIN_VALID_FRACTION))
    if args.inventory_only:
        return

    start_all, end_all = DATE_WINDOWS[0][0], _plus_one_day(DATE_WINDOWS[-1][1])
    coll = s2_collection(aoi, start_all, end_all, refl_scale, tfilter)
    vmask = veg_mask(crs, transform)
    bands = out_band_names()

    jobs = []
    for r in usable:
        out_path = os.path.join(idx_dir, "{}{}.tif".format(FILE_PREFIX, r["date"]))
        if os.path.exists(out_path) and not overwrite:
            log("  [exists] {}".format(os.path.basename(out_path)))
            continue
        jobs.append((r, out_path))
    log("\nDownloading {} rasters with {} workers -> {}".format(len(jobs), args.workers, idx_dir))

    def run(job):
        r, out_path = job
        sub = coll.filter(ee.Filter.eq("date", r["date"]))
        img = (_reduce_same_date(sub.map(add_indices))
               .updateMask(vmask).clip(aoi)
               .unmask(NODATA, False))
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
                log("  [{}/{}] {}  {:<8} {:>5.1%} valid  ({} req)".format(
                    n, len(jobs), date, sensors, cover, n_win))
            except Exception as exc:
                fail += 1
                log("  [{}/{}] {}  FAILED: {}".format(n, len(jobs), r["date"], str(exc)[:200]))
                if os.path.exists(out_path + ".part"):
                    os.remove(out_path + ".part")

    log("\nDone. {} written, {} failed. Rasters: {}".format(ok, fail, idx_dir))
    log("Band order: {}".format(", ".join(bands)))


if __name__ == "__main__":
    main()
