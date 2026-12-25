#!/usr/bin/env python3
"""
HLS comparison of vegetation indices between 2022 and 2023.

Input : per-date HLS index rasters written by 1_temporal_comparison.py
        (bands NDVI, EVI, NDWI, NDMI, NDRE, DMCI; NaN = masked / non-vegetated / outside AOI)
Output: <OUT>/curves_daily.csv            LOESS-smoothed daily curves + rates, both years
        <OUT>/date_means.csv              per-date fixed-pixel means actually used
        <OUT>/pair_table.csv              SHIFT flight dates x EMIT 2023 dates, distance metrics
        <OUT>/pair_pixel_agreement.csv    pixel-level 2023-vs-2022 agreement for the chosen pair
        <OUT>/pair_pixel_agreement_alternatives.csv   same, for state-matched alternative pairs
        <OUT>/equivalent_dates.csv        the 2022 DOY at which each index equals its 2023-04-22 value
        <OUT>/Fig_phenology_curves.png    seasonal diagnostic
        <OUT>/Fig_pair_heatmap.png        composite distance heatmap
        <OUT>/Fig_pixel_scatter.png       pixel-level scatter for the chosen pair

Design choices (all documented so they can be quoted in the response letter):
  * A FIXED pixel set is used for the seasonal curves, so that cloud gaps do not move the
    sampled population between dates. A pixel qualifies if it is valid on >= FIXED_MIN_FRAC of
    the "good" dates in BOTH years.
  * A date is "good" if >= GOOD_DATE_FRAC of the AOI vegetated pixels are valid (grid share
    divided by the AOI-in-grid share, which is the maximum observed grid share).
  * Curves are robust LOESS (local linear, tricube, two bisquare re-weighting passes).
  * Level differences are expressed in units of the pooled SPATIAL SD of the index across the
    fixed pixels in Mar-May, i.e. relative to the variability a spatial trait model has to
    resolve. Rates are per 10 days.
"""
import study_paths as study
import os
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
import glob
import datetime as dt
import numpy as np
import pandas as pd
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# --------------------------------------------------------------------------- configuration
IDX_DIR = str(study.WORK / 'redo_experiments/1_Temporal_mismatch/HLS_timeseries/indices')
OUT = str(study.WORK / 'redo_experiments/1_Temporal_mismatch/2_year_comparison')
BANDS = ["NDVI", "EVI", "NDWI", "NDMI", "NDRE", "DMCI"]
BAND_LABEL = {"NDVI": "NDVI (greenness)", "EVI": "EVI (greenness)", "NDWI": "NDWI (NIR-green, water)",
              "NDMI": "NDMI (NIR-SWIR1, canopy water)", "NDRE": "NDRE (red edge, Chl/N)",
              "DMCI": "DMCI (SWIR1-SWIR2, dry matter)"}

# SHIFT AVIRIS-NG flight dates (spring 2022 campaign) -- verify against ORNL DAAC record
SHIFT_DATES = ["2022-02-24", "2022-02-28", "2022-03-08", "2022-03-16", "2022-03-22", "2022-04-05",
               "2022-04-12", "2022-04-20", "2022-04-29", "2022-05-03", "2022-05-11", "2022-05-17",
               "2022-05-29"]
# EMIT L2A scenes over the AOI in 2023 that passed the LP DAAC quality screening (January to May 2023)
EMIT_DATES = ["2023-02-19", "2023-04-01", "2023-04-05", "2023-04-22"]
CHOSEN = ("2022-04-20", "2023-04-22")
# Display / analysis window = union of the candidate month-day ranges in both years
_mmdd = sorted(d[5:] for d in SHIFT_DATES + EMIT_DATES)
WINDOW_MMDD = (_mmdd[0], _mmdd[-1])                                # ("02-19", "05-29")
WINDOW_PAD_DAYS = 4                                                # display margin on the curve plots

GOOD_DATE_FRAC = 0.70      # share of AOI vegetated pixels that must be valid for a date to be used
FIXED_MIN_FRAC = 0.60      # share of good dates on which a pixel must be valid (per year) to be "fixed"
DATE_MIN_FIXED = 0.70      # share of fixed pixels that must be valid on a date for that date's mean
LOESS_SPAN = 0.35
DOY_GRID = np.arange(1, 213)   # 1 Jan .. 31 Jul
PIXEL_PAIR_WINDOW = 7          # days: nearest good date allowed for the pixel-level comparison
# ---------------------------------------------------------------------------


def doy(datestr):
    d = dt.date.fromisoformat(datestr)
    return d.timetuple().tm_yday


def doy_to_label(d, year=2022):
    return (dt.date(year, 1, 1) + dt.timedelta(days=int(d) - 1)).strftime("%d %b")


def loess(x, y, w0, xgrid, span=LOESS_SPAN, robust_iter=2):
    """Robust local-linear LOESS. x,y,w0: observations and prior weights (e.g. valid fraction)."""
    x = np.asarray(x, float); y = np.asarray(y, float); w0 = np.asarray(w0, float)
    n = len(x); k = max(4, int(np.ceil(span * n)))
    rw = np.ones(n)
    for it in range(robust_iter + 1):
        fit_obs = np.empty(n)
        for j, x0 in enumerate(x):
            fit_obs[j] = _local_fit(x, y, w0 * rw, x0, k)
        resid = y - fit_obs
        s = np.median(np.abs(resid)) + 1e-12
        u = resid / (6 * s)
        rw = np.where(np.abs(u) < 1, (1 - u ** 2) ** 2, 0.0)
    fit = np.array([_local_fit(x, y, w0 * rw, x0, k) for x0 in xgrid])
    return fit


def _local_fit(x, y, w, x0, k):
    d = np.abs(x - x0)
    h = np.sort(d)[k - 1] + 1e-9
    tw = np.clip(1 - (d / h) ** 3, 0, None) ** 3 * w
    if tw.sum() <= 0:
        return np.nan
    X = np.vstack([np.ones_like(x), x - x0]).T
    W = tw[:, None]
    beta, *_ = np.linalg.lstsq(X * np.sqrt(W), y * np.sqrt(tw), rcond=None)
    return beta[0]


def main(idx_dir=IDX_DIR, out=OUT, prefix="HLS_indices_", label="HLS L30+S30", pair_window=PIXEL_PAIR_WINDOW):
    os.makedirs(out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(idx_dir, prefix + "*.tif")))
    if not files:
        raise SystemExit(f"no {prefix}*.tif in {idx_dir}")
    dates = [os.path.basename(f)[len(prefix):len(prefix) + 10] for f in files]
    print(f"{len(files)} rasters, {dates[0]} .. {dates[-1]}")

    # ---- load everything (127 x 6 x 911 x 625 float32 ~ 1.7 GB) --------------------------
    with rasterio.open(files[0]) as src:
        H, W = src.shape
        pix_m = float(src.res[0])
    cube = np.full((len(files), len(BANDS), H, W), np.nan, np.float32)
    for i, f in enumerate(files):
        with rasterio.open(f) as src:
            cube[i] = src.read()
    valid = np.isfinite(cube[:, 0])                       # NDVI validity per date
    aoi_share = valid.mean(axis=(1, 2)).max()             # share of grid inside AOI & vegetated
    date_valid = valid.mean(axis=(1, 2)) / aoi_share      # share of AOI vegetated pixels valid
    ndre_valid = np.isfinite(cube[:, BANDS.index("NDRE")]).mean(axis=(1, 2)) / aoi_share

    years = np.array([int(d[:4]) for d in dates]); doys = np.array([doy(d) for d in dates])
    good = date_valid >= GOOD_DATE_FRAC
    print(f"good dates: 2022 {int((good & (years == 2022)).sum())}, 2023 {int((good & (years == 2023)).sum())}")

    # ---- fixed pixel set -------------------------------------------------------------
    fixed = np.ones((H, W), bool)
    for yr in (2022, 2023):
        sel = good & (years == yr)
        fixed &= valid[sel].mean(axis=0) >= FIXED_MIN_FRAC
    n_fixed = int(fixed.sum())
    print(f"fixed pixels: {n_fixed} ({n_fixed / (valid.any(axis=0).sum()):.1%} of ever-valid AOI pixels)")

    # ---- per-date means over fixed pixels -------------------------------------------
    rows = []
    for i, d in enumerate(dates):
        rec = {"date": d, "year": years[i], "doy": doys[i], "aoi_valid_frac": round(float(date_valid[i]), 3),
               "ndre_valid_frac": round(float(ndre_valid[i]), 3), "good": bool(good[i])}
        for b, name in enumerate(BANDS):
            arr = cube[i, b][fixed]
            ok = np.isfinite(arr)
            frac = ok.mean()
            rec[f"{name}_fixed_valid"] = round(float(frac), 3)
            rec[f"{name}_mean"] = float(np.nanmean(arr)) if frac >= DATE_MIN_FIXED else np.nan
            rec[f"{name}_sd"] = float(np.nanstd(arr)) if frac >= DATE_MIN_FIXED else np.nan
        rows.append(rec)
    dm = pd.DataFrame(rows)
    dm.to_csv(os.path.join(out, "date_means.csv"), index=False)

    # pooled spatial SD (Mar-May, both years) per index
    spring = dm[(dm.doy >= 60) & (dm.doy <= 151)]
    pooled_sd = {b: float(np.nanmedian(spring[f"{b}_sd"])) for b in BANDS}

    # ---- LOESS curves --------------------------------------------------------------
    curves = {}
    for yr in (2022, 2023):
        sub = dm[(dm.year == yr) & dm.good]
        for b in BANDS:
            s = sub.dropna(subset=[f"{b}_mean"])
            if len(s) < 6:
                curves[(yr, b)] = np.full(len(DOY_GRID), np.nan); continue
            fit = loess(s.doy.values, s[f"{b}_mean"].values, s[f"{b}_fixed_valid"].values, DOY_GRID)
            # do not extrapolate beyond observed range
            fit[(DOY_GRID < s.doy.min()) | (DOY_GRID > s.doy.max())] = np.nan
            curves[(yr, b)] = fit
    cd = pd.DataFrame({"doy": DOY_GRID})
    for (yr, b), fit in curves.items():
        cd[f"{b}_{yr}"] = fit
        cd[f"{b}_{yr}_rate10d"] = np.gradient(fit, DOY_GRID) * 10
    cd.to_csv(os.path.join(out, "curves_daily.csv"), index=False)

    def level(yr, b, d):
        return float(cd.loc[cd.doy == doy(d), f"{b}_{yr}"].iloc[0])

    def rate(yr, b, d):
        return float(cd.loc[cd.doy == doy(d), f"{b}_{yr}_rate10d"].iloc[0])

    # ---- pair table: SHIFT dates x EMIT dates ---------------------------------------
    prow = []
    for d22 in SHIFT_DATES:
        for d23 in EMIT_DATES:
            rec = {"shift_date": d22, "emit_date": d23, "calendar_gap_days": abs(doy(d23) - doy(d22))}
            zs, rs = [], []
            for b in BANDS:
                l22, l23 = level(2022, b, d22), level(2023, b, d23)
                r22, r23 = rate(2022, b, d22), rate(2023, b, d23)
                rec[f"{b}_2022"] = l22; rec[f"{b}_2023"] = l23
                rec[f"{b}_diff"] = l23 - l22
                rec[f"{b}_diff_z"] = (l23 - l22) / pooled_sd[b]
                rec[f"{b}_rate2022"] = r22; rec[f"{b}_rate2023"] = r23
                zs.append(abs(rec[f"{b}_diff_z"])); rs.append(abs(r23 - r22))
            rec["level_dist_z_mean"] = float(np.nanmean(zs))
            rec["level_dist_z_max"] = float(np.nanmax(zs))
            rec["rate_dist_mean"] = float(np.nanmean(rs))
            prow.append(rec)
    pt = pd.DataFrame(prow)
    # ranks within the EMIT 2023-04-22 column (which SHIFT date matches best) and within the 2022-04-20 row
    col = pt[pt.emit_date == CHOSEN[1]].copy()
    col["rank_among_shift_dates"] = col.level_dist_z_mean.rank().astype(int)
    row = pt[pt.shift_date == CHOSEN[0]].copy()
    row["rank_among_emit_dates"] = row.level_dist_z_mean.rank().astype(int)
    pt = pt.merge(col[["shift_date", "emit_date", "rank_among_shift_dates"]], how="left") \
           .merge(row[["shift_date", "emit_date", "rank_among_emit_dates"]], how="left")
    pt.to_csv(os.path.join(out, "pair_table.csv"), index=False)

    # ---- equivalent 2022 date for the 2023-04-22 state ------------------------------
    eq = []
    for b in BANDS:
        target = level(2023, b, CHOSEN[1])
        c22 = cd[f"{b}_2022"].values
        ok = np.isfinite(c22) & (DOY_GRID >= 40) & (DOY_GRID <= 180)
        if not ok.any() or not np.isfinite(target):
            eq.append({"index": b, "value_2023_04_22": target, "equivalent_2022_doy": np.nan}); continue
        j = np.nanargmin(np.abs(np.where(ok, c22, np.nan) - target))
        eq.append({"index": b, "value_2023_04_22": target, "value_2022_04_20": level(2022, b, CHOSEN[0]),
                   "equivalent_2022_doy": int(DOY_GRID[j]), "equivalent_2022_date": doy_to_label(DOY_GRID[j]),
                   "residual_at_equiv": float(c22[j] - target),
                   "days_before_2022_04_20": int(doy(CHOSEN[0]) - DOY_GRID[j]),
                   "diff_in_days_of_2022_progression": float((target - level(2022, b, CHOSEN[0])) / (rate(2022, b, CHOSEN[0]) / 10))
                   if rate(2022, b, CHOSEN[0]) != 0 else np.nan})
    eqd = pd.DataFrame(eq); eqd.to_csv(os.path.join(out, "equivalent_dates.csv"), index=False)

    # ---- pixel-level agreement for the chosen pair -----------------------------------
    def nearest_good(target, b):
        cand = [(abs(doy(d) - doy(target)), i) for i, d in enumerate(dates)
                if d[:4] == target[:4] and good[i] and abs(doy(d) - doy(target)) <= pair_window
                and np.isfinite(cube[i, BANDS.index(b)][fixed]).mean() >= DATE_MIN_FIXED]
        return min(cand)[1] if cand else None
    pix = []
    scat = {}
    for b in BANDS:
        i22, i23 = nearest_good(CHOSEN[0], b), nearest_good(CHOSEN[1], b)
        if i22 is None or i23 is None:
            pix.append({"index": b, "note": "no clear HLS date within window"}); continue
        a, c = cube[i22, BANDS.index(b)], cube[i23, BANDS.index(b)]
        m = np.isfinite(a) & np.isfinite(c)
        x, y = a[m].astype(float), c[m].astype(float)
        slope, intercept = np.polyfit(x, y, 1)
        r = np.corrcoef(x, y)[0, 1]
        pix.append({"index": b, "hls_date_2022": dates[i22], "hls_date_2023": dates[i23], "n_pixels": int(m.sum()),
                    "mean_2022": x.mean(), "mean_2023": y.mean(), "bias_2023_minus_2022": (y - x).mean(),
                    "sd_2022": x.std(), "sd_2023": y.std(), "pearson_r": r, "r2": r ** 2,
                    "slope_2023_on_2022": slope, "intercept": intercept, "rmsd": np.sqrt(np.mean((y - x) ** 2)),
                    "spearman_rho": pd.Series(x).corr(pd.Series(y), method="spearman")})
        scat[b] = (x, y, dates[i22], dates[i23])
    pxd = pd.DataFrame(pix); pxd.to_csv(os.path.join(out, "pair_pixel_agreement.csv"), index=False)

    # ---- pixel-level agreement for alternative (state-matched) pairs ---------------------
    ALT_PAIRS = [("2022-04-20", "2023-02-19"), ("2022-04-20", "2023-04-01"), ("2022-04-20", "2023-04-05"),
                 ("2022-03-08", "2023-04-22"), ("2022-03-22", "2023-04-22"), ("2022-04-05", "2023-04-22"),
                 ("2022-04-12", "2023-04-22"), ("2022-02-24", "2023-02-19"), ("2022-03-22", "2023-04-01")]
    ALT_PAIRS = [(a, b) for a, b in ALT_PAIRS if b in EMIT_DATES]
    alt = []
    for d22, d23 in [CHOSEN] + ALT_PAIRS:
        for b in ["NDVI", "EVI", "NDWI", "NDMI", "DMCI"]:
            i22, i23 = nearest_good(d22, b), nearest_good(d23, b)
            if i22 is None or i23 is None:
                alt.append({"pair": f"{d22} x {d23}", "index": b, "note": "no clear HLS date within window"}); continue
            a, c = cube[i22, BANDS.index(b)], cube[i23, BANDS.index(b)]
            m = np.isfinite(a) & np.isfinite(c); x, y = a[m].astype(float), c[m].astype(float)
            s_, ic_ = np.polyfit(x, y, 1); r_ = np.corrcoef(x, y)[0, 1]
            alt.append({"pair": f"{d22} x {d23}", "index": b, "hls_2022": dates[i22], "hls_2023": dates[i23],
                        "n": int(m.sum()), "bias": float((y - x).mean()), "bias_z": float((y - x).mean() / pooled_sd[b]),
                        "pearson_r": float(r_), "slope": float(s_), "rmsd": float(np.sqrt(np.mean((y - x) ** 2))),
                        "sd_ratio_2023_over_2022": float(y.std() / x.std())})
    altd = pd.DataFrame(alt); altd.to_csv(os.path.join(out, "pair_pixel_agreement_alternatives.csv"), index=False)
    alt_summary = altd.dropna(subset=["pearson_r"]).assign(abs_bias_z=lambda d: d.bias_z.abs()) \
        .groupby("pair", sort=False).agg(mean_r=("pearson_r", "mean"), mean_abs_bias_z=("abs_bias_z", "mean"),
                                         mean_slope=("slope", "mean"), mean_sd_ratio=("sd_ratio_2023_over_2022", "mean"),
                                         hls_2022=("hls_2022", "first"), hls_2023=("hls_2023", "first"))

    # ---- Figure 1: phenology curves --------------------------------------------------
    x0 = doy(f"2022-{WINDOW_MMDD[0]}") - WINDOW_PAD_DAYS
    x1 = doy(f"2022-{WINDOW_MMDD[1]}") + WINDOW_PAD_DAYS
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    col22, col23 = "#d95f02", "#1f78b4"
    for ax, b in zip(axes.ravel(), BANDS):
        for yr, colr in ((2022, col22), (2023, col23)):
            sub = dm[(dm.year == yr) & dm.good].dropna(subset=[f"{b}_mean"])
            sub = sub[(sub.doy >= x0) & (sub.doy <= x1)]
            ax.scatter(sub.doy, sub[f"{b}_mean"], s=12 + 30 * sub[f"{b}_fixed_valid"], color=colr, alpha=0.45, lw=0)
            ax.plot(DOY_GRID, cd[f"{b}_{yr}"], color=colr, lw=2, label=str(yr))
        for d in SHIFT_DATES:
            ax.axvline(doy(d), color=col22, lw=0.6, alpha=0.35, ymax=0.06)
        for d in EMIT_DATES:
            ax.axvline(doy(d), color=col23, lw=0.6, alpha=0.35, ymin=0.94)
        ax.axvline(doy(CHOSEN[0]), color=col22, lw=1.4, ls="-")
        ax.axvline(doy(CHOSEN[1]), color=col23, lw=1.4, ls="--")
        ax.set_title(BAND_LABEL[b], fontsize=10)
        ax.grid(alpha=0.25)
        l22, l23 = level(2022, b, CHOSEN[0]), level(2023, b, CHOSEN[1])
        ax.text(0.02, 0.04, f"20 Apr 2022: {l22:.3f}\n22 Apr 2023: {l23:.3f}\nΔ = {l23 - l22:+.3f} ({(l23 - l22) / pooled_sd[b]:+.2f} spatial SD)",
                transform=ax.transAxes, fontsize=7.5, va="bottom",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.9))
    x0 = doy(f"2022-{WINDOW_MMDD[0]}") - WINDOW_PAD_DAYS
    x1 = doy(f"2022-{WINDOW_MMDD[1]}") + WINDOW_PAD_DAYS
    ticks = [d for d in [doy(f"2022-{m:02d}-01") for m in range(1, 13)] if x0 <= d <= x1]
    labels = [doy_to_label(d).replace("01 ", "1 ") for d in ticks]
    for ax in axes.ravel():
        ax.set_xlim(x0, x1)
        ax.axvspan(doy(f"2022-{WINDOW_MMDD[0]}"), doy(f"2022-{WINDOW_MMDD[1]}"), color="0.5", alpha=0.06, lw=0)
    for ax in axes[1]:
        ax.set_xticks(ticks); ax.set_xticklabels(labels)
    handles = [Line2D([], [], color=col22, lw=2, label="2022 (AVIRIS-NG year)"),
               Line2D([], [], color=col23, lw=2, label="2023 (EMIT / PlanetScope year)"),
               Line2D([], [], color=col22, lw=1.4, label="AVIRIS-NG 20 Apr 2022"),
               Line2D([], [], color=col23, lw=1.4, ls="--", label="EMIT 22 Apr 2023"),
               Line2D([], [], color=col22, lw=0.8, alpha=0.5, label="other SHIFT flights (bottom ticks)"),
               Line2D([], [], color=col23, lw=0.8, alpha=0.5, label="other EMIT 2023 scenes (top ticks)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(f"{label} index trajectories, SHIFT campaign window ({doy_to_label(doy('2022-' + WINDOW_MMDD[0]))} to "
                 f"{doy_to_label(doy('2022-' + WINDOW_MMDD[1]))}); {n_fixed:,} fixed vegetated {pix_m:g} m pixels", fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(os.path.join(out, "Fig_phenology_curves.png"), dpi=220)
    plt.close(fig)

    # ---- Figure 2: pair heatmap --------------------------------------------------------
    mat = pt.pivot(index="shift_date", columns="emit_date", values="level_dist_z_mean").loc[SHIFT_DATES, EMIT_DATES]
    fig, ax = plt.subplots(figsize=(1.4 * len(EMIT_DATES) + 4, 6.5))
    im = ax.imshow(mat.values, cmap="viridis_r", aspect="auto")
    ax.set_xticks(range(len(EMIT_DATES))); ax.set_xticklabels([d[5:] for d in EMIT_DATES], rotation=45, ha="right")
    ax.set_yticks(range(len(SHIFT_DATES))); ax.set_yticklabels([d[5:] for d in SHIFT_DATES])
    ax.set_xlabel("EMIT L2A scene date, 2023 (scenes passing LP DAAC quality screening)"); ax.set_ylabel("SHIFT AVIRIS-NG flight date, 2022")
    for i in range(len(SHIFT_DATES)):
        for j in range(len(EMIT_DATES)):
            v = mat.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > np.nanmedian(mat.values) else "black")
    ci, cj = SHIFT_DATES.index(CHOSEN[0]), EMIT_DATES.index(CHOSEN[1])
    ax.add_patch(plt.Rectangle((cj - 0.5, ci - 0.5), 1, 1, fill=False, ec="red", lw=2.5))
    plt.colorbar(im, ax=ax, label="mean |Δ index| across 6 indices, in units of spatial SD (lower = better match)")
    ax.set_title("Phenological-state distance for every usable AVIRIS-NG x EMIT date pair\n(red box = pair used in the paper)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(out, "Fig_pair_heatmap.png"), dpi=220); plt.close(fig)

    # ---- Figure 3: pixel scatter -------------------------------------------------------
    show = [b for b in ["NDVI", "NDMI", "DMCI", "NDRE"] if b in scat]
    if not show:
        print(f"\nWARNING: no clear {label} date within +/-{pair_window} d of {CHOSEN[0]} and {CHOSEN[1]}; "
              f"pixel-scatter figure skipped (raise --pair-window).")
    fig, axes = plt.subplots(1, max(1, len(show)), figsize=(4.2 * max(1, len(show)), 4.2))
    for ax, b in zip(np.atleast_1d(axes), show):
        x, y, d22, d23 = scat[b]
        lo, hi = np.nanpercentile(np.concatenate([x, y]), [0.5, 99.5])
        ax.hexbin(x, y, gridsize=60, bins="log", cmap="magma_r", mincnt=1, extent=(lo, hi, lo, hi))
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        s, ic = np.polyfit(x, y, 1); xx = np.array([lo, hi]); ax.plot(xx, s * xx + ic, color="red", lw=1.3)
        r = np.corrcoef(x, y)[0, 1]
        ax.text(0.03, 0.97, f"r = {r:.2f}, R² = {r*r:.2f}\nslope = {s:.2f}\nbias = {np.mean(y-x):+.3f}\nn = {len(x):,}",
                transform=ax.transAxes, va="top", fontsize=8, bbox=dict(fc="white", ec="0.7", alpha=0.9))
        ax.set_xlabel(f"{b}, {label} {d22}"); ax.set_ylabel(f"{b}, {label} {d23}"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_title(BAND_LABEL[b], fontsize=9)
    fig.suptitle(f"Pixel-level agreement ({label}, vegetated AOI pixels) between the two acquisition states", fontsize=10)
    fig.tight_layout()
    if show:
        fig.savefig(os.path.join(out, "Fig_pixel_scatter.png"), dpi=220)
    plt.close(fig)

    # ---- console summary -------------------------------------------------------------
    pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
    print("\nPooled spatial SD (Mar-May):", {k: round(v, 3) for k, v in pooled_sd.items()})
    print("\nChosen pair, per index:")
    ch = pt[(pt.shift_date == CHOSEN[0]) & (pt.emit_date == CHOSEN[1])].iloc[0]
    for b in BANDS:
        print(f"  {b:5s} 2022={ch[f'{b}_2022']:.3f} (rate {ch[f'{b}_rate2022']:+.3f}/10d)  2023={ch[f'{b}_2023']:.3f} "
              f"(rate {ch[f'{b}_rate2023']:+.3f}/10d)  diff={ch[f'{b}_diff']:+.3f}  z={ch[f'{b}_diff_z']:+.2f}")
    print(f"  composite level z = {ch.level_dist_z_mean:.2f}, rate dist = {ch.rate_dist_mean:.3f}")
    print("\nSHIFT dates ranked against EMIT 2023-04-22:")
    print(col.sort_values("level_dist_z_mean")[["shift_date", "calendar_gap_days", "level_dist_z_mean", "level_dist_z_max", "rate_dist_mean", "rank_among_shift_dates"]].to_string(index=False))
    print("\nEMIT 2023 dates ranked against AVIRIS-NG 2022-04-20:")
    print(row.sort_values("level_dist_z_mean")[["emit_date", "calendar_gap_days", "level_dist_z_mean", "level_dist_z_max", "rate_dist_mean", "rank_among_emit_dates"]].to_string(index=False))
    print("\nEquivalent 2022 dates for the 2023-04-22 state:")
    print(eqd.to_string(index=False))
    print("\nPixel-level agreement for the chosen pair:")
    print(pxd.to_string(index=False))
    print("\nPixel-level agreement, chosen vs alternative pairs (mean over NDVI/EVI/NDWI/NDMI/DMCI):")
    print(alt_summary.round(3).to_string())
    print("\nOutputs in", out)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Two-year index comparison from per-date index rasters (HLS or Sentinel-2).")
    ap.add_argument("--idx-dir", default=IDX_DIR, help="folder with <prefix>YYYY-MM-DD.tif rasters")
    ap.add_argument("--prefix", default="HLS_indices_", help="filename prefix, e.g. S2_indices_")
    ap.add_argument("--out", default=OUT, help="output folder")
    ap.add_argument("--label", default="HLS L30+S30", help="sensor label used in figure titles")
    ap.add_argument("--pair-window", type=int, default=PIXEL_PAIR_WINDOW, help="max days from a chosen date to the clear scene used for pixel-level comparison")
    a = ap.parse_args()
    main(a.idx_dir, a.out, a.prefix, a.label, a.pair_window)
