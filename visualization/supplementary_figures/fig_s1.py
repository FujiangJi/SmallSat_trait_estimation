#!/usr/bin/env python3
"""Rebuild the SHIFT / HLS date comparison, or redraw from its small CSV bundle.

Run this script with Python (numpy, pandas, matplotlib and pillow). In the
project, rasterio is also required to recompute panels c and d. In the
portable bundle the CSVs beside the script are used automatically.
"""
import study_paths as study
import argparse
import os
from pathlib import Path
from shutil import copyfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = study.output_dir('7_temporal_revision')
PROJECT = HERE.parent / "1_Temporal_mismatch"
CSV = ("seasonal_points", "seasonal_curves", "candidate_dates", "april_bins", "april_summary")
FLIGHT, SAT = "2022-04-20", "2023-04-22"
KEYS = ("NDVI", "NDMI", "DMCI")  # DMCI is the archive name for normalized SWIR contrast
WINDOW = (40, 155)  # Day of year. Only the displayed window is restricted.
ORANGE, BLUE = "#BD511F", "#1D619D"
TEAL, PURPLE = "#00786E", "#5854A0"
MUTED, GRID = "#637C89", "#DCE5E9"
YEARS = {2022: (FLIGHT, ORANGE, "o", "-"), 2023: (SAT, BLUE, "s", (0, (4, 2)))}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def extract_data():
    """Read full-season LOESS outputs and verify the date ranking against the rasters."""
    import rasterio

    series = PROJECT / "2_year_comparison"
    dm = pd.read_csv(series / "date_means.csv")
    obs = dm.loc[dm.good, ["date", "year", "doy", "NDVI_mean", "NDMI_mean"]].copy()
    n_before = len(dm)
    obs = obs.dropna(subset=["NDVI_mean", "NDMI_mean"], how="all")
    n_after = len(obs)
    print(f"HLS dates with adequate valid coverage: {n_after} of {n_before} dates.")
    fits = pd.read_csv(series / "curves_daily.csv",
                       usecols=["doy", "NDVI_2022", "NDVI_2023", "NDMI_2022", "NDMI_2023"])
    # The seasonal SDs in Eq. S1 differ from the two-date SDs for site selection.
    spring = dm.loc[dm.doy.between(60, 151)]
    scales = spring[[k + "_sd" for k in KEYS]].median().to_numpy()
    check(np.all(scales > 0), "Invalid spring standardization factors")
    table = pd.read_csv(HERE / "tables" / "date_pixels.csv")
    cand = table.loc[(table.support == "fixed_EMIT") & (table.emit_date == SAT)].copy()
    cand = cand.sort_values("shift_date").reset_index(drop=True)
    check(cand.shift_date.nunique() == len(cand) == 13, "Expected 13 distinct flights")
    pair = cand.loc[cand.shift_date == FLIGHT].iloc[0]
    check(cand.hls23.nunique() == 1 and pair.hls23 == SAT, "Satellite date must be fixed")

    rasters = {}
    grid = None
    for day in sorted(set(cand.hls22) | set(cand.hls23)):
        name = PROJECT / "HLS_timeseries" / "indices" / f"HLS_indices_{day}.tif"
        with rasterio.open(name) as ds:
            if grid is None:
                grid = (ds.crs, ds.transform, ds.shape)
            check(grid == (ds.crs, ds.transform, ds.shape), f"Grid mismatch on {day}")
            bands = [ds.descriptions.index(k) + 1 for k in KEYS]
            rasters[day] = ds.read(bands, masked=True).filled(np.nan).reshape(3, -1)

    valid = {key: np.isfinite(arr).all(axis=0) for key, arr in rasters.items()}
    common = np.logical_and.reduce(list(valid.values()))
    check((cand.n_pixel == common.sum()).all(), "Common mask differs from the date analysis")
    ref = rasters[pair.hls23][:, common].astype(float)
    dscores = []
    for day in cand.hls22:
        diff = ref - rasters[day][:, common]
        dscores.append(np.mean(np.abs(diff) / scales[:, None]))
    check(np.allclose(dscores, cand.D_pixel, atol=1e-8, rtol=0), "Verify date scores")
    scores = cand[["shift_date", "emit_date", "hls22", "hls23", "n_pixel"]].copy()
    scores["D"] = dscores
    scores["rank"] = scores.D.rank(method="min").astype(int)
    for key, scale in zip(("NDVI", "NDMI", "SWIR_contrast"), scales):
        scores["sd_" + key] = scale

    # The April-only mask covers more pixels than the all-date intersection.
    both = valid[pair.hls22] & valid[pair.hls23]
    raw = table.loc[(table.support == "pairwise") & (table.shift_date == FLIGHT)
                    & (table.emit_date == SAT)].iloc[0]
    check(both.sum() == raw.n_pixel, "April mask differs from the paired analysis")
    delta = rasters[pair.hls23][:2, both].astype(float) - rasters[pair.hls22][:2, both]
    # Bins have width 0.01. Put zero at an edge so it separates negative and positive bins.
    edges = np.arange(-110, 111) / 100
    bins = pd.DataFrame({"left": edges[:-1], "right": edges[1:]})
    stats = []
    for key, values in zip(KEYS[:2], delta):
        n = len(values)
        bins[key] = np.histogram(values, edges)[0]
        check(bins[key].sum() == n, "Histogram excludes observations")
        positive = int((values > 0).sum())
        mean = values.mean()
        check(abs(mean - raw[key + "_bias"]) < 1e-8 and
              abs(positive / n - raw[key + "_share_positive"]) < 1e-8, "Verify April statistics")
        stats.append(dict(index=key, hls22=pair.hls22, hls23=pair.hls23, n_pixel=n,
                          mean=mean, positive=positive, ties=int((values == 0).sum()),
                          pct_positive=100 * positive / n))
    return obs, fits, scores, bins, pd.DataFrame(stats)


def style():
    # Keep the same settings if the single script is copied without the style file.
    defaults = study.VIZ / "manuscript.mplstyle"
    if defaults.is_file():
        plt.style.use(str(defaults))
    else:
        plt.rcParams.update({
            "axes.labelweight": "bold", "savefig.dpi": 1000,
            "text.color": "black", "axes.titlecolor": "black",
            "axes.edgecolor": "black", "axes.labelcolor": "black",
            "xtick.color": "black", "ytick.color": "black",
            "xtick.labelcolor": "black", "ytick.labelcolor": "black",
        })
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
        "font.size": 7.5, "axes.labelsize": 7.6, "xtick.labelsize": 6.9, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "xtick.major.size": 2.6, "ytick.major.size": 2.6, "axes.labelpad": 4.4,
        "xtick.major.width": 0.55, "ytick.major.width": 0.55, "xtick.major.pad": 3.2,
        "ytick.major.pad": 3.2,
        "axes.facecolor": "white", "figure.facecolor": "white", "savefig.facecolor": "white",
        "svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42,
        "mathtext.fontset": "dejavusans", "svg.hashsalt": "SHIFT-HLS",
    })


def heading(ax, tag, title):
    ax.text(0, 1.056, f"({tag})", transform=ax.transAxes, weight="bold", size=10.7)
    ax.text(.092, 1.056, title, transform=ax.transAxes, weight="bold", size=8.6)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=.48)


def calendar(ax):
    ax.set_xlim(WINDOW[0] - 2, WINDOW[1])
    ax.set_xticks([46, 60, 74, 91, 105, 121, 135, 152],
                  ["15 Feb", "1 Mar", "15 Mar", "1 Apr", "15 Apr", "1 May", "15 May", "1 Jun"])


def annotate(ax, text, point, position, color, align):
    ax.annotate(text, xy=point, xytext=position, color=color, fontsize=7.25, weight="bold",
                ha=align, va="center", zorder=6,
                arrowprops=dict(arrowstyle="-", shrinkA=1.6, shrinkB=4.2, lw=.72, color=color))


def seasonal(ax, key, obs, fits):
    calendar(ax)
    ax.set_xlabel("Calendar date")
    ax.set_ylabel("Regional mean " + key)
    if key == "NDVI":
        ax.set_ylim(.40, .77)
        ax.set_yticks([.4, .5, .6, .7])
        label_y = (.477, .732)
    else:
        ax.set_ylim(-.05, .295)
        ax.set_yticks([-.05, 0, .05, .10, .15, .20, .25])
        label_y = (.026, .270)
    ax.axvspan(pd.Timestamp(FLIGHT).dayofyear, pd.Timestamp(SAT).dayofyear,
               color="#DBE4EB", alpha=.88, lw=0, zorder=0)
    fit = fits.loc[fits.doy.between(*WINDOW)].set_index("doy")
    for y, ytext in zip(YEARS, label_y):
        date, col, symbol, ls = YEARS[y]
        dd = pd.Timestamp(date).dayofyear
        pts = obs.loc[(obs.year == y) & obs.doy.between(*WINDOW)].dropna(subset=[key + "_mean"])
        print(f"{key} {y}: {len(pts)} plotted dates, {obs.loc[obs.year == y, key+'_mean'].count()} fitted")
        curve = fit[f"{key}_{y}"]
        check(np.isfinite(curve).all(), "Gap in seasonal fits")
        ax.plot(curve.index, curve, color=col, lw=1.25, ls=ls, zorder=2)
        ax.plot(pts.doy, pts[key + "_mean"], marker=symbol, color=col, mew=.45,
                mec="white", ms=3.5, ls="none", zorder=3)
        ax.plot(dd, curve[dd], marker=symbol, ms=7.7, mfc="none", mec=col, mew=1, zorder=5)
        annotate(ax, f"{int(date[-2:])} Apr {y}", (dd, curve[dd]),
                 (99 if y == 2022 else 122, ytext), col, "right" if y == 2022 else "left")


def candidates(ax, scores):
    calendar(ax)
    ax.set_xlabel("AVIRIS-NG acquisition in 2022")
    ax.set_ylim(.55, 1.52)
    ax.set_yticks([.6, .8, 1, 1.2, 1.4])
    ax.set_ylabel("Mean absolute standardized\ndifference, D")
    dates = pd.to_datetime(scores.shift_date)
    best = scores.D.idxmin()
    used = scores.index[scores.shift_date == FLIGHT][0]
    check(best != used, "Review date annotations after changing inputs")
    regular = ~scores.index.isin([best, used])
    ax.scatter(dates.dt.dayofyear[regular], scores.D[regular], s=21, color=MUTED,
               edgecolors="white", lw=.48, zorder=3)
    for ix, marker, color, pos, text in [
            (best, "D", TEAL, (46, 1.063), "Closest match"),
            (used, "s", ORANGE, (82, 1.266), "Selected flight")]:
        stamp, d = dates.loc[ix], scores.D.loc[ix]
        ax.scatter(stamp.dayofyear, d, color=color, s=34, marker=marker,
                   edgecolors="white", lw=.58, zorder=4)
        a = stamp.strftime("%d %b").lstrip("0")
        annotate(ax, f"{a}  (D = {d:.3f})", (stamp.dayofyear, d), pos, color, "left")
        ax.text(pos[0], pos[1] + .068, text, va="center", ha="left", size=7.0)


def differences(ax, bins, stats):
    ax.set_xlabel("HLS index difference, Δ (2023 − 2022)")
    ax.set_ylabel("Pixels per 0.01 bin (%)")
    ax.set_xlim(bins.left.min(), bins.right.max())
    ax.set_xticks([-1, -.5, 0, .5, 1], ["−1.0", "−0.5", "0", "0.5", "1.0"])
    ax.set_ylim(0, 6)
    ax.set_yticks([0, 2, 4, 6])
    ax.axvline(0, ls=(0, (3, 2.3)), lw=.8, color="#51656D", zorder=1)
    centers = (bins.left + bins.right) / 2
    for x, val in [(.286, "Mean Δ"), (.421, "Δ > 0")]:
        ax.text(x, .94, val, transform=ax.transAxes, ha="center", va="center",
                fontsize=6.9, weight="bold")
    for key, col, ls, y in [("NDVI", TEAL, "-", .85), ("NDMI", PURPLE, (0, (3.2, 1.75)), .755)]:
        row = stats.loc[stats["index"] == key].iloc[0]
        check(bins[key].sum() == row.n_pixel, "Check histogram totals")
        freq = 100 * bins[key] / row.n_pixel
        check(freq.max() < 6, "Adjust frequency axis")
        ax.plot(centers, freq, lw=1.28, color=col, ls=ls, zorder=3)
        ax.plot([.035, .103], [y, y], transform=ax.transAxes, color=col, ls=ls, lw=1.28)
        ax.text(.12, y, key, color=col, transform=ax.transAxes, weight="bold",
                fontsize=7, ha="left", va="center")
        for x, val in [(.286, f"{row['mean']:+.3f}"), (.421, f"{row.pct_positive:.1f}%")]:
            ax.text(x, y, val, transform=ax.transAxes, fontsize=7, ha="center", va="center")


def export(data, out, qa):
    obs, fits, scores, bins, stats = data
    style()
    fig, axs = plt.subplots(2, 2, figsize=(180 / 25.4, 134 / 25.4), dpi=1000)
    fig.subplots_adjust(left=.092, right=.976, bottom=.107, top=.926, hspace=.443, wspace=.268)
    titles = ["Canopy greenness", "Moisture-sensitive reflectance",
              "Candidate SHIFT dates for 22 Apr 2023", "Pixel differences for the April pair"]
    for ax, tag, name in zip(axs.flat, "abcd", titles):
        heading(ax, tag, name)
    seasonal(axs[0, 0], "NDVI", obs, fits)
    seasonal(axs[0, 1], "NDMI", obs, fits)
    candidates(axs[1, 0], scores)
    differences(axs[1, 1], bins, stats)
    fig.canvas.draw()
    # Check the physical grid even when redrawing the CSV bundle without the QA tools.
    rect = np.array([ax.get_window_extent().bounds for ax in axs.flat]) * 72 / fig.dpi
    check(np.ptp(rect[:, 2:], axis=0).max() < 1.5 and
          np.max(np.abs(rect[:2, 0] - rect[2:, 0])) < 1.5 and
          np.max(np.abs(rect[::2, 1] - rect[1::2, 1])) < 1.5, "Misaligned axes")
    fig.savefig(out / "Fig_S1.pdf")
    fig.savefig(out / "Fig_S1.svg")
    fig.savefig(out / "Fig_S1.png")
    fig.savefig(out / "Fig_S1.tiff", pil_kwargs={"compression": "tiff_lzw"})
    # Update previously linked preview files without generating a second resolution.
    if (out / "Fig_S1_preview.png").exists():
        copyfile(out / "Fig_S1.png", out / "Fig_S1_preview.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv-dir", type=Path, help="Redraw from the five figure source CSVs.")
    parser.add_argument("--out", type=Path, help="Override figure output directory.")
    args = parser.parse_args()
    portable = (HERE / "source_data" / "candidate_dates.csv").is_file()
    out = args.out or (HERE if portable else HERE / "figures" / "Fig_S1")
    out.mkdir(exist_ok=True, parents=True)
    src = args.csv_dir or (HERE / "source_data" if portable else None)
    if src:
        data = [pd.read_csv(src / f"{key}.csv", float_precision="round_trip") for key in CSV]
    else:
        data = extract_data()
    dest = out / "source_data"
    dest.mkdir(exist_ok=True)
    if not src or src.resolve() != dest.resolve():
        for key, table in zip(CSV, data):
            table.to_csv(dest / f"{key}.csv", index=False)
    print(data[2][["shift_date", "hls22", "hls23", "n_pixel", "D", "rank"]].to_string(index=False))
    print(data[4].to_string(index=False))
    qa = out / "qa" if portable or args.out else HERE / "qa" / "Fig_S1"
    export(data, out, qa)
    print(f"Figure exported to {out}")


if __name__ == "__main__":
    main()
