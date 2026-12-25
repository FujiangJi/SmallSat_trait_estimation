"""Build Fig. S17 from SHIFT validation results or redraw it from the bundled CSVs."""
import study_paths as study
import argparse
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = study.output_dir('7_temporal_revision')
GROUPS = ["full", "C050", "mid", "high", "outside_low", "control", "refit"]
SCREENS = ["C025", "C050", "C075", "C100", "onlyNDVI", "noNDVI", "all3low", "bothlow"]
TRAITS = {
    "chl_area": "Chl a+b", "LWC_area": "LWC", "LWC": "LDMC",
    "LMA": "LMA", "lignin": "Lignin", "cellulose": "Cellulose",
    "hemicellulose": "Hemicellulose", "%C": "Carbon", "nitrogen": "Nitrogen",
    "phenolics_mg_g": "Phenolics", "phosphorus": "Phosphorus",
    "potassium": "Potassium", "sulfur": "Sulfur",
}
FILES = ["r2_pairs", "rmse_groups", "rmse_traits", "rmse_by_model_trait"]
NBOOT = 1000
BLUE, TEAL, ORANGE, GRID = "#1D619D", "#00786E", "#BD511F", "#DCE5E9"


def check(ok, what):
    if not ok:
        raise ValueError(what)


def site_masks(tab):
    c = tab.hls_mean_abs_z
    z = tab[["hls_NDVI_z", "hls_NDMI_z", "hls_DMCI_z"]].abs()
    check(np.allclose(c, z.mean(axis=1, skipna=False), atol=2e-6, equal_nan=True),
          "Check the HLS change score definition")
    return {
        "full": tab.x.notna(), "C050": c < .5, "mid": (c >= .5) & (c < 1),
        "high": c >= 1, "outside_low": (c < .5) & tab.in_fusion_train_area.eq(0),
        "control": c < .5, "refit": c < .5,
        "C025": c < .25, "C075": c < .75, "C100": c < 1,
        "onlyNDVI": z.hls_NDVI_z < .5,
        "noNDVI": z[["hls_NDMI_z", "hls_DMCI_z"]].mean(axis=1) < .5,
        "all3low": z.lt(.5).all(axis=1), "bothlow": (c < .5) & (tab.s2_mean_abs_z < .5)
    }


def paired_reductions(tab, items):
    """Apply identical block multiplicities to all sources, traits and splits.

    Row zero uses each block once. Remaining rows are conditional bootstrap draws.
    This is the 1 km procedure of 04_blocks.py, restricted to the 5 m comparison.
    """
    unique = np.unique(np.concatenate([ids for ids, _ in items]))
    xy = tab.loc[unique, ["x", "y"]].to_numpy()
    blocks, which = np.unique(np.floor(xy / 1000), axis=0, return_inverse=True)
    by_id = pd.Series(which.ravel(), index=unique)
    nb = len(blocks)
    # Randomness is restricted to the bootstrap counts of observed spatial blocks.
    draws = np.random.default_rng(86011).multinomial(nb, np.full(nb, 1/nb), size=NBOOT)
    weights = np.vstack([np.ones(nb), draws])
    shape = items[0][1].shape[1:]
    avg = np.zeros((len(weights), *shape))
    for ids, sqerr in items:
        bins = by_id.loc[ids].to_numpy()
        block_sum = np.zeros((nb, np.prod(shape)))
        np.add.at(block_sum, bins, sqerr.reshape(len(ids), -1))
        count = weights @ np.bincount(bins, minlength=nb)
        check(np.all(count > 0), "Empty validation split in bootstrap")
        avg += np.sqrt((weights @ block_sum) / count[:, None]).reshape(avg.shape) / len(items)
    check(np.all(avg[:, 0] > 0), "PlanetScope RMSE must be positive")
    return 100 * (1 - avg[:, 1:] / avg[:, :1]), len(unique), nb


def interval(values):
    lower, upper = np.percentile(values[1:], [2.5, 97.5])
    return dict(reduction_pct=values[0], lower=lower, upper=upper)


def convert_ldmc(pairs, cache, masks, sources, idx):
    """Convert both sides of each prediction pair to dry matter (% fresh weight).

    SHIFT LWC is water as a percentage of fresh weight. The independent
    area-based variable LWC_area is retained unchanged. Neither fit is rerun.
    """
    folders = {"full": "5_random_modeling_clean", "refit": "5_random_modeling_clean_stable"}
    for scenario, splits in cache.items():
        for col, source in enumerate(sources + (["EMIT"] if scenario == "full" else [])):
            scores = []
            for split, (ids, err2) in enumerate(splits):
                if scenario == "control":
                    with np.load(HERE / "matched_control" / f"{source}_LWC_split{split}.npz") as z:
                        np.testing.assert_array_equal(z["val"], ids)
                        obs, pred = z["truth"], z["pred"]
                else:
                    path = HERE.parent / folders[scenario] / source / f"LWC_split{split}_df.csv"
                    raw = pd.read_csv(path, usecols=["point_id", "LWC", "mean"])
                    np.testing.assert_array_equal(raw.point_id.to_numpy(), ids)
                    obs, pred = raw.LWC.to_numpy(), raw["mean"].to_numpy()
                obs_dm, pred_dm = 100.0 - obs, 100.0 - pred
                if source != "EMIT":
                    sq = (pred_dm - obs_dm) ** 2
                    np.testing.assert_allclose(sq, err2[:, col, idx], rtol=1e-10, atol=1e-10)
                    err2[:, col, idx] = sq
                if scenario == "full":
                    row = []
                    for group in ("C050", "high"):
                        take = masks[group].loc[ids].to_numpy()
                        row.append(np.corrcoef(obs_dm[take], pred_dm[take])[0, 1] ** 2)
                    scores.append(row)
            if scores:
                keep = pairs.source.eq(source) & pairs.trait.eq("LWC")
                cols = ["r2_low", "r2_high"]
                check(keep.sum() == 1, "Missing source–trait pair for LDMC")
                means = np.mean(scores, axis=0)
                np.testing.assert_allclose(pairs.loc[keep, cols].to_numpy()[0], means, atol=1e-10)
                pairs.loc[keep, cols] = means
    print("LDMC checked for all splits and sources against archived R² and squared errors.")


def extract_data():
    """Use the same order of traits and products as the saved prediction arrays."""
    cfg = json.loads((HERE.parent / "5_random_modeling_clean/run_config.json").read_text())
    fused = cfg["sources"][3:12]
    traits = cfg["traits"]
    check(len(fused) == 9 and set(traits) == set(TRAITS), "Unexpected study configuration")
    check(not set(fused).intersection(["EMIT", "EMIT_5m", "Planet", "GUIDED_MSAHFNET"]),
          "Check fusion source keys")
    tables = HERE / "tables"
    metrics = pd.read_csv(tables / "metrics_splits.csv")
    data = metrics.loc[metrics.group.isin(["C050", "high"]) &
                       metrics.source.isin(["Planet", "EMIT"] + fused)]
    by_pair = data.groupby(["source", "trait", "group"])
    check(by_pair.size().eq(5).all() and by_pair.split.nunique().eq(5).all(),
          "Each pair requires five distinct splits")
    pairs = by_pair.r2.mean().unstack().reset_index().rename(
        columns={"C050": "r2_low", "high": "r2_high"})
    pairs["reference_m"] = np.where(pairs.source.eq("EMIT"), 60, 5)
    pairs["product"] = pairs.source.replace({"Planet": "PlanetScope", **dict.fromkeys(fused, "Fused HR-HSI")})
    cols = ["point_id", "x", "y", "keep_main", "veg60_ok", "hls_mean_abs_z", "s2_mean_abs_z",
            "in_fusion_train_area", "hls_NDVI_z", "hls_NDMI_z", "hls_DMCI_z"]
    tab = pd.read_csv(HERE.parent / "4_sample_table_clean/sample_table.csv", usecols=cols)
    tab = tab.query("keep_main == 1 and veg60_ok == 1").set_index("point_id").sort_index()
    check(len(tab) == 19152 and not tab[["x", "y"]].duplicated().any(), "Unexpected site sample")
    masks = site_masks(tab)
    sources = ["Planet"] + fused
    cache = {}
    for scenario in ["full", "refit", "control"]:
        cache[scenario] = []
        for j in range(5):
            with np.load(HERE / f"cache/{scenario}{j}.npz") as z:
                ids = z["ids"]
                keep = [list(z["sources"]).index(s) for s in sources]
                err = z["err2"][:, keep, :]
            check(err.shape == (len(ids), 10, 13) and np.isfinite(err).all(), "Invalid errors")
            cache[scenario].append((ids, err))
    for (a, _), (b, _) in zip(cache["control"], cache["refit"]):
        check(len(a) == 1369 and np.array_equal(a, b) and masks["C050"].loc[a].all(),
              "Refits require exactly the same low-change validation sites")

    convert_ldmc(pairs, cache, masks, sources, traits.index("LWC"))
    groups, breakdown, per_pair = [], [], []
    for key in dict.fromkeys(GROUPS + SCREENS):
        scenario = key if key in ("control", "refit") else "full"
        subset = []
        for ids, errors in cache[scenario]:
            take = masks[key].loc[ids].to_numpy()
            subset.append((ids[take], errors[take]))
        red, n, nb = paired_reductions(tab, subset)
        sizes = [len(row[0]) for row in subset]
        groups.append(dict(group=key, calibration=scenario, n_min=min(sizes), n_max=max(sizes),
                           unique_test_sites=n, occupied_blocks=nb, **interval(np.median(red, axis=(1, 2)))))
        for k, trait in enumerate(traits):
            for r, source in enumerate(fused):
                per_pair.append(dict(group=key, source=source, trait=trait, reduction_pct=red[0, r, k]))
            if key in ("full", "C050"):
                breakdown.append(dict(group=key, trait=trait, label=TRAITS[trait],
                                      **interval(np.median(red[:, :, k], axis=1))))
    groups = pd.DataFrame(groups)
    breakdown = pd.DataFrame(breakdown)
    per_pair = pd.DataFrame(per_pair)
    # Verify all displayed estimates against archived five-split results.
    for table, frame, keys, column in [
        ("summary", groups, ["group"], "median_RMSE_reduction_pct"),
        ("by_trait", breakdown, ["group", "trait"], "median_RMSE_reduction_pct"),
        ("contrasts", per_pair, ["group", "source", "trait"], "reduction_pct")
    ]:
        old = pd.read_csv(tables / f"{table}.csv").query("baseline == 'Planet'").set_index(keys)
        new = frame.set_index(keys)
        np.testing.assert_allclose(new.reduction_pct, old.loc[new.index, column], atol=1e-9)
    old = pd.read_csv(tables / "blocks.csv").query("baseline == 'Planet' and block_km == 1")
    fields = ["reduction_pct", "lower", "upper"]
    np.testing.assert_allclose(groups.set_index("group").loc[GROUPS, fields],
                               old.set_index("group").loc[GROUPS, fields], atol=1e-9)
    return [pairs, groups, breakdown, per_pair]


def validate(data):
    pairs, groups, breakdown, per_pair = data
    check(len(pairs) == 143 and pairs[["r2_low", "r2_high"]].notna().all().all(),
          "Missing low/high pairs")
    check(np.array_equal(pairs.reference_m, np.where(pairs.source.eq("EMIT"), 60, 5)),
          "Reference scale mismatch")
    check(not pairs.source.isin(["EMIT_5m", "GUIDED_MSAHFNET"]).any(), "Unexpected source in panel a")
    for name, n in [("PlanetScope", 13), ("EMIT", 13), ("Fused HR-HSI", 117)]:
        sub = pairs.loc[pairs["product"].eq(name)]
        check(len(sub) == n, "Wrong number of points")
        print(name, "below the 1:1 line", int((sub.r2_high < sub.r2_low).sum()), "/", n)
    check(set(groups.group) == set(GROUPS + SCREENS) and groups.group.is_unique, "Missing group")
    check(per_pair.groupby("group").size().eq(117).all(), "Wrong reduction denominator")
    check(not per_pair.source.isin(["EMIT", "EMIT_5m", "GUIDED_MSAHFNET"]).any(),
          "RMSE comparisons must be 5 m fusion versus 5 m PlanetScope")
    print("R2 maxima", pairs.r2_low.max(), pairs.r2_high.max())
    print(groups[["group", "reduction_pct", "lower", "upper"]].round(3).to_string(index=False))
    print("Trait interval range", breakdown.lower.min(), breakdown.upper.max())


def set_style():
    plt.style.use(str(study.VIZ / "manuscript.mplstyle"))
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
        "font.size": 7.5, "axes.labelsize": 7.6, "xtick.labelsize": 6.9, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6,
        "xtick.major.size": 2.6, "ytick.major.size": 2.6, "axes.labelpad": 4.4,
        "xtick.major.width": .55, "ytick.major.width": .55, "xtick.major.pad": 3.2,
        "ytick.major.pad": 3.2, "axes.facecolor": "white", "figure.facecolor": "white",
        "savefig.facecolor": "white", "pdf.fonttype": 42, "svg.fonttype": "none",
        "ps.fonttype": 42, "svg.hashsalt": "SHIFT-site-sensitivity",
    })


def heading(ax, tag, title):
    ax.text(0, 1.056, f"({tag})", transform=ax.transAxes, weight="bold", size=10.7)
    ax.text(.106, 1.056, title, transform=ax.transAxes, weight="bold", size=8.6)
    ax.set_axisbelow(True)


def paired_r2(ax, pairs):
    heading(ax, "a", "Validation R² by spectral change")
    # Leave space below zero for the square whose centre is at R² = 0.006.
    ax.set(xlim=(-.011, .8), ylim=(-.011, .8), xticks=np.arange(5)/5, yticks=np.arange(5)/5,
           xlabel="R² for low-change pixels", ylabel="R² for high-change pixels")
    ax.plot([0, .8], [0, .8], color="#586B75", lw=.8, ls=(0, (4, 3)), zorder=1)
    styles = [("Fused HR-HSI", "o", TEAL, 15), ("PlanetScope", "s", BLUE, 21), ("EMIT", "^", ORANGE, 32)]
    ax.text(.036, .958, "Source", transform=ax.transAxes, size=6.9, weight="bold", va="center")
    ax.text(.634, .958, "Below 1:1", transform=ax.transAxes, size=6.9,
            weight="bold", ha="right", va="center")
    for r, (product, marker, color, size) in enumerate(styles):
        pts = pairs.loc[pairs["product"].eq(product)]
        n_lower = int((pts.r2_high < pts.r2_low).sum())
        res = int(pts.reference_m.iloc[0])
        ax.scatter(pts.r2_low, pts.r2_high, s=size, marker=marker, facecolor=color,
                   edgecolor="white", linewidth=.42, alpha=.72 if r == 0 else .98, zorder=r+2)
        y = .888 - r * .069
        ax.scatter(.055, y, marker=marker, color=color, s=size, linewidth=0,
                   transform=ax.transAxes, zorder=5)
        ax.text(.096, y, f"{product} ({res} m)", va="center", size=6.8, transform=ax.transAxes)
        ax.text(.634, y, f"{n_lower}/{len(pts)}", va="center", ha="right", size=6.8,
                transform=ax.transAxes)
    ax.text(.963, .881, "1:1", transform=ax.transAxes, ha="right", va="center", size=6.8)


def whiskers(ax, frame, y, color, marker, *, fill=True, ms=4.6, label=None):
    x = frame.reduction_pct.to_numpy()
    err = np.vstack([x - frame.lower.to_numpy(), frame.upper.to_numpy() - x])
    ax.errorbar(x, y, xerr=err, fmt=marker, ms=ms, ecolor=color, elinewidth=1.0,
                capsize=1.35, capthick=.78, markeredgewidth=.78,
                mfc=color if fill else "white", mec=color, color=color,
                zorder=4, label=label)


def group_panel(ax, df, screens=False):
    if screens:
        heading(ax, "d", "Sensitivity to low-change criteria")
        keys = SCREENS
        labels = ["C < 0.25", "C < 0.50 (primary)", "C < 0.75", "C < 1.00",
                  "NDVI only", "NDMI + SWIR contrast", "All three below cutoff", "HLS + Sentinel-2"]
        split = 4
        sections = ["HLS score threshold", "Alternative criteria (cutoff = 0.5)"]
    else:
        heading(ax, "b", "Validation and calibration subsets")
        keys = GROUPS
        labels = ["All pixels", "Low change", "Intermediate", "High change",
                  "Low, outside footprint", "Mixed calibration", "Low-change calibration"]
        split = 5
        sections = ["Fixed PLSR models", "Refitted PLSR models"]
    rows = df.set_index("group").loc[keys]
    y = np.arange(1, len(rows) + 1, dtype=float)
    y[split:] += 1.13
    ax.set(xlim=(0, 15), xticks=[0, 3, 6, 9, 12, 15], ylim=(y[-1]+.71, -.49),
           xlabel="RMSE reduction (%)")
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0, pad=4.8)
    trans = ax.get_yaxis_transform()
    ax.axhline(split + .6, lw=.62, color="#BCCDD4", zorder=1)
    ax.text(.982, 0, "Median", size=6.9, weight="bold", ha="right", va="center", transform=trans)
    for j, part in enumerate([slice(None, split), slice(split, None)]):
        locs = y[part]
        h = 0 if j == 0 else split + 1.18
        ax.text(.035, h, sections[j], size=7.0, weight="bold", va="center", transform=trans)
        ax.vlines([3, 6, 9, 12], locs[0] - .48, locs[-1] + .48, lw=.5, color=GRID, zorder=0)
        refit = j == 1 and not screens
        whiskers(ax, rows.iloc[part], locs, BLUE if refit else TEAL,
                 "D" if refit else "o", ms=4.1 if refit else 4.5)
    for yp, val in zip(y, rows.reduction_pct):
        ax.text(.982, yp, f"{val:.2f}%", size=7.0, ha="right", va="center", transform=trans)


def by_trait(ax, df):
    heading(ax, "c", "RMSE reduction by trait")
    y = np.arange(len(TRAITS))
    ax.set(xlim=(0, 18), xticks=np.arange(0, 19, 3), ylim=(12.67, -1.92),
           xlabel="RMSE reduction (%)")
    ax.set_yticks(y, list(TRAITS.values()))
    ax.tick_params(axis="y", length=0, pad=4.8)
    for i in y[::2]:
        ax.axhspan(i-.5, i+.5, facecolor="#F1F5F7", edgecolor="none", zorder=0)
    ax.vlines([3, 6, 9, 12, 15], -.5, 12.5, lw=.5, color=GRID, zorder=1)
    for key, label, offset, marker, color in [
            ("full", "All pixels", -.195, "o", BLUE),
            ("C050", "Low-change pixels", .195, "D", TEAL)]:
        rows = df.loc[df.group.eq(key)].set_index("trait").loc[list(TRAITS)]
        whiskers(ax, rows, y+offset, color, marker, fill=(key == "C050"),
                 ms=3.2 if key == "C050" else 3.55, label=label)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.005), ncol=2, frameon=False,
              borderpad=0, borderaxespad=.38, handlelength=1.65, handletextpad=.65,
              columnspacing=1.25, fontsize=7.0)


def export(data, out, qa):
    set_style()
    fig, axs = plt.subplots(2, 2, figsize=(180/25.4, 168/25.4), dpi=1000)
    fig.subplots_adjust(left=.125, right=.975, bottom=.085, top=.940, wspace=.51, hspace=.36)
    paired_r2(axs[0, 0], data[0])
    group_panel(axs[0, 1], data[1])
    by_trait(axs[1, 0], data[2])
    group_panel(axs[1, 1], data[1], screens=True)
    fig.canvas.draw()
    rect = np.array([ax.get_window_extent().bounds for ax in axs.flat]) * 72 / fig.dpi
    check(np.ptp(rect[:, 2:], axis=0).max() < 1.5 and
          np.max(np.abs(rect[:2, 0] - rect[2:, 0])) < 1.5 and
          np.max(np.abs(rect[::2, 1] - rect[1::2, 1])) < 1.5, "Misaligned axes")
    fig.savefig(out / "Fig_S17.pdf")
    fig.savefig(out / "Fig_S17.svg")
    fig.savefig(out / "Fig_S17.png", dpi=1000)
    fig.savefig(out / "Fig_S17.tiff", dpi=1000, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv-dir", type=Path, help="Redraw from four figure data CSV files.")
    parser.add_argument("--out", type=Path, help="Override the figure output directory.")
    args = parser.parse_args()
    portable = (HERE / "source_data/r2_pairs.csv").is_file()
    out = args.out or (HERE if portable else HERE / "figures/Fig_S17")
    out.mkdir(exist_ok=True, parents=True)
    src = args.csv_dir or (HERE / "source_data" if portable else None)
    if src:
        data = [pd.read_csv(src / f"{key}.csv", float_precision="round_trip") for key in FILES]
    else:
        data = extract_data()
    # Keep archive identifiers for traceability, with separate manuscript labels.
    for frame in (data[0], data[2], data[3]):
        frame["label"] = frame["trait"].map(TRAITS)
        check(frame["label"].notna().all(), "Unknown archive trait")
    validate(data)
    dest = out / "source_data"
    dest.mkdir(exist_ok=True)
    if not src or src.resolve() != dest.resolve():
        for key, table in zip(FILES, data):
            table.to_csv(dest / f"{key}.csv", index=False)
    qa = out / "qa" if portable or args.out else HERE / "qa/Fig_S17"
    export(data, out, qa)
    print(f"Figure exported to {out}")


if __name__ == "__main__":
    main()
