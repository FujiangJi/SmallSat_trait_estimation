"""Rebuild supplementary Fig. S2 from validation predictions or the data bundle.

The density matrix shows the five random holdouts.
The original area-based water column and fresh-weight percentages are separate.
"""
import study_paths as study
import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import NullFormatter, NullLocator
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd

HERE = study.output_dir('7_temporal_revision')
PAIR_FILE = "validation_pairs.npz"
PORTABLE = (HERE / "source_data" / PAIR_FILE).is_file()

# The rows and columns follow the original notebook, with the labels used in Fig. 4.
models = ["EMIT", "Planet", "DSSFNET", "MSHFNET", "MSAHFNET", "SSFCNN",
          "TFNET", "CONSSFCNN", "RESTFNET", "MSDCNN", "SSRNET"]
traits = ['chl_area', 'LWC_area', 'LWC', 'LMA', 'lignin', 'cellulose', 'hemicellulose',
          '%C', 'nitrogen', 'phenolics_mg_g', 'phosphorus', 'potassium', 'sulfur']
ylabels = ["EMIT", "PlanetScope", "DSSFNet", "MSHFNet", "MSAHFNet", "SSFCNN",
           "TFNet", "ConSSFCNN", "ResTFNet", "MSDCNN", "SSRNet"]
tr_names = dict(zip(traits, [
    "Chl a+b", "LWC", "LDMC", "LMA", "Lignin", "Cellulose", "Hemicellulose",
    "Carbon", "Nitrogen", "Phenolics", "Phosphorus", "Potassium", "Sulfur"
]))
units = dict(zip(traits, [
    "(μg cm⁻²)", "(mol m⁻²)", "(% FW)", "(g m⁻²)", "(mg g⁻¹)", "(mg g⁻¹)", "(mg g⁻¹)",
    "(% DM)", "(mg g⁻¹)", "(mg g⁻¹)", "(mg g⁻¹)", "(mg g⁻¹)", "(mg g⁻¹)"
]))
model_names = dict(zip(models, ylabels))
n_train, n_test, n_splits = 15321, 3831, 5

def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_predictions(root):
    """Read 715 original held-out prediction files in the revised Fig. 4 order."""
    data_path = root.parent / "5_random_modeling_clean"
    cfg = json.loads((data_path / "run_config.json").read_text())
    check(cfg["traits"] == traits and not cfg["stable_only"], "Expected full-sample fits")
    cols = [prefix+t for prefix in ("HR_", "upscaled_") for t in traits]
    table = pd.read_csv(root.parent / "4_sample_table_clean/sample_table.csv",
                        usecols=["point_id", "keep_main", "veg60_ok", "x", "y"]+cols)
    table = table.query("keep_main == 1 and veg60_ok == 1").set_index("point_id")
    check(len(table) == n_train+n_test and not table[["x","y"]].duplicated().any(),
          "The validation protocol requires 19,152 unique locations")
    val = np.empty((n_splits, n_test), dtype=int)
    for j in range(n_splits):
        part = pd.read_csv(data_path / "splits" / f"split{j}_ids.csv")
        cal = part.loc[part.set == "cal", "point_id"].to_numpy()
        val[j] = np.sort(part.loc[part.set == "val", "point_id"].to_numpy())
        check(len(cal) == n_train and part.point_id.is_unique and set(part.point_id)==set(table.index),
              f"Invalid calibration or validation IDs in split {j}")
    refs = np.empty((2, n_splits, n_test, len(traits)))
    for i, prefix in enumerate(("HR_", "upscaled_")):
        refs[i] = table.loc[val.ravel(), [prefix+t for t in traits]].to_numpy().reshape(refs[i].shape)
    pred = np.empty((len(models), n_splits, n_test, len(traits)))
    for jj, arch in enumerate(models):
        for ii, tr in enumerate(traits):
            for split in range(n_splits):
                file = data_path / arch / f"{tr}_split{split}_df.csv"
                df = pd.read_csv(file, usecols=["point_id", tr, "mean"]).sort_values("point_id")
                np.testing.assert_array_equal(df.point_id.to_numpy(), val[split])
                np.testing.assert_allclose(df[tr], refs[int(arch=="EMIT"),split,:,ii], atol=1e-9)
                pred[jj,split,:,ii] = df["mean"]
        print("Verified", model_names[arch], flush=True)
    # The archive field LWC is water as a percentage of fresh weight.
    # Use the same conversion on predictions and on both reference grids.
    k = traits.index("LWC")
    refs[...,k] = 100.0 - refs[...,k]
    pred[...,k] = 100.0 - pred[...,k]
    # The redraw bundle uses local location codes only. No coordinates are exported.
    loc = np.unique(val, return_inverse=True)[1].reshape(val.shape).astype(np.int16)
    return pred, refs, loc


def save_pairs(dest, pred, refs, loc):
    dest.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(dest / PAIR_FILE, predicted=pred, reference=refs, location_code=loc,
                        trait_labels=[tr_names[t] for t in traits], sources=models, scales_m=[5,60])


def load_pairs(src):
    with np.load(src / PAIR_FILE, allow_pickle=False) as z:
        check(list(z["trait_labels"]) == [tr_names[t] for t in traits] and
              list(z["sources"]) == models and list(z["scales_m"]) == [5,60],
              "Unexpected order of traits, sources or references")
        return z["predicted"], z["reference"], z["location_code"]


def summarize(pred, refs, loc):
    """Reproduce Fig. 4 by calculating validation metrics separately in each split."""
    check(pred.shape == (11,5,3831,13) and refs.shape == (2,5,3831,13),
          "Unexpected product, split or trait dimensions")
    check(np.isfinite(pred).all() and np.isfinite(refs).all(), "Nonfinite pair")
    check(loc.shape == (5,3831) and all(len(np.unique(ids))==n_test for ids in loc),
          "Locations must be distinct within a split")
    check(np.unique(loc).size == 12808, "Unexpected number of unique validation locations")
    rows = []
    for jj, arch in enumerate(models):
        x, y = pred[jj], refs[int(arch == "EMIT")]
        dx, dy = x - x.mean(axis=1, keepdims=True), y - y.mean(axis=1, keepdims=True)
        r2 = ((dx*dy).mean(axis=1) / x.std(axis=1) / y.std(axis=1))**2
        rmse = np.sqrt(((x-y)**2).mean(axis=1))
        # Original S2 normalization: use the range of reference values in that split.
        lo, hi = y.min(axis=1), y.max(axis=1)
        check((hi > lo).all(), "Zero reference range")
        nrmse = 100.0 * rmse / (hi-lo)
        for ii, tr in enumerate(traits):
            for j in range(n_splits):
                rows.append([arch, tr, j, model_names[arch], tr_names[tr], units[tr],
                             60 if arch=="EMIT" else 5, n_test, r2[j,ii], rmse[j,ii],
                             lo[j,ii], hi[j,ii], nrmse[j,ii]])
    columns = ["source","trait","split","model","label","unit","reference_m","n",
               "r2","RMSE","ref_min","ref_max","NRMSE_pct"]
    splits = pd.DataFrame(rows,columns=columns)
    keys = ["source","trait","model","label","unit","reference_m"]
    means = splits.groupby(keys,sort=False).agg(
        r2=("r2","mean"), r2_sd=("r2","std"), RMSE=("RMSE","mean"), RMSE_sd=("RMSE","std"),
        NRMSE_pct=("NRMSE_pct","mean"), NRMSE_pct_sd=("NRMSE_pct","std")).reset_index()
    check(len(splits)==715 and len(means)==143, "Incorrect number of comparisons")
    return splits, means


def verify_fig4(root, splits, means):
    source = root / "figures/Fig_4/source_data"
    for name, df, keys in [
        ("validation_splits",splits,["source","trait","split"]),
        ("validation_means",means,["source","trait"]),
    ]:
        old = pd.read_csv(source / f"{name}.csv").set_index(keys)
        current = df.set_index(keys)
        fields = ["r2","RMSE","reference_m"]
        np.testing.assert_allclose(current[fields], old.loc[current.index,fields], rtol=1e-10,atol=1e-10)
    printed = pd.read_csv(source / "Fig_4_R2.csv",index_col=0)
    for row in means.itertuples():
        check(f"{row.r2:.3f}" == f"{printed.loc[row.model,row.label]:.3f}", "Printed R² mismatch")
    print("All 715 split results and 143 printed R² values agree with Fig. 4.", flush=True)


# Layout, palettes and display limits used for Fig. S2.
# The final palette in the original list is unused because the figure has 11 columns.
cmaps = ["winter","jet_r", "cool_r", "spring", "cool", "autumn", "Wistia_r", "gray", "winter_r", "jet", "hot", "plasma"]
tr_values = {'chl_area': (10,85),'LWC_area': (0,70),'LWC': (30,110),'LMA': (0,500),'lignin': (0,350),
             'cellulose': (0,350),'hemicellulose': (0,400),'%C': (45,65),'NSC_DS': (0,550),'nitrogen': (10,40),
             'phenolics_mg_g': (0,200),'phosphorus': (0,6),'potassium': (2,25),'sulfur': (0.5,4)}

# Original PNG size after savefig(..., dpi=1000, bbox_inches="tight") in Matplotlib 3.5.3.
EXPORT_DPI = 1000
ORIGINAL_PIXELS = (8776, 8649)


@plt.rc_context()
def plot_s2(pred, refs, means, out, qa):
    """Apply the original plotting cell to the revised validation records."""
    plt.rcdefaults()
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "svg.fonttype": "none", "svg.hashsalt": "SHIFT-Fig-S2"})
    by_cell = means.set_index(["source", "trait"])
    axes, names, plotted = [], [], []
    # Retain the original mathtext separately from the plain-text CSV labels.
    tr_names = {'chl_area': "Chla+b", 'LWC_area':"LWC", 'LWC':"LDMC", 'LMA':"LMA", 'lignin':"Lignin",
                   'cellulose': "Cellulose", 'hemicellulose': "Hemicellulose",'sugars_mg_g':"Sugars",
                   '%C':"Carbon", 'NSC_DS':"NSC", 'nitrogen':"Nitrogen", 'phenolics_mg_g': "Phenolics",
                   'phosphorus':"Phosphorus",'potassium':"Potassium", 'calcium':"Calcium",
                   'Manganese_ppm':"Manganese",'magnesium':"Magnesium", 'sulfur':"Sulfur"}

    units = {'chl_area': r'($\mathit{\bf \mu g \cdot cm^{-2}}$)',
             'LWC_area': r'($\mathit{\bf mol \cdot m^{-2}}$)',
             'LWC': r'($\mathit{\bf \%fw}$)',
             'LMA': r'($\mathit{\bf g \cdot m^{-2}}$)',
             'lignin': r'($\mathit{\bf mg \cdot g^{-1}}$)',
             'cellulose': r'($\mathit{\bf mg \cdot g^{-1}}$)',
             'hemicellulose': r'($\mathit{\bf mg \cdot g^{-1}}$)',
             'sugars_mg_g': r'($\mathit{\bf mg \cdot g^{-1}}$)',
             '%C': r'($\mathit{\bf \%dm}$)',
             'NSC_DS': r'($\mathit{\bf mg \cdot g^{-1}}$)',
             'nitrogen': r'($\mathit{\bf mg \cdot g^{-1}}$)',
             'phenolics_mg_g': r'($\mathit{\bf mg \cdot g^{-1}}$)',
             'phosphorus': r'($\mathit{\bf mg \cdot g^{-1}}$)',
             'potassium': r'($\mathit{\bf mg \cdot g^{-1}}$)',
             'calcium': r'($\mathit{\bf mg \cdot g^{-1}}$)',
             'Manganese_ppm': r'($\mathit{\bf ppm}$)',
             'magnesium': r'($\mathit{\bf mg \cdot g^{-1}}$)',
             'sulfur': r'($\mathit{\bf mg \cdot g^{-1}}$)'}

    fig = plt.figure(figsize=(8, 8), dpi=200)
    gs = GridSpec(13, 11, left=0, right=1, top = 1, bottom = 0, wspace=0.3, hspace=0.2)

    for ii, tr in enumerate(traits[0:]):
        for jj, arch in enumerate(models[0:]):
            ax = fig.add_subplot(gs[ii:ii+1, jj:jj+1])
            ax.set_facecolor((0,0,0,0.01))
            ax.grid(color='gray', linestyle=':', linewidth=0.2)

            # All five held-out sets contribute to density. Fig. 4 uses the split means.
            x = pred[jj, :, :, ii].ravel()
            y = refs[int(arch == "EMIT"), :, :, ii].ravel()
            metric = by_cell.loc[(arch, tr), :]
            source = arch
            axes.append(ax)
            names.append(f"{tr}-{arch}")
            if arch == "Planet":
                arch = "PlanetScope"

            hb = ax.hexbin(x, y, gridsize=40, cmap=cmaps[jj], bins = "log", mincnt=1, linewidths=0.3, alpha = 1, zorder = 1)
            # The original plot limits affect only the displayed region.
            count = hb.get_array()
            check(int(count.sum()) == n_splits*n_test, f"Missing bin counts for {tr}, {source}")
            lo, hi = tr_values[tr]
            outside_x = (x < lo) | (x > hi)
            outside_y = (y < lo) | (y > hi)
            outside = outside_x | outside_y
            plotted.append((source, tr, int(count.sum()), int(count.max()), lo, hi,
                            hb.get_cmap().name, int(outside.sum()), 100*outside.mean(),
                            int(outside_x.sum()), int(outside_y.sum())))
            ax.set_xlim(tr_values[tr][0],tr_values[tr][1])
            ax.set_ylim(tr_values[tr][0],tr_values[tr][1])

            ax.set_xlabel(f"", fontsize=6, fontweight = "normal", labelpad = 0)
            ax.set_ylabel(f"", fontsize=6, fontweight = "normal", labelpad = 0)

            ax.plot((0, 1), (0, 1), transform=ax.transAxes, ls='--',c='k', lw = 1)
            ax.tick_params(axis='both', which='major', direction='out', labelsize=6, length=1, pad = 0.1)

            txt = ax.text(0.02, 0.85,f"$R^2$ = {round(float(metric.r2),3)}", color='k', fontsize=5, transform=ax.transAxes,zorder = 10)
            txt.set_path_effects([path_effects.Stroke(linewidth=0.05, foreground='black'), path_effects.Normal()])

            nrmse = round(float(metric.NRMSE_pct),1)
            txt = ax.text(0.02, 0.73, fr"$NRMSE$={nrmse}%", fontsize=5, color='k', transform=ax.transAxes,zorder = 10)
            txt.set_path_effects([path_effects.Stroke(linewidth=0.05, foreground='black'), path_effects.Normal()])

            if ii == 0:
                ax.text(0.5, 1.04, f"{arch}", ha='center', va='bottom', color='k',transform=ax.transAxes, fontsize = 7, fontweight='bold')
            if jj == 0:
                ax.text(-0.42, 0.5, f"{tr_names[tr]}\n{units[tr]}", ha='center', va='center', color='k',transform=ax.transAxes, fontsize = 6, fontweight='bold',fontstyle = "italic",rotation=90)

            if ii ==12:
                pos = ax.get_position()
                cax = fig.add_axes([pos.x0+0.012, -0.015, pos.x1-pos.x0-0.024, 0.004])
                cbar = plt.colorbar(hb, cax=cax, orientation = 'horizontal',ticks=[0])
                cax.text(1.05,0,'High',transform=cax.transAxes,fontsize = 5)
                cax.text(-0.35,0,'Low',transform=cax.transAxes,fontsize = 5)
                cbar.set_label('Density', fontsize=6,labelpad=1, fontweight = "bold")
                cbar.ax.xaxis.set_major_locator(NullLocator())
                cbar.ax.xaxis.set_minor_locator(NullLocator())
                cbar.ax.xaxis.set_major_formatter(NullFormatter())
                cbar.ax.xaxis.set_minor_formatter(NullFormatter())
                cbar.ax.tick_params(length=0)

    fig.text(-0.055, 0.5, "SHIFT Trait Values",fontsize=8,fontweight='bold',rotation=90, va='center',ha='center')
    fig.text(0.5, -0.035, "Predicted Trait Values",fontsize=8,fontweight='bold', va='center',ha='center')

    counts = pd.DataFrame(plotted, columns=[
        "source", "trait", "pairs", "max_bin", "lower", "upper", "cmap",
        "outside_pairs", "outside_pct", "outside_x", "outside_y"])
    check(len(counts) == 143 and len(fig.axes) == 154, "Unexpected panel or density key count")
    check(counts.groupby("source").cmap.nunique().eq(1).all() and counts.cmap.nunique() == 11,
          "Each column needs its original color map")
    audit(fig, axes, names, qa)

    # Different Matplotlib releases can round the outer whitespace differently.
    # Anchor the tight crop at its original left and bottom margins. Keep the
    # 8-inch data grid intact and change only the outer whitespace if necessary.
    fig.set_dpi(EXPORT_DPI)
    tight = fig.get_tightbbox(fig.canvas.get_renderer()).padded(plt.rcParams["savefig.pad_inches"])
    width, height = (v/EXPORT_DPI for v in ORIGINAL_PIXELS)
    box = Bbox.from_bounds(tight.x0, tight.y0, width, height)
    check(box.x1 > tight.x1 - .1 and box.y1 > tight.y1 - .1, "Labels exceed the original margins")
    print(f"Tight crop: {tight.width:.5f} × {tight.height:.5f} in. Export: {width} × {height} in.",
          flush=True)
    print("Pairs per panel:", counts.pairs.min(), "Outside LDMC axes:",
          counts.loc[counts.trait == "LWC", "outside_pairs"].sum(), flush=True)
    # Use the original tight crop whenever it gives the original raster dimensions.
    raster_crop = "tight" if tuple(int(t*1000) for t in tight.size) == ORIGINAL_PIXELS else box
    fig.savefig(out / "Fig_S2.png", dpi=1000, bbox_inches=raster_crop)
    fig.savefig(out / "Fig_S2.tiff", dpi=1000, bbox_inches=raster_crop,
                pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(out / "Fig_S2.pdf", dpi=1000, bbox_inches=box)
    fig.savefig(out / "Fig_S2.svg", dpi=1000, bbox_inches=box)
    plt.close(fig)
    return counts


def audit(fig, axes, names, qa):
    fig.canvas.draw()
    rect = np.array([ax.get_window_extent().bounds for ax in axes])*72/fig.dpi
    cells = rect.reshape(13, 11, 4)
    check(np.max(np.ptp(rect[:, 2:], axis=0)) < .05 and np.ptp(cells[:, :, 0], axis=0).max() < .05
          and np.ptp(cells[:, :, 1], axis=1).max() < .05, "Misaligned plotting areas")


def build(out=None, csv_dir=None):
    dest = Path(out) if out else (HERE if PORTABLE else HERE/"figures/Fig_S2")
    qa = dest/"qa" if out or PORTABLE else HERE/"qa/Fig_S2"
    src = Path(csv_dir) if csv_dir else (HERE/"source_data" if PORTABLE else None)
    data = dest/"source_data"
    data.mkdir(exist_ok=True,parents=True)
    pred, refs, loc = load_pairs(src) if src else read_predictions(HERE)
    splits,means = summarize(pred,refs,loc)
    if (HERE/"figures/Fig_4/source_data/validation_splits.csv").is_file():
        verify_fig4(HERE,splits,means)
    if not src or src.resolve() != data.resolve():
        save_pairs(data,pred,refs,loc)
    splits.to_csv(data/"validation_splits.csv",index=False)
    means.to_csv(data/"validation_means.csv",index=False)
    for key,fmt in [("r2","%.3f"),("NRMSE_pct","%.1f")]:
        frame = means.pivot(index="label",columns="model",values=key)
        frame.loc[[tr_names[t] for t in traits],ylabels].to_csv(data/f"Fig_S2_{key}.csv",float_format=fmt)
    counts = plot_s2(pred,refs,means,dest,qa)
    counts.to_csv(data/"panel_checks.csv",index=False)
    print(f"Figure directory: {dest}")
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Override figure output directory.")
    parser.add_argument("--csv-dir", type=Path, help="Redraw using a directory containing validation_pairs.npz.")
    args = parser.parse_args()
    build(args.out,args.csv_dir)
