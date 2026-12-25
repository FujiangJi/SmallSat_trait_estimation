"""Figure 4. Render both validation grids at the original manuscript cell size.

Use the 273 five-split means in source_data/Fig_4.csv. The original and
common-grid validation designs are distinguished by resolution and row labels.
"""
import study_paths as study
from pathlib import Path
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
import seaborn as sns

HERE = study.output_dir('12_spatial_scale')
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

labels = [tr_names[t] for t in traits]
keys = ["Chla+b", *labels[1:]]
titles = {
    5: "(a) Validation of trait predictions at 5 m using PlanetScope and fused HR-HSI",
    60: "(b) Validation of trait predictions on a common 60 m grid using EMIT, PlanetScope and fused HR-HSI",
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def style():
    plt.rcParams.update({
        "text.color": "black", "axes.titlecolor": "black", "axes.edgecolor": "black",
        "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black",
        "axes.labelweight": "bold", "savefig.format": "png", "savefig.dpi": 1000,
    })
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
        "font.size": 7.0, "axes.labelsize": 8.5, "xtick.labelsize": 5.7, "ytick.labelsize": 6.2,
        "xtick.major.size": 2, "ytick.major.size": 2, "xtick.major.width": .55,
        "ytick.major.width": .55, "axes.linewidth": .55, "axes.facecolor": "white",
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42, "svg.hashsalt": "SHIFT-Fig4",
    })


def draw_panel(ax, frame, res, lo, hi):
    rows = ylabels[1:] if res == 5 else ylabels
    table = frame.loc[frame.resolution_m.eq(res)].pivot(
        index="product", columns="trait", values="R2")
    check(set(table.index)==set(rows) and set(table.columns)==set(keys), "Unexpected grid labels")
    df = table.loc[rows, keys].to_numpy()
    check(np.isfinite(df).all(), "Missing validation R²")
    sns.heatmap(df, ax=ax, cmap="YlOrBr", annot=True, fmt=".3f",
                vmin=lo, vmax=hi, xticklabels=True, yticklabels=True,
                cbar_kws={"label": "R²", "shrink": .80, "pad": .012,
                          "fraction": .036, "aspect": 20, "ticks": np.arange(.1, .71, .1)},
                annot_kws={"size": 7.4, "weight": "bold"})
    cbar = ax.collections[0].colorbar
    cbar.solids.set_rasterized(False)
    cbar.solids.set_edgecolor("face")
    cbar.solids.set_linewidth(.28)
    cbar.ax.yaxis.label.set_size(8)
    cbar.ax.yaxis.label.set_weight("bold")
    cbar.ax.tick_params(labelsize=6.7, colors="black", pad=2)
    # Select black or white annotations by relative luminance, including mid-range oranges.
    rgb = ax.collections[0].get_facecolors()[:, :3]
    linear = np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
    light = linear @ np.array([.2126,.7152,.0722])
    check(len(light) == df.size == len(ax.texts), "Every value must have one labelled cell")
    for label, lum, v in zip(ax.texts, light, df.flat):
        label.set_color("black" if (lum+.05)**2 >= .0525 else "white")
        check(label.get_text() == f"{v:.3f}", "Heatmap value is misaligned")

    # The unit line uses a font that embeds the superscript minus in PDF and SVG.
    available = {font.name for font in font_manager.fontManager.ttflist}
    narrow = next((f for f in ("Liberation Sans Narrow", "Arial Narrow", "Liberation Sans",
                               "Arial", "DejaVu Sans") if f in available), "DejaVu Sans")
    narrow_font = "Narrow" in narrow
    label_size = 6.05 if narrow_font else (5.0 if narrow == "DejaVu Sans" else 5.35)
    ax.set_xticklabels([tr_names[tr] for tr in traits], fontsize=label_size, fontfamily=narrow,
                       fontweight="bold", rotation=0, rotation_mode="anchor", va="top")
    for i, tr in enumerate(traits):
        ax.annotate(units[tr], (i+.5, 0), xycoords=ax.get_xaxis_transform(),
                    xytext=(0, -12.1), textcoords="offset points", ha="center", va="top",
                    color="black", fontfamily="DejaVu Sans", fontsize=5.25, fontweight="bold", clip_on=False)
    ax.set_yticklabels(rows, fontsize=6.9 if narrow_font else 5.45, fontfamily=narrow, fontweight="bold",
                       fontstyle="italic", rotation=0, rotation_mode="anchor", ha="right", va="center")
    ax.tick_params(axis="x", pad=2.5, colors="black")
    ax.tick_params(axis="y", pad=2.5, colors="black")
    ax.set_xlabel("Plant functional traits", fontsize=8.5, fontweight="bold", labelpad=11.0)
    ax.set_ylabel("Reflectance sources", fontsize=8.5, fontweight="bold", labelpad=6.5)

    # The first row is the input at the analysis scale (PlanetScope or EMIT).
    ax.axhline(1, color="white", lw=2, solid_capstyle="butt", zorder=3)
    records = []
    for i, (note, value) in enumerate(zip(ax.texts[:df.size], df.ravel())):
        row, col = divmod(i, len(keys))
        check(note.get_position() == (col+.5, row+.5), "Misplaced annotation")
        check(note.get_text()==f"{value:.3f}", "Wrong value")
        records.append([res, rows[row], keys[col], value, note.get_text()])
    return records


def build(proof=False):
    style()
    frame = pd.read_csv(HERE/"source_data/Fig_4.csv", float_precision="round_trip")
    check(len(frame)==273 and frame.R2.between(0,1).all(), "Incomplete Fig. 4")
    check(not frame.duplicated(["product","trait","resolution_m"]).any(), "Duplicate pair")
    figdir = HERE/"Fig_4"
    qa = HERE/"qa"
    for p in (figdir, qa):
        p.mkdir(exist_ok=True)
    # Give each title a line of its own. Keep the original cell dimensions and side margins.
    # The original 11-row panel occupied 113 mm with bottom=.124 and top=.971.
    old_height = 113.
    above = 7.0
    below = old_height*.124
    row_mm = old_height*(.971-.124)/11
    h_mm = 2*(above+below) + 21*row_mm
    fig = plt.figure(figsize=(180/25.4,h_mm/25.4), dpi=1000)
    pos_b = below/h_mm
    pos_a = (below*2+above+11*row_mm)/h_mm
    axes = [fig.add_axes([.120,pos_a,.942-.120,10*row_mm/h_mm]),
            fig.add_axes([.120,pos_b,.942-.120,11*row_mm/h_mm])]
    records = []
    panel_titles = []
    for ax, res in zip(axes, [5, 60]):
        records.extend(draw_panel(ax, frame, res, frame.R2.min(), frame.R2.max()))
        panel_titles.append(ax.set_title(titles[res], loc="left", fontsize=8.5, weight="bold", pad=5))
    check(len(records)==273, "Missing annotations")
    pd.DataFrame(records,columns=["resolution_m","product","trait","R2","annotation"]).to_csv(
        qa/"annotated_values.csv",index=False)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    # Parenthesized labels are part of the left-aligned titles. Check the rendered
    # title boxes directly, since the alignment module recognizes lone letters only.
    title_boxes = [title.get_window_extent(renderer) for title in panel_titles]
    for ax, res, box in zip(axes, (5, 60), title_boxes):
        check(ax.get_title(loc="left")==titles[res], "Incorrect panel title")
        check(abs(box.x0 - ax.bbox.x0) < 1, "Title must align with the left edge of the heatmap")
        check(box.y0 > ax.bbox.y1 and box.y1 < fig.bbox.y1, "Clipped title")
        check(box.x0 > 0 and box.x1 < fig.bbox.x1, "Title extends beyond page")
    check(axes[0].xaxis.label.get_window_extent(renderer).y0 > title_boxes[1].y1,
          "Second title overlaps the first x-axis label")
    for ax in fig.axes:
        for item in [*ax.get_xticklabels(), *ax.get_yticklabels(), ax.xaxis.label,
                     ax.yaxis.label, *ax.texts]:
            if not item.get_text():
                continue
            box = item.get_window_extent(renderer)
            check(box.x0>=0 and box.y0>=0 and box.x1<=fig.bbox.width and box.y1<=fig.bbox.height,
                  f"Out-of-bounds text: {item.get_text()}")
    fig.savefig(figdir/"Fig_4.pdf")
    fig.savefig(figdir/"Fig_4.svg")
    if not proof:
        fig.savefig(figdir/"Fig_4.png",dpi=1000)
        fig.savefig(figdir/"Fig_4.tiff",dpi=1000,pil_kwargs={"compression":"tiff_lzw"})
    plt.close(fig)
    print("Verified and rendered 130 + 143 three-decimal labels.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proof",action="store_true",help="Generate only the two vector proofs.")
    build(parser.parse_args().proof)
