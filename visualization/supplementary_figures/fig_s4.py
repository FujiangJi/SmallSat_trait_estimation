"""Reproduce Fig. S4 from map panel files, in the project or portable folder.

Use the original panel order, palette, limits and labels.
Refer to prepare_fig_s4.py for the native raster to display conversion.
"""
import study_paths as study
import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from matplotlib.gridspec import GridSpec
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd

HERE = study.output_dir('7_temporal_revision')
PORTABLE = (HERE/"source_data/panels_LDMC.npz").is_file()
types = ["Planet","DSSFNET","MSHFNET","MSAHFNET","SSFCNN","TFNET","CONSSFCNN","RESTFNET","MSDCNN","SSRNET"]
traits = ['chl_area','LWC_area','LWC','LMA','lignin','cellulose','hemicellulose','%C','nitrogen',
          'phenolics_mg_g','phosphorus','potassium','sulfur']

tr_names = {'chl_area': "Chla+b", 'LWC_area':"LWC", 'LWC':"LDMC", 'LMA':"LMA", 'lignin':"Lignin",
               'cellulose': "Cellulose", 'hemicellulose': "Hemicellulose",'sugars_mg_g':"Sugars",
               '%C':"Carbon", 'NSC_DS':"NSC", 'nitrogen':"Nitrogen", 'phenolics_mg_g': "Phenolics",
               'phosphorus':"Phosphorus",'potassium':"Potassium", 'calcium':"Calcium",
               'Manganese_ppm':"Manganese",'magnesium':"Magnesium", 'sulfur':"Sulfur"}

# The submitted 6 × 10 inch canvas had this crop after bbox_inches="tight".
# Preserve the same outside margins even if Matplotlib versions differ.
CROP = Bbox.from_bounds(.084,-.149,6.128,10.351)
DPI = 1000


def read_data(src):
    table=pd.read_csv(src/"map_statistics.csv")
    saved=pd.read_csv(src/"color_limits.csv").set_index("trait")
    assert len(table)==130 and len(saved)==13
    layers,tr_values={},{}
    extent=None
    for tr in traits:
        row=table[table.trait==tr]
        assert list(row.source)==types and row.common_n.nunique()==1
        assert saved.loc[tr,"common_n"]==row.common_n.iloc[0]
        # Upper fence is calculated in the native grid, before map reduction.
        q1,q3=row.q1_pct,row.q3_pct
        high=.98*max(q3+1.5*(q3-q1))
        np.testing.assert_allclose(high,saved.loc[tr,"display_upper_pct"])
        tr_values[tr]=(0.,high)
        with np.load(src/f"panels_{tr_names[tr]}.npz",allow_pickle=False) as z:
            assert z["trait"].item()==tr and z["label"].item()==tr_names[tr]
            assert z["origin"].item()=="lower" and int(z["pixel_size_m"])==5
            assert list(z["sources"])==types
            np.testing.assert_allclose(high,z["vmax"])
            if extent is None:
                extent=z["extent"]
            np.testing.assert_array_equal(extent,z["extent"])
            layer=z["grids"]
            assert layer.shape==(10,717,494)
            mask=np.isfinite(layer)
            assert (mask==mask[0]).all()
            layers[tr]=layer
    return layers,tr_values,extent


def check_layout(fig,axes,names,tr_values,qa):
    # Exclude the 13 narrow row color keys from the 130 comparable map panels.
    assert len(axes)==130 and len(fig.axes)==143
    fig.set_dpi(DPI)
    fig.canvas.draw()
    pt=72/fig.dpi
    r=np.array([ax.get_window_extent().bounds for ax in axes])*pt
    cells=r.reshape(13,10,4)
    assert np.max(np.ptp(r[:,2:],axis=0))<.01
    assert np.ptp(cells[:,:,0],axis=0).max()<.01 and np.ptp(cells[:,:,1],axis=1).max()<.01
    for n, ax in enumerate(axes):
        im=ax.images[0]
        assert im.get_cmap().name == "YlGnBu" and im.origin=="lower"
        np.testing.assert_allclose(im.get_clim(),tr_values[traits[n//10]])
        assert np.isfinite(im.get_array()).sum()>0
    qa.mkdir(parents=True,exist_ok=True)
    geom=pd.DataFrame(r,columns=["x_pt","y_pt","width_pt","height_pt"])
    geom.insert(0,"panel",names)
    geom.to_csv(qa/"panel_positions.csv",index=False)
    tight=fig.get_tightbbox(fig.canvas.get_renderer())
    margin=np.r_[tight.min-CROP.min, CROP.max-tight.max]*72
    print("Margins (pt)",np.round(margin,3),flush=True)
    if np.min(margin)<=0:
        raise RuntimeError("Text outside the original page crop. Check fonts.")


def draw(layers,tr_values,extent,qa):
    plt.rcdefaults()
    plt.rcParams.update({"font.family":"DejaVu Sans", "text.color":"black",
        "axes.labelcolor":"black","xtick.color":"black","ytick.color":"black",
        "pdf.fonttype":42,"svg.fonttype":"none","svg.hashsalt":"SHIFT-Fig-S4",
        "image.composite_image":False})
    axes,names=[],[]
    # Keep masked areas white when PDF viewers downsample transparent cells.
    palette = plt.get_cmap("YlGnBu").with_extremes(bad="white")
    fig = plt.figure(figsize=(6,10), dpi=100)
    gs = GridSpec(13, 10, left=0, right=1, top = 1, bottom = 0, wspace=-0.5, hspace=0.08)

    for ii, tr in enumerate(traits[0:]):
        for jj, arch in enumerate(types[0:]):
            ax = fig.add_subplot(gs[ii:ii+1, jj:jj+1])
            names.append(f"{tr}-{arch}")
            axes.append(ax)
            # Each display array is an antialiased view of full-resolution
            # percentages. The raster renderer stores its rows bottom first.
            hb = ax.imshow(layers[tr][jj], vmin=tr_values[tr][0], vmax=tr_values[tr][1],
                           cmap=palette, origin="lower", extent=extent, interpolation="nearest")
            ax.tick_params(axis='both', which='major', direction='out', length=0, labelsize=15,
                   bottom = False, top = False, left = False, right = False,
                   labelbottom = False, labeltop = False, labelleft = False, labelright = False)
            if arch == "Planet":
                arch = "PlanetScope"
            if ii == 0:
                ax.text(0.5, 1.04, f"{arch}", ha='center', va='bottom', color='k',transform=ax.transAxes, fontsize = 5.5, fontweight='bold',fontstyle = "italic")
            if jj == 0:
                ax.text(-0.15, 0.5, f"{tr_names[tr]}", ha='center', va='center', color='k',transform=ax.transAxes, fontsize = 6, fontweight='bold',fontstyle = "italic",rotation=90)

        pos = ax.get_position()
        cax = fig.add_axes([0.955, pos.y0, 0.005, pos.y1-pos.y0])
        cbar = plt.colorbar(hb, cax=cax)
        cbar.ax.xaxis.set_major_formatter(mtick.FormatStrFormatter('%.f'))
        cbar.outline.set_visible(False)
        cbar.ax.tick_params(labelsize=6,pad = 0.1,length=1)
        # If a tick is at the very top (LDMC, 40%), anchor its label
        # inside this row so it clears the zero of the previous colorbar.
        upper=tr_values[tr][1]
        for tick,label in zip(cbar.get_ticks(),cbar.ax.get_yticklabels()):
            if .97*upper < tick <= upper:
                label.set_verticalalignment("top")
        cbar.set_label(f"{tr_names[tr]}\n(%)", fontweight='bold', fontsize = 6)
    check_layout(fig,axes,names,tr_values,qa)
    return fig


@plt.rc_context()
def build(out=None,src=None,formats=("png","tiff","pdf","svg")):
    base=HERE if PORTABLE else HERE/"figures/Fig_S4"
    dest=Path(out) if out else base
    data=Path(src) if src else base/"source_data"
    qa=dest/"qa" if out or PORTABLE else HERE/"qa/Fig_S4"
    dest.mkdir(exist_ok=True,parents=True)
    layers,tr_values,extent=read_data(data)
    fig=draw(layers,tr_values,extent,qa)
    try:
        if "png" in formats:
            fig.savefig(dest/"Fig_S4.png",dpi=1000,bbox_inches=CROP)
        if "tiff" in formats:
            fig.savefig(dest/"Fig_S4.tiff",dpi=1000,bbox_inches=CROP,
                        pil_kwargs={"compression":"tiff_lzw"})
        if "pdf" in formats:
            fig.savefig(dest/"Fig_S4.pdf",dpi=1000,bbox_inches=CROP)
        if "svg" in formats:
            fig.savefig(dest/"Fig_S4.svg",dpi=1000,bbox_inches=CROP)
    finally:
        plt.close(fig)
    print("Saved",dest,list(formats),flush=True)
    return dest


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--src",type=Path,help="Directory with the saved panel arrays and tables.")
    parser.add_argument("--formats",nargs="+",choices=["png","tiff","pdf","svg"],
                        default=["png","tiff","pdf","svg"])
    args=parser.parse_args()
    build(args.out,args.src,args.formats)
