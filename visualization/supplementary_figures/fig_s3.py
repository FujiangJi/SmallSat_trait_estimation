"""Reproduce Fig. S3 from map panel files, in the project or portable folder.

Use the original panel order, palette, limits and labels.
Refer to prepare_fig_s3_panels.py for the native raster to display conversion.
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
PORTABLE = (HERE/"source_data/panels_EMIT.npz").is_file()
types = ["SHIFT-5m", "SHIFT-60m", "EMIT", "Planet", "DSSFNET",
         "MSHFNET", "MSAHFNET", "SSFCNN", "TFNET", "CONSSFCNN", "RESTFNET", "MSDCNN", "SSRNET"]
traits = ['chl_area', 'LWC_area', 'LWC', 'LMA', 'lignin', 'cellulose', 'hemicellulose','%C',
          'nitrogen', 'phenolics_mg_g', 'phosphorus','potassium','sulfur']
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

# Original full-resolution PNG crop in inches, including its outer white margin.
CROP = Bbox.from_bounds(-.050, -.100, 8.493, 10.303)
DPI = 1000


def read_data(src):
    layers, tr_values = {}, {}
    ext = None
    for name in types:
        with np.load(src/f"panels_{name}.npz",allow_pickle=False) as z:
            assert z["source"].item()==name and list(z["traits"])==traits
            assert list(z["labels"])==[tr_names[tr] for tr in traits]
            assert z["grids"].shape==(13,749,516)
            assert np.all(z["stats"][:,0]==(60 if name in ("SHIFT-60m","EMIT") else 5))
            if ext is None:
                ext=z["extent"]
            np.testing.assert_array_equal(z["extent"],ext)
            layers[name]=z["grids"]
    table=pd.read_csv(src/"panel_statistics.csv")
    saved=pd.read_csv(src/"color_limits.csv").set_index("trait")
    assert len(table)==169
    for tr in traits:
        # Original robust limits, calculated from full-resolution maps.
        row=table[table.trait==tr]
        assert list(row.source)==types
        iqr=row.q3-row.q1
        lo=1.02*min(row.q1-1.5*iqr)
        hi=.98*max(row.q3+1.5*iqr)
        tr_values[tr]=(lo,hi)
        np.testing.assert_allclose([lo,hi],saved.loc[tr,["vmin","vmax"]].to_numpy(float))
    return layers,tr_values,ext


def check_layout(fig,axes,names,tr_values,qa):
    # Exclude the 13 narrow row color keys from the 169 comparable map panels.
    assert len(axes)==169 and len(fig.axes)==182
    fig.set_dpi(DPI)
    fig.canvas.draw()
    pt=72/fig.dpi
    r=np.array([ax.get_window_extent().bounds for ax in axes])*pt
    cells=r.reshape(13,13,4)
    assert np.max(np.ptp(r[:,2:],axis=0))<.01
    assert np.ptp(cells[:,:,0],axis=0).max()<.01 and np.ptp(cells[:,:,1],axis=1).max()<.01
    for n, ax in enumerate(axes):
        im=ax.images[0]
        assert im.get_cmap().name == "RdYlBu_r" and im.origin=="lower"
        np.testing.assert_allclose(im.get_clim(),tr_values[traits[n//13]])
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
        "pdf.fonttype":42,"svg.fonttype":"none","svg.hashsalt":"SHIFT-Fig-S3",
        "image.composite_image":False})
    axes,names=[],[]
    # Keep masked areas white when PDF viewers downsample transparent cells.
    palette = plt.get_cmap("RdYlBu_r").with_extremes(bad="white")
    fig = plt.figure(figsize=(8,10), dpi=100)
    gs = GridSpec(13, 13, left=0, right=1, top = 1, bottom = 0, wspace=-0.3, hspace=0.03)

    for ii, tr in enumerate(traits[0:]):
        for jj, arch in enumerate(types[0:]):
            ax = fig.add_subplot(gs[ii:ii+1, jj:jj+1])
            ax.spines[['top', 'right','left','bottom']].set_visible(False)

            axes.append(ax)
            names.append(f"{tr}-{arch}")
            im_data = layers[arch][ii]
            if arch == "Planet":
                arch = "PlanetScope"

            # The scalar grids were antialiased once by the original imshow renderer.
            # Their lower-left origin and geographic extent are recorded in the data.
            hb = ax.imshow(im_data, vmin=tr_values[tr][0], vmax=tr_values[tr][1],
                           cmap=palette, origin="lower", extent=extent, interpolation="nearest")
            ax.tick_params(axis='both', which='major', direction='out', length=0, labelsize=15,
                   bottom = False, top = False, left = False, right = False,
                   labelbottom = False, labeltop = False, labelleft = False, labelright = False)

            if ii == 0:
                ax.text(0.5, 1.04, f"{arch}", ha='center', va='bottom', color='k',transform=ax.transAxes, fontsize = 5.5, fontweight='bold',fontstyle = "italic")
            if jj == 0:
                ax.text(-0.15, 0.5, f"{tr_names[tr]}", ha='center', va='center', color='k',transform=ax.transAxes, fontsize = 6, fontweight='bold',fontstyle = "italic",rotation=90)

        pos = ax.get_position()
        cax = fig.add_axes([0.985, pos.y0, 0.005, 0.9*(pos.y1-pos.y0)])
        cbar = plt.colorbar(hb, cax=cax)
        cbar.ax.xaxis.set_major_formatter(mtick.FormatStrFormatter('%.1f'))
        cbar.outline.set_visible(False)
        cbar.ax.tick_params(labelsize=6,pad = 0.1,length=1)
        cbar.set_label(f"{tr_names[tr]}\n{units[tr]}", fontweight='bold', fontsize = 6)
    check_layout(fig,axes,names,tr_values,qa)
    return fig


@plt.rc_context()
def build(out=None,src=None,formats=("png","tiff","pdf","svg")):
    base=HERE if PORTABLE else HERE/"figures/Fig_S3"
    dest=Path(out) if out else base
    data=Path(src) if src else base/"source_data"
    qa=dest/"qa" if out or PORTABLE else HERE/"qa/Fig_S3"
    dest.mkdir(exist_ok=True,parents=True)
    layers,tr_values,extent=read_data(data)
    fig=draw(layers,tr_values,extent,qa)
    try:
        if "png" in formats:
            fig.savefig(dest/"Fig_S3.png",dpi=1000,bbox_inches=CROP)
        if "tiff" in formats:
            fig.savefig(dest/"Fig_S3.tiff",dpi=1000,bbox_inches=CROP,
                        pil_kwargs={"compression":"tiff_lzw"})
        if "pdf" in formats:
            fig.savefig(dest/"Fig_S3.pdf",dpi=1000,bbox_inches=CROP)
        if "svg" in formats:
            fig.savefig(dest/"Fig_S3.svg",dpi=1000,bbox_inches=CROP)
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
