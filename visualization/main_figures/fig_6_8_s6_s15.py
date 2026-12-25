"""Redraw the submitted map layouts with the updated trait maps, fits and measurements.
Use the original 8 x 10 inch page, GridSpec geometry and typography. Each final
export uses the measured crop of that trait's original 1000 dpi PNG.
"""
import study_paths as study
from pathlib import Path
import argparse
import gc
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib import patheffects as path_effects
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from concurrent.futures import ProcessPoolExecutor

HERE=study.output_dir('7_temporal_revision')
PORTABLE=(HERE/"source_data/point_metrics.csv").is_file()
BASE=HERE if PORTABLE else HERE/"figures"
INPUT=HERE/"source_data" if PORTABLE else BASE/"Fig_6_8_S6_S15/source_data"
NUMBERS=["6","7","8","S6","S7","S8","S9","S10","S11","S12","S13","S14","S15"]
LABELS=["LMA","Nitrogen","Phenolics","Chla+b","LWC","LDMC","Lignin","Cellulose","Hemicellulose",
        "Carbon","Phosphorus","Potassium","Sulfur"]
SIZES=[(8975,6750),(8824,6750),(8903,6750),(8825,6750),(8805,6750),(8780,6733),
       (8974,6750),(8974,6750),(8974,6750),(8899,6733),(8899,6750),(8824,6750),(8978,6750)]
# Subpixel origin offsets from the original tight bounding boxes. Cropping must
# not move when the updated data change tick-label lengths or axis limits.
LEFT=[222.362,151.362,151.362,151.638,142.638,129.362,222.138,222.138,222.138,
      129.362,186.697,151.362,186.697]
UNIT_MASS=r'($\mathit{\bf mg \cdot g^{-1}}$)'
UNITS={"Chla+b":r'($\mathit{\bf \mu g \cdot cm^{-2}}$)',
       "LWC":r'($\mathit{\bf mol \cdot m^{-2}}$)',
       "LDMC":r'($\mathit{\bf \%fw}$)',
       "LMA":r'($\mathit{\bf g \cdot m^{-2}}$)',
       "Carbon":r'($\mathit{\bf \%dm}$)'}
COLORS=['deepskyblue','lightcoral','mediumpurple','limegreen','orangered']
CMAP="RdYlBu_r"
RC={"font.family":"sans-serif","font.sans-serif":["DejaVu Sans","Arial","Liberation Sans"],
    "font.size":10,"text.color":"black","axes.titlecolor":"black","axes.edgecolor":"black",
    "axes.labelcolor":"black","axes.labelweight":"normal","axes.linewidth":.8,
    "axes.xmargin":.05,"axes.ymargin":.05,"axes.autolimit_mode":"data",
    "axes.spines.bottom":True,"axes.spines.top":True,"axes.spines.left":True,"axes.spines.right":True,
    "xtick.color":"black","ytick.color":"black","xtick.major.width":.8,"ytick.major.width":.8,
    "lines.linewidth":1.5,"scatter.marker":"o","mathtext.fontset":"dejavusans",
    "pdf.fonttype":42,"svg.fonttype":"none","savefig.dpi":1000,"image.composite_image":False}

def utm_axis(fig,slot):
    # All source layers already use UTM 11N. The original Cartopy frame is
    # rectangular in these coordinates with a fixed aspect and no graticule.
    ax=fig.add_subplot(slot,aspect="equal",adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    return ax

def points_plot(xy,ax,mk):
    for i,(x,y) in enumerate(xy):
        ax.scatter(x,y,color="k",s=30,marker=mk,edgecolor="none",zorder=5)
        t=ax.text(x-300,y+1200,f"Point {i+1}",fontsize=8,color="white",zorder=6,
                  va="center",ha="center",fontweight="bold",fontstyle="italic")
        t.set_path_effects([path_effects.Stroke(linewidth=3,foreground="black"),path_effects.Normal()])

def add_scale(fig,pos,limits,label):
    cax=fig.add_axes([1.01,pos.y0,.015,pos.y1-pos.y0])
    bar=fig.colorbar(ScalarMappable(cmap=CMAP,norm=Normalize(*limits)),cax=cax)
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=9,pad=.1,length=1)
    bar.set_label(label,fontweight="bold",fontsize=9,color="black")
    return cax

def scatter(ax,x,y,line,m,i,trait,unit):
    use=np.isfinite(x)&np.isfinite(y)
    x=x[use]
    y=y[use]
    assert len(x)==m.n and np.ptp(y)>0
    np.testing.assert_allclose([np.corrcoef(x,y)[0,1]**2,100*np.sqrt(np.mean((x-y)**2))/np.ptp(y)],
                               [m.R2,m.NRMSE_pct],rtol=1.e-9)
    np.testing.assert_allclose(np.polyfit(x,y,1),[m.slope,m.intercept],atol=1.e-8,rtol=1.e-8)
    xx,pred,lower,upper=line
    assert np.all(np.diff(xx)>0) and np.all(upper>=lower)
    # Restore the original Matplotlib marker including the original 1 pt edge.
    dots=ax.scatter(x,y,color=COLORS[i],s=10,linewidths=1.)
    assert dots.get_sizes()[0]==10 and dots.get_linewidths()[0]==1.
    # Stored, reproducible equivalent of the line and 95% band in sns.regplot.
    ax.plot(xx,pred,color=COLORS[i],lw=1.5)
    ax.fill_between(xx,lower,upper,facecolor=COLORS[i],alpha=.15)
    ax.tick_params(axis="both",which="major",direction="out",labelsize=8,length=1,pad=.5)
    # In the original cropped PNG, these labels round to the next raster row.
    # Retain their axes anchors and restore that one-pixel rounding on export.
    title_tr=ax.transAxes
    if trait in ("LMA","Chla+b","LWC"):
        title_tr=title_tr+matplotlib.transforms.ScaledTranslation(0,-.001,ax.figure.dpi_scale_trans)
    ax.text(.5,1.05,f"Point {i+1}",ha="center",va="center",color="k",
            transform=title_tr,fontsize=8,fontweight="bold",fontstyle="italic")
    # Keep the submitted tick positions where new automatic ticks would
    # move the left label or put two tick labels in the same corner.
    if trait=="Phenolics" and i==0:
        ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(np.arange(40,100,10)))
    if trait=="Chla+b" and i==2:
        # Earlier x minimum minus the original 5% axis margin. Extend only.
        ax.set_xlim(left=min(41.22512795,ax.get_xlim()[0]))
    if i==0: ax.set_ylabel(f"SHIFT {trait} {unit}",fontsize=8,fontweight="bold",labelpad=0)
    if i==2:
        ax.set_xlabel(f"Fused Image Derived {trait} {unit}",fontsize=8,fontweight="bold",labelpad=0)
        if trait=="Nitrogen":
            # Match the corresponding one-pixel horizontal rounding of the old crop.
            ax.xaxis.label.set_x(.5-1/(8160./5.8))
    ax.text(.02,.87,f"$R^2$ = {round(m.R2,3)}",fontsize=7,transform=ax.transAxes,zorder=10)
    ax.text(.02,.78,fr"$NRMSE$={round(m.NRMSE_pct,1)}%",fontsize=7,transform=ax.transAxes,zorder=10)
    ax.text(.4,.13,f"Slope = {round(m.slope,2)}",color="k",fontsize=7,
            transform=ax.transAxes,zorder=10,fontweight="bold")
    ax.text(.4,.04,f"Intep = {round(m.intercept,2)}",color="k",fontsize=7,
            transform=ax.transAxes,zorder=10,fontweight="bold")

def apply_original_crop(fig,k):
    # Equivalent to a fixed bbox_inches applied to the original 8 x 10 inch
    # layout. Move the origin once for every artist; never resize an image export.
    w,h=SIZES[k]
    dx=LEFT[k]
    bottom=6393+(-.086 if NUMBERS[k] in ["6","S6","S7"] else .086)
    dy=h-3200-bottom
    positions=[ax.get_position(original=True).bounds for ax in fig.axes]
    fig.set_size_inches((w+.001)/1000.,(h+.001)/1000.,forward=False)
    for ax,(x,y,width,height) in zip(fig.axes,positions):
        ax.set_position([(8000*x+dx)/(w+.001),(10000*y+dy)/(h+.001),
                         width*8000/(w+.001),height*10000/(h+.001)])

def align(fig,groups,qa):
    fig.canvas.draw()
    ids=[[f"group{j+1}-panel{i+1}" for i,_ in enumerate(group)] for j,group in enumerate(groups)]
    axes=[ax for row in groups for ax in row]
    for grp in groups:
        pos=np.array([ax.get_position().bounds for ax in grp])
        # Source rasters have slightly different aspect ratios (0.304 px in height).
        assert np.max(np.ptp(pos[:,1:],axis=0)*fig.get_size_inches()[[1,0,1]]*1000)<.5
        assert np.ptp(np.diff(pos[:,0]))<1.e-7


@plt.rc_context(RC)
def build(number,src=INPUT,dest=BASE,formats=("pdf","svg","png","tiff")):
    k=NUMBERS.index(number)
    name="Fig_"+number
    output=Path(dest)/name
    output.mkdir(exist_ok=True,parents=True)
    qa=HERE/"qa"/name if Path(dest)==BASE else Path(dest)/"qa"/name
    qa.mkdir(exist_ok=True,parents=True)
    metrics=pd.read_csv(Path(src)/"point_metrics.csv")
    metrics=metrics.loc[metrics.figure==name].sort_values("point")
    assert metrics.point.tolist()==list(range(1,6))
    with np.load(Path(src)/(name+".npz")) as z:
        assert str(z["trait"])==LABELS[k]
        rgb,xy,extent=z["rgb"],z["xy"],z["map_extent"]
        limits,local=z["limits"],z["local"]
        ref,emit,fused,lines=z["ref"],z["emit"],z["fused"],z["lines"]
    trait=LABELS[k]
    unit=UNITS.get(trait,UNIT_MASS)
    assert ref.shape==fused.shape==(5,12,12) and emit.shape==(5,)
    assert np.allclose(emit,metrics.EMIT)
    fig=plt.figure(figsize=(8,10),dpi=100)
    gs1=GridSpec(1,3,left=0,right=1,top=1,bottom=.5,wspace=.1,hspace=.1)
    titles=[f"(a) SHIFT {trait}",f"(b) EMIT Derived {trait}",f"(c) Fused Image Derived {trait}"]
    maps=[]
    pos=[]
    for j,title in enumerate(titles):
        ax=utm_axis(fig,gs1[0,j])
        pos.append(ax.get_position())
        maps.append(ax)
        ax.imshow(rgb[j],origin="upper",extent=extent[j],interpolation="none",aspect="equal")
        points_plot(xy,ax,["s","o","s"][j])
        ax.text(.02,1.02,title,color="k",transform=ax.transAxes,fontsize=10,fontweight="bold")
    add_scale(fig,pos[-1],limits,f"{trait} {unit}")
    tiles=[[],[],[]]
    for j,region in enumerate(pos):
        gs=GridSpec(1,5,left=region.x0,right=region.x1,top=.75,bottom=.3,wspace=.1,hspace=.1)
        for p in range(5):
            ax=utm_axis(fig,gs[0,p])
            tiles[j].append(ax)
            a=[ref[p],np.array([[emit[p]]]),fused[p]][j]
            ax.imshow(a,vmin=local[0],vmax=local[1],cmap=CMAP,origin="upper",interpolation="nearest")
            ax.text(.5,1.1,f"Point {p+1}",ha="center",va="center",color="k",
                    transform=ax.transAxes,fontsize=7,fontweight="bold",fontstyle="italic")
            if j==1:
                ax.text(.5,.5,f"{round(float(emit[p]),1)}\n{unit}",ha="center",va="center",color="k",
                        transform=ax.transAxes,fontsize=5,fontweight="bold",fontstyle="italic")
    add_scale(fig,tiles[-1][-1].get_position(),local,f"{trait} {unit}")
    gs5=GridSpec(1,5,left=.03,right=1.05,top=.48,bottom=.32,wspace=.2,hspace=.1)
    scat=[]
    for i,m in enumerate(metrics.itertuples()):
        ax=fig.add_subplot(gs5[0,i])
        scat.append(ax)
        scatter(ax,fused[i],ref[i],lines[i],m,i,trait,unit)
    apply_original_crop(fig,k)
    align(fig,[maps]+tiles+[scat],qa)
    metrics.to_csv(output/(name+"_metrics.csv"),index=False)
    if "pdf" in formats: fig.savefig(output/f"{name}.pdf",dpi=1000,facecolor="white")
    if "svg" in formats: fig.savefig(output/f"{name}.svg",dpi=1000,facecolor="white")
    if "png" in formats: fig.savefig(output/f"{name}.png",dpi=1000,facecolor="white")
    if "tiff" in formats:
        fig.savefig(output/f"{name}.tiff",dpi=1000,facecolor="white",pil_kwargs={"compression":"tiff_lzw"})
    plt.close(fig)
    fig.clear()
    del fig,rgb
    gc.collect()
    print(name,trait,formats,flush=True)

def render(job):
    build(*job)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--figures",nargs="+",choices=NUMBERS,default=NUMBERS)
    p.add_argument("--formats",nargs="+",choices=["pdf","svg","png","tiff"],default=["pdf","svg","png","tiff"])
    p.add_argument("--src",type=Path,default=INPUT)
    p.add_argument("--out",type=Path,default=BASE)
    p.add_argument("--workers",type=int,default=1)
    a=p.parse_args()
    jobs=[(fig,a.src,a.out,a.formats) for fig in a.figures]
    if a.workers>1:
        with ProcessPoolExecutor(max_workers=a.workers) as pool: list(pool.map(render,jobs))
    else:
        for job in jobs: render(job)
