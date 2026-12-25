"""Replot Fig. 5 and Fig. S5 from their common 60 m source tables.
In the project the plotting data are under figures/Fig_5/source_data.
For a standalone copy, place source_data next to this script.
"""
import study_paths as study
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

HERE=study.output_dir('7_temporal_revision')
PORTABLE=(HERE/"source_data/densities_60m.csv").exists()
BASE=HERE if PORTABLE else HERE/"figures"
INPUT=HERE/"source_data" if PORTABLE else BASE/"Fig_5/source_data"
ALL=["Chla+b","LWC","LDMC","LMA","Lignin","Cellulose","Hemicellulose","Carbon",
     "Nitrogen","Phenolics","Phosphorus","Potassium","Sulfur"]
MODELS=["EMIT","PlanetScope","DSSFNet","MSHFNet","MSAHFNet","SSFCNN","TFNet",
        "ConSSFCNN","ResTFNet","MSDCNN","SSRNet"]
MAIN=["LMA","Nitrogen","Phenolics"]
SELECTED=["EMIT","PlanetScope","MSHFNet","MSAHFNet","ConSSFCNN","SSRNet"]
UNITS={"Chla+b":"µg cm⁻²","LWC":"mol m⁻²","LDMC":"% FW","LMA":"g m⁻²","Carbon":"% DM"}
# x-limits, ticks, step of density ticks. All products use identical row scales.
SCALES=dict(zip(ALL,[
    (24,61,[30,40,50,60],.05),(3,15,[5,10,15],.5),(14,70,[20,40,60],.03),
    (0,255,[0,100,200],.01),(-5,225,[0,100,200],.01),(0,235,[0,100,200],.03),
    (55,270,[100,150,200,250],.02),(43.5,57.5,[45,50,55],.1),(6,32,[10,20,30],.1),
    (0,135,[0,50,100],.01),(.6,3.6,[1,2,3],1),(2,18,[5,10,15],.2),(.6,2.65,[1,1.5,2,2.5],1)]))
RC={"font.family":"sans-serif","font.sans-serif":["DejaVu Sans","Arial","Liberation Sans"],"text.color":"black","axes.edgecolor":"black",
    "axes.labelcolor":"black","axes.titlecolor":"black","xtick.color":"black","ytick.color":"black",
    "axes.labelweight":"bold","axes.titleweight":"bold","pdf.fonttype":42,"svg.fonttype":"none",
    "savefig.dpi":1000,"axes.linewidth":.65,"pdf.compression":7,"path.simplify":False}

def align(fig,axes,qa):
    fig.canvas.draw()
    b=np.array([[a.get_position().bounds for a in row] for row in axes])
    assert np.ptp(b[:,:,2])<1.e-8 and np.ptp(b[:,:,3])<1.e-8
    assert np.max(np.ptp(b[:,:,0],axis=0))<1.e-8 and np.max(np.ptp(b[:,:,1],axis=1))<1.e-8

@plt.rc_context(RC)
def build(name, src=INPUT, dest=BASE, formats=("pdf","svg","png","tiff"), normalization="reference"):
    main=name=="Fig_5"
    labels,models=(MAIN,SELECTED) if main else (ALL,MODELS)
    output=Path(dest)/name
    qa=HERE/"qa"/name if Path(dest)==BASE else Path(dest)/"qa"/name
    output.mkdir(parents=True,exist_ok=True)
    qa.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(Path(src)/"densities_60m.csv")
    curves={(t,p):v for (t,p),v in df.groupby(["trait","product"],sort=False)}
    met=pd.read_csv(Path(src)/"map_metrics_60m.csv").set_index(["trait","product"])
    assert met.index.is_unique and len(met)==143 and len(curves)==156
    key="NRMSE_pct" if normalization=="reference" else "prediction_range_NRMSE_pct"
    W,H=(8.82,3.824) if main else (12.857,11.805)
    nr,nc=len(labels),len(models)
    fig,axes=plt.subplots(nr,nc,figsize=(W,H),dpi=300,squeeze=False,sharey="row",sharex="row")
    fig.subplots_adjust(left=(.72 if main else .75)/W,right=1-.12/W,top=1-.234/H,
                        bottom=(.57 if main else .52)/H,wspace=.215 if main else .23,
                        hspace=.397 if main else .48)
    fs,ts=(7,7) if main else (5.6,5.8)
    colors=["magenta","limegreen"]
    logs=[]
    for i,trait in enumerate(labels):
        lo,hi,xticks,inc=SCALES[trait]
        ypeak=max(curves[(trait,p)].density.max() for p in ["SHIFT"]+MODELS)
        ylim=ypeak/(.64 if main else .625)
        yticks=np.arange(0,ypeak*1.09,inc)
        if len(yticks)<3: yticks=np.arange(0,ypeak*1.08,inc/2)
        unit=UNITS.get(trait,"mg g⁻¹")
        for j,model in enumerate(models):
            ax=axes[i,j]
            m=met.loc[(trait,model)]
            for k,source in enumerate(["SHIFT",model]):
                a=curves[(trait,source)]
                x,y=a.x.to_numpy(),a.density.to_numpy()
                assert np.all(np.diff(x)>0) and x.min()>=lo and x.max()<=hi and len(x)==200, trait
                assert m.n==a.n.iloc[0] and y.max()<=ypeak
                ax.fill_between(x,0,y,color=colors[k],alpha=.10,linewidth=0)
                ax.plot(x,y,color=colors[k],lw=1.02 if main else .84,solid_capstyle="round")
            ax.set_xlim(lo,hi)
            ax.set_ylim(0,ylim)
            ax.set_xticks(xticks)
            ax.set_yticks(yticks)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f"{v:g}"))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p:f"{v:g}"))
            ax.tick_params(axis="both",length=1.8,width=.58,labelsize=ts,pad=1.1,direction="out",
                           labelleft=(j==0),labelbottom=True)
            for xy,txt in [(0.97,f"R² = {m.R2:.3f}"),(.814,f"NRMSE = {m[key]:.1f}%")]:
                ax.text(.036,xy,txt,va="top",ha="left",fontsize=fs,fontweight="bold",color="black",
                        transform=ax.transAxes)
            ax.set_xlabel(f"{trait} ({unit})",labelpad=.62 if main else .5,
                          fontsize=fs if trait!="Hemicellulose" else 5.15,fontweight="bold")
            if i==0:
                ax.set_title(f"({chr(97+j)}) {model}",fontsize=7.6 if main else 6.65,
                             fontstyle="italic",fontweight="bold",color="black",pad=4.3)
            if j==0:
                fig.text(.292/W,ax.get_position().y0+ax.get_position().height/2,trait,ha="center",
                    va="center",fontsize=(7.3 if main else 6.15) if trait!="Hemicellulose" else 5.8,
                    rotation=90,rotation_mode="anchor",fontstyle="italic",fontweight="bold")
            logs.append((trait,model,int(m.n),m.R2,m[key],m.RMSE))
    fig.text(.091/W,.5,"Density",fontsize=9.5,fontweight="bold",rotation=90,rotation_mode="anchor",
             va="center",ha="center")
    handles=[Line2D([],[],color=c,lw=1.7) for c in colors]
    fig.legend(handles,["SHIFT reference","Estimated"],loc="lower center",bbox_to_anchor=(.53,.033/H),
               borderaxespad=0,frameon=False,ncol=2,columnspacing=3.1,handlelength=2.3,
               handletextpad=.7,fontsize=8.3 if main else 8.5)
    pd.DataFrame(logs,columns=["trait","product","n","R2","NRMSE_pct","RMSE"]).to_csv(
        output/(name+"_metrics.csv"),index=False)
    align(fig,axes,qa)
    if "pdf" in formats: fig.savefig(output/f"{name}.pdf",dpi=1000,facecolor="white")
    if "svg" in formats: fig.savefig(output/f"{name}.svg",dpi=1000,facecolor="white")
    if "png" in formats: fig.savefig(output/f"{name}.png",dpi=1000,facecolor="white")
    if "tiff" in formats:
        fig.savefig(output/f"{name}.tiff",dpi=1000,facecolor="white",pil_kwargs={"compression":"tiff_lzw"})
    plt.close(fig)
    print(name,len(logs),"panels",str(output),flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--figures",nargs="+",choices=["Fig_5","Fig_S5"],default=["Fig_5","Fig_S5"])
    ap.add_argument("--formats",nargs="+",default=["pdf","svg","png","tiff"],choices=["pdf","svg","png","tiff"])
    ap.add_argument("--src",type=Path,default=INPUT)
    ap.add_argument("--out",type=Path,default=BASE)
    ap.add_argument("--normalization",choices=["reference","predicted"],default="reference")
    args=ap.parse_args()
    if args.normalization!="reference" and args.out==BASE: ap.error("Choose a separate --out directory for the alternate normalization.")
    for fig in args.figures: build(fig,args.src,args.out,args.formats,args.normalization)
