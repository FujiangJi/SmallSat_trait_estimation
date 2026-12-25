"""Create Fig. S18 from the three supplied source tables. No raw site records are required."""
import study_paths as study
from pathlib import Path
import os,sys,shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
HOME=study.output_dir('10_reference_uncertainty/formal')
LOCAL=(HOME/'source_data/overall.csv').exists()
OUT=HOME if LOCAL else HOME/'figures/Fig_S18'
SRC=OUT/'source_data';QC=HOME/'checks'
for path in (SRC,QC):path.mkdir(exist_ok=True,parents=True)
stems=['overall','by_trait','product_groups']
if not LOCAL:
    for stem in stems:
        df=pd.read_csv(HOME/'results'/(stem+'.csv'),float_precision='round_trip')
        groups=['primary','matched_random','spatial_main'] if stem=='overall' else ['primary']
        df.loc[df.design.isin(groups)].to_csv(SRC/(stem+'.csv'),index=False)
overall,traits,metrics=[pd.read_csv(SRC/(stem+'.csv')) for stem in stems]
assert len(overall)==21 and len(traits)==91 and len(metrics)==21
assert (overall.loc[overall.scenario!='Original','n']==500).all()
scenarios=['Original','S1','S2','S3']
legend=['Original','S1   Independent','S2   Spatially correlated','S3   Larger, spatially correlated']
colors=['#323B43','#1D619D','#00786E','#BB4C1E']
markers=['o','s','D','^']
plt.rcParams.update({
    'font.family':'sans-serif','font.sans-serif':['Liberation Sans','Arial','DejaVu Sans'],
    'font.size':7.6,'axes.labelsize':8,'xtick.labelsize':7.2,'ytick.labelsize':7.3,
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,
    'xtick.major.size':2.6,'ytick.major.size':0,'axes.labelpad':4.3,
    'xtick.major.width':.55,'xtick.major.pad':3.2,'ytick.major.pad':4.8,
    'axes.facecolor':'white','figure.facecolor':'white','savefig.facecolor':'white',
    'text.color':'black','axes.titlecolor':'black','axes.edgecolor':'black',
    'axes.labelcolor':'black','xtick.color':'black','ytick.color':'black',
    'axes.labelweight':'bold','axes.titleweight':'bold','pdf.fonttype':42,
    'svg.fonttype':'none','ps.fonttype':42,'svg.hashsalt':'SHIFT-conditional-reference',
    'savefig.dpi':1000
})
def axes_style(ax,tag,title,xlab,lab,xlim,ticks):
    ax.set_xlim(*xlim)
    ax.set_xticks(ticks)
    ax.set_ylim(len(lab)-.5,-.5)
    ax.set_yticks(range(len(lab)),lab)
    ax.set_xlabel(xlab,color='black',fontweight='bold')
    ax.annotate('('+tag+')',xy=(0,1),xycoords='axes fraction',xytext=(0,8),
                textcoords='offset points',size=10.7,weight='bold',color='black')
    ax.annotate(title,xy=(0,1),xycoords='axes fraction',xytext=(18,8),
                textcoords='offset points',size=8.8,weight='bold',color='black')
    for r in range(0,len(lab),2):
        ax.axhspan(r-.5,r+.5,fc='#EFF4F7',ec='none',zorder=0)
    for x in ticks:
        if x>xlim[0]:
            ax.axvline(x,color='#52606B' if x==0 else '#D7E1E7',lw=.72 if x==0 else .45,zorder=1)
def point(ax,i,y,df,key):
    assert len(df)==1
    r=df.iloc[0]
    lo,m,hi=[r[key+s] for s in ('_lo','','_hi')]
    assert ax.get_xlim()[0]<lo<=m<=hi<ax.get_xlim()[1],(key,m,lo,hi)
    c=colors[i]
    if i:
        ax.hlines(y,lo,hi,lw=1.05,color=c,zorder=3)
        ax.vlines([lo,hi],y-.048,y+.048,lw=.76,color=c,zorder=3)
    ax.plot(m,y,ls='none',marker=markers[i],ms=[4.05,3.85,4.06,4.8][i],
            mfc=c if i else 'white',mec='white' if i else c,mew=.45 if i else 1.,zorder=4)
def make():
    fig=plt.figure(figsize=(180/25.4,174/25.4),dpi=1000)
    grid=fig.add_gridspec(3,2,left=.143,right=.981,bottom=.083,top=.889,wspace=.445,hspace=.685,height_ratios=(3,3,4))
    a,b,c=[fig.add_subplot(grid[i,0]) for i in range(3)]
    d=fig.add_subplot(grid[:,1])
    sources=['PlanetScope','Fused HR-HSI','EMIT']
    yl=['PlanetScope\n(5 m)','Fused HR-HSI\n(5 m)','EMIT\n(60 m)']
    axes_style(a,'a','Agreement with reference maps','R²',yl,(0,.70),np.arange(0,.71,.1))
    axes_style(b,'b','Normalized error','NRMSE (%)',yl,(0,35),np.arange(0,36,5))
    groups=['Full sample\n(fixed PLSR)','Full sample\n(refitted PLSR)','Matched random\n(refitted PLSR)','Buffered spatial\n(refitted PLSR)']
    axes_style(c,'c','Overall reduction at 5 m','RMSE reduction (%)',groups,(-4,10),np.arange(-4,11,2))
    c.axhline(1.5,lw=.65,color='#8B9BA5',ls=(0,(3,2)),zorder=2)
    named=traits.loc[traits.PLSR.eq('Original'),'trait'].tolist()
    assert len(set(named))==13 and named[2]=='LDMC'
    axes_style(d,'d','Reduction by trait at 5 m','RMSE reduction (%)',named,(-1,14),np.arange(0,15,2))
    for ax in [a,b]:
        ax.axhline(1.5,lw=.65,color='#8B9BA5',ls=(0,(3,2)),zorder=2)
    for i,sc in enumerate(scenarios):
        mode='Refitted' if i else 'Original'
        u=metrics[(metrics.scenario==sc)&(metrics.PLSR==mode)]
        v=traits[(traits.scenario==sc)&(traits.PLSR==mode)]
        off=(i-1.5)*.218
        for k,src in enumerate(sources):
            row=u[u.source==src]
            point(a,i,k+off,row,'R2')
            point(b,i,k+off,row,'NRMSE_pct')
        for k,design in enumerate(['primary','primary','matched_random','spatial_main']):
            method='Refitted' if k else 'Fixed'
            which='Original' if not i else method
            point(c,i,k+off,overall[(overall.design==design)&(overall.scenario==sc)&(overall.PLSR==which)],'reduction_pct')
        for k,t in enumerate(named):
            point(d,i,k+off,v[v.trait==t],'reduction_pct')
    handles=[Line2D([0],[0],marker=m,ls='none',ms=5.3 if i==3 else 4.6,
               mfc=col if i else 'white',mec=col,mew=.6 if i else 1,label=label)
              for i,(col,m,label) in enumerate(zip(colors,markers,legend))]
    fig.legend(handles=handles,ncol=4,loc='center',bbox_to_anchor=(.5,.971),fontsize=7.7,
               frameon=False,borderaxespad=0,handlelength=1,handletextpad=.4,columnspacing=2.0)
    fig.canvas.draw()
    fig.savefig(OUT/'Fig_S18.pdf',dpi=1000)
    fig.savefig(OUT/'Fig_S18.svg',dpi=1000)
    fig.savefig(OUT/'Fig_S18.png',dpi=1000)
    fig.savefig(OUT/'Fig_S18.tiff',dpi=1000,pil_kwargs={'compression':'tiff_lzw'})
    plt.close(fig)
    for ext in ['png','tiff']:
        with Image.open(OUT/('Fig_S18.'+ext)) as im:
            assert min(im.info['dpi'])>999
            print(ext,im.size,im.info['dpi'])
            if ext=='png':
                im.thumbnail((1440,1392),Image.Resampling.LANCZOS)
                im.convert('RGB').save(QC/'preview.png')
                im.convert('L').save(QC/'grayscale.png')
if __name__=='__main__':make()
