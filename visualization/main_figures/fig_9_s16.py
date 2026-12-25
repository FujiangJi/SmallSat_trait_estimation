"""Render the mixed-pixel figures from checked CSV data. Use --only 9, --only S16 or --only ndvi for one output."""
import study_paths as study
from pathlib import Path
import os,sys,json
os.environ['MPLBACKEND']='Agg'
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
ROOT=study.output_dir('13_sparse_vegetation/part2')
QA=ROOT/'qa'
DATA=ROOT/'source_data'
normal=next((f for f in ['Liberation Sans','Arial','DejaVu Sans'] if any(y.name==f for y in fm.fontManager.ttflist)),None)
narrow=next((f for f in ['Liberation Sans Narrow','Arial Narrow','Nimbus Sans Narrow','DejaVu Sans'] if any(y.name==f for y in fm.fontManager.ttflist)),None)
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':[normal,'DejaVu Sans'],
    'font.size':7,'axes.titleweight':'bold','axes.labelweight':'bold','axes.edgecolor':'black',
    'axes.labelcolor':'black','text.color':'black','xtick.color':'black','ytick.color':'black',
    'axes.linewidth':0.6,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
    'svg.hashsalt':'SHIFT-G6-P2','savefig.facecolor':'white','figure.facecolor':'white',
    'figure.dpi':300,'lines.solid_capstyle':'butt','axes.unicode_minus':True})
names=['EMIT','PlanetScope','DSSFNet','MSHFNet','MSAHFNet','SSFCNN','TFNet','ConSSFCNN','ResTFNet','MSDCNN','SSRNet']
traits=['Chl a+b','LWC','LDMC','LMA','Lignin','Cellulose','Hemicellulose','Carbon','Nitrogen','Phenolics','Phosphorus','Potassium','Sulfur']
means=pd.read_csv(DATA/'validation_means.csv').set_index(['source','trait'])
assert len(means)==143 and means.index.is_unique
def textcolor(rgb):
    a=np.array(rgb[:3])
    luminance=np.sum(np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)*[.2126,.7152,.0722])
    return 'white' if luminance<0.179 else 'black'
def export(fig,key,axes,ids,**groups):
    folder=ROOT/key
    folder.mkdir(exist_ok=True)
    fn=folder/key
    fig.canvas.draw()
    # Bracketed headings are checked separately because the helper reads only bare letters.
    fig.savefig(QA/f'{key}.preview.png',dpi=300)
    if '--preview' not in sys.argv:
        fig.savefig(fn.with_suffix('.pdf'),dpi=1000)
        print('PDF',key,flush=True)
        fig.savefig(fn.with_suffix('.svg'),dpi=1000)
        fig.savefig(fn.with_suffix('.png'),dpi=1000)
        fig.savefig(fn.with_suffix('.tiff'),dpi=1000,pil_kwargs={'compression':'tiff_lzw'})
        print('Exported PDF, SVG, PNG, TIFF',key,flush=True)
    plt.close(fig)


def plot_fig9():
    data=means.mean_R2.unstack().loc[names,traits].to_numpy()
    change=pd.read_csv(DATA/'rmse_reduction_5m.csv').pivot(index='source',columns='trait',values='reduction_pct').loc[names[2:],traits].to_numpy()
    assert data.shape==(11,13) and change.shape==(9,13)
    assert data.min()>=0 and data.max()<=.6 and -5<=change.min() and change.max()<=25
    # Traits retain their measurement units. The two scores (R² and percent
    # reduction) use their own common scales across columns.
    units=means['unit'].unstack().loc[names,traits]
    assert units.notna().all().all() and units.nunique().eq(1).all()
    errors=means.mean_RMSE.unstack().loc[names[1:],traits].to_numpy()
    assert (errors[0]>0).all()
    np.testing.assert_allclose(change,100*(1-errors[1:]/errors[0]),atol=1e-9)
    # Panel heights are proportional to the observed number of sources.
    W=180/25.4*72
    h=15.20
    gap=44
    H=gap*3+20*h+8
    left,right=56,W-8
    fig=plt.figure(figsize=(W/72,H/72))
    cmap=mpl.colormaps['YlOrBr']
    rmmap=LinearSegmentedColormap.from_list('paired_change',[
            (0,'#aa3f27'),(3/30,'#f5b9a2'),(5/30,'#fffaf3'),(10/30,'#cae8e2'),
            (15/30,'#86cbc1'),(20/30,'#3e9f99'),(25/30,'#107370'),(1,'#004449')],N=601)
    axes=[]
    records=[]
    y=H
    titles=['Validation R² at 60 m','Validation R² at selected 5 m pixels',
            'RMSE reduction (%) relative to PlanetScope at 5 m']
    for ix,(v,sources) in enumerate([(data[:1],names[:1]),(data[1:],names[1:]),(change,names[2:])]):
        n=len(sources)
        b=y-gap-n*h
        ax=fig.add_axes([left/W,b/H,(right-left)/W,n*h/H])
        axes.append(ax)
        colors=cmap if ix<2 else rmmap
        norm=Normalize(0,.6) if ix<2 else Normalize(-5,25)
        ax.pcolormesh(v,cmap=colors,norm=norm,edgecolors='white',linewidth=.40,antialiased=True)
        ax.set(xlim=(0,13),ylim=(n,0))
        ax.set_xticks(np.arange(13)+.5,traits,fontfamily=narrow,weight='bold',fontsize=6.65,color='black')
        ax.set_yticks(np.arange(n)+.5,sources,fontfamily=narrow,fontstyle='italic',weight='bold',fontsize=7.55,color='black')
        ax.xaxis.tick_top()
        ax.tick_params(axis='y',length=0,pad=3.5)
        ax.tick_params(axis='x',length=0,pad=10.9)
        # The unit line needs the Unicode superscript minus in DejaVu Sans.
        for j,unit in enumerate(units.iloc[0]):
            fig.text((left+(j+.5)*(right-left)/len(traits))/W,(y-gap+6.4)/H,
                     f'({unit})',family='DejaVu Sans',weight='bold',fontsize=5.85,
                     ha='center',va='center',color='black')
        for sp in ax.spines.values():sp.set_visible(False)
        for j,tr in enumerate(traits):
            for i,src in enumerate(sources):
                a=v[i,j]
                label=(f'{a:.3f}' if ix<2 else f'{a:.1f}').replace('-','−')
                ax.text(j+.5,i+.5,label,fontsize=7.75,weight='bold',ha='center',va='center',color=textcolor(colors(norm(a))))
                records.append(('abc'[ix],src,tr,a,label))
        fig.text(7/W,(y-14)/H,'('+('abc'[ix])+')',ha='left',va='center',weight='bold',fontsize=10.2)
        fig.text(28/W,(y-14)/H,titles[ix],ha='left',va='center',fontsize=9.4,weight='bold')
        # Identical scales in the two R² panels. A linear, zero-centred transition for change.
        bar=fig.add_axes([(W-161)/W,(y-13.5)/H,148/W,5.5/H],label='<colorbar'+str(ix)+'>')
        ticks=np.arange(7)/10 if ix<2 else np.arange(-5,26,5)
        cb=fig.colorbar(mpl.cm.ScalarMappable(cmap=colors,norm=norm),cax=bar,orientation='horizontal',ticks=ticks)
        cb.solids.set_rasterized(False)
        cb.solids.set_edgecolor('face')
        cb.solids.set_linewidth(.23)
        cb.outline.set_visible(False)
        bar.tick_params(labelsize=6.3,width=.40,length=1.9,pad=1.4)
        if ix<2:
            bar.text(-.056,.5,'R²',transform=bar.transAxes,ha='right',va='center',fontsize=8,weight='bold')
        else:
            cb.formatter=FuncFormatter(lambda val, pos: f'{val:.0f}%'.replace('-', '−'))
            cb.update_ticks()
        y=b
    df=pd.DataFrame(records,columns=['panel','source','trait','value','label'])
    assert len(df)==260
    df.to_csv(QA/'Fig_9.labels.csv',index=False)
    export(fig,'Fig_9',axes,['a','b','c'],column_groups=[['a','b','c']])

def plot_s16():
    """Fig. S16. All five validation splits, grouped as vector paths by split."""
    from matplotlib.path import Path as MplPath
    from matplotlib.patches import PathPatch
    from matplotlib.lines import Line2D
    pred=pd.read_csv(DATA/'split_predictions.csv.gz')
    # The original sparse-vegetation scatter plot has an 8 x 8 inch grid before
    # its tight crop. Preserve its physical grid size and the measured margins.
    # The upper part of each panel is reserved for the two printed statistics.
    scale=[(15,92,[25,50,75]),(1,46,[10,20,30]),(15,90,[25,50]),
        (-60,650,[0,200,400]),(-20,340,[50,150,250]),(50,400,[100,200,300]),
        (35,450,[100,300]),(46,61,[48,52,56]),(5,41,[10,20,30]),
        (0,190,[50,100,150]),(.30,4.7,[1,2,3]),(0,24,[5,10,15]),(.35,4.1,[1,2,3])]
    # Keep the original three colours but distinguish sources, never rank scales.
    col=['blue','orangered']+['limegreen']*9
    W,H=13139*72/1500,12832*72/1500
    fig=plt.figure(figsize=(W/72,H/72),dpi=300)
    left,top=42.9,H-18.25
    right,bottom=left+8*72,top-8*72
    grid=fig.add_gridspec(13,11,left=left/W,right=right/W,bottom=bottom/H,top=top/H,
                           wspace=.35,hspace=.20)
    font='DejaVu Sans'
    axes=[]
    ids=[]
    logs=[]
    groups=pred.groupby(['source','trait'])
    for i,tr in enumerate(traits):
        lo,hi,ticks=scale[i]
        L=hi-lo
        for j,src in enumerate(names):
            ax=fig.add_subplot(grid[i,j])
            axes.append(ax)
            ids.append(f'r{i+1:02}c{j+1:02}')
            pos=ax.get_position()
            h,w=pos.height*H,pos.width*W
            a=groups.get_group((src,tr)).sort_values(['split','pair_id'])
            assert len(a)==370 and a.pair_id.nunique()==241
            x=a.estimate.to_numpy().reshape(5,74)
            y=a.reference.to_numpy().reshape(5,74)
            sd=a.sd_20_fits.to_numpy().reshape(5,74)
            assert (sd>=0).all()
            assert np.min(x-sd)>lo and np.max(x+sd)<hi and y.min()>lo and y.max()<hi
            row=means.loc[(src,tr)]
            ax.set(xlim=(lo,hi),ylim=(lo,hi))
            ax.set_facecolor((0,0,0,.01))
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            # End the grid at the annotation band, above every point and SD.
            assert (y.max()-lo)/L+1.12/h < .685
            assert (y.min()-lo)/L > 1.12/h
            for tick in ticks:
                ax.axvline(tick,ymax=.68,color='gray',lw=.2,ls=':',zorder=.4)
                if (tick-lo)/L<.68:
                    ax.axhline(tick,color='gray',lw=.2,ls=':',zorder=.4)
            ax.tick_params(axis='both',which='major',direction='out',labelsize=5,length=1,
                           width=.8,pad=.1)
            for spine in ax.spines.values():spine.set_linewidth(.8)
            for artist in ax.get_xticklabels()+ax.get_yticklabels():
                artist.set_fontfamily(font)
            # Reproduce scatter(s=3,facecolor='none',linewidths=.5,alpha=1)
            # as compound vector paths. Every point and error bar is retained.
            unit=MplPath.unit_circle()
            radius=np.sqrt(3)/2
            ring=unit.vertices*np.array([L*radius/w,L*radius/h])
            for k in range(5):
                endpoints=np.stack([x[k]-sd[k],x[k]+sd[k]],1).ravel()
                bar=MplPath(np.column_stack([endpoints,np.repeat(y[k],2)]),
                            np.tile([MplPath.MOVETO,MplPath.LINETO],74))
                ax.add_artist(PathPatch(bar,edgecolor='k',facecolor='none',alpha=1.,lw=.15,zorder=1))
                points=np.column_stack([x[k],y[k]])
                rings=MplPath((ring[None,:,:]+points[:,None,:]).reshape(-1,2),np.tile(unit.codes,74))
                ax.add_artist(PathPatch(rings,edgecolor=col[j],facecolor='none',lw=.5,alpha=1.,zorder=2))
            # Preserve the diagonal through the data and leave the stats clear.
            for seg in [(0,.68),(.84,1)]:
                ax.plot(seg,seg,transform=ax.transAxes,ls='--',c='k',lw=.5,zorder=2.5)
            r2=f'R² = {row.mean_R2:.3f}'
            nrmse=f'NRMSE={row.mean_NRMSE_pct:.1f}%'
            text=r2+'   '+nrmse
            for yy,line in [(.85,r2),(.715,nrmse)]:
                # Keep both labels on the original 5 pt baselines, with upright values.
                prefix='R²' if line==r2 else 'NRMSE'
                ax.text(.022,yy,prefix,transform=ax.transAxes,ha='left',va='baseline',fontsize=5,
                        style='italic',family=font,color='black',zorder=10)
                offset_pt=5.9 if prefix=='R²' else 18.5
                ax.text(.022+offset_pt/w,yy,line[len(prefix):],transform=ax.transAxes,ha='left',va='baseline',
                        fontsize=5,family=font,color='black',zorder=10)
            if i==0:
                ax.text(.5,1.04,src,transform=ax.transAxes,va='bottom',ha='center',
                        color='black',family=font,weight='bold',style='italic',fontsize=6)
            if j==0:
                face=font if tr!='Hemicellulose' else 'Liberation Sans'
                for offset,tag in [(-3.6,tr),(3.6,f'({row.unit})')]:
                    fig.text((left-.45*w+offset)/W,pos.y0+pos.height/2,tag,ha='center',va='center',
                             fontsize=6,color='black',rotation=90,rotation_mode='anchor',
                             family=face if tag==tr else font,style='italic',weight='bold')
            logs.append((tr,src,lo,hi,x.size,int((x<0).sum()),x.min(),x.max(),y.min(),y.max(),
                         (x-sd).min(),(x+sd).max(),text))
    # Source grouping and titles remain outside the plotting rectangles.
    box0=axes[0].get_position()
    box1=axes[1].get_position()
    box2=axes[10].get_position()
    for x1,x2,title in [(box0.x0,box0.x1,'(a)  60 m'),(box1.x0,box2.x1,'(b)  Selected 5 m vegetation pixels')]:
        fig.text((x1+x2)/2,(H-4.8)/H,title,ha='center',va='center',fontsize=6.2,weight='bold',family=font)
        fig.add_artist(Line2D([x1,x2],[(H-9.2)/H]*2,color='black',lw=.45,transform=fig.transFigure))
    fig.text((left-.055*(right-left))/W,(bottom+top)/(2*H),'AVIRIS-NG Reference Trait Values',
             family=font,fontsize=8,fontweight='bold',rotation=90,rotation_mode='anchor',va='center',ha='center')
    fig.text((left+right)/(2*W),(bottom-.025*(top-bottom))/H,'Predicted Trait Values',
             family=font,fontsize=8,fontweight='bold',va='center',ha='center')
    info=pd.DataFrame(logs,columns=['trait','product','lower','upper','n','n_negative','min_x','max_x',
        'min_y','max_y','min_endpoint','max_endpoint','metrics'])
    assert info.n.sum()==52910 and info.n_negative.sum()==1
    info.to_csv(QA/'Fig_S16.panels.csv',index=False)
    export(fig,'Fig_S16',axes,ids)

def plot_ndvi():
    """Optional supplementary figure. Original in-footprint NDVI values on their 5 m grid."""
    from matplotlib.patches import Rectangle
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FormatStrFormatter
    points=pd.read_csv(DATA/'ndvi_points.csv').set_index('pair_id')
    obs=pd.read_csv(DATA/'ndvi_grids.csv',index_col='pair_id')
    examples=pd.read_csv(DATA/'ndvi_examples.csv')
    np.testing.assert_allclose(obs.median(axis=1),points.ndvi_median)
    xy=points[['ndvi_median','ndvi_selected']].values
    hit=xy[:,1]>xy[:,0]
    assert len(hit)==367 and sum(hit)==314 and (xy[:,0]!=xy[:,1]).all()
    assert obs.shape==(367,144)
    np.testing.assert_allclose(obs.values[np.arange(367),points.selected_index],xy[:,1])
    W,H=180/25.4*72,226
    fig=plt.figure(figsize=(180/25.4,H/72),dpi=300)
    bottom=61
    w=130
    starts=np.linspace(34,W-w-10,3)
    axes=[fig.add_axes([left/W,bottom/H,w/W,w/H]) for left in starts]
    cmap=LinearSegmentedColormap.from_list('contrast',[(0,'#f4e9c2'),(.38,'#dbdb9b'),(.58,'#91c58d'),(.76,'#48a77d'),(1,'#005545')])
    norm=Normalize(0.0,0.8)
    headers=['Above the median','Below the median','All 367 pairs']
    for i,(ax,head) in enumerate(zip(axes,headers)):
        fig.text(starts[i]/W,(H-10)/H,'('+('abc'[i])+')',fontsize=9.5,weight='bold',ha='left',va='center')
        fig.text((starts[i]+16)/W,(H-10)/H,head,fontsize=9,weight='bold',ha='left',va='center')
        ax.tick_params(width=.55,length=2.5,labelsize=7,pad=2.5)
        for edge in ax.spines.values():edge.set_linewidth(.6)
        if i==2:continue
        rec=examples.iloc[i]
        a=obs.loc[rec.pair_id].to_numpy().reshape(12,12)
        r,c=divmod(int(rec.selected_index),12)
        assert abs(a[r,c]-rec.ndvi_selected)<1e-10 and abs(np.median(a)-rec['median'])<1e-10
        values=np.arange(0,61,5)
        ax.pcolormesh(values,values,a[::-1],cmap=cmap,norm=norm,edgecolors='#F2F5ED',linewidth=.24,antialiased=True)
        # Center-based membership on the native EMIT grid. r=0 is the northernmost row.
        for color,weight in [('white',2.4),('black',1.25)]:
            ax.add_patch(Rectangle((c*5,55-r*5),5,5,fill=False,edgecolor=color,lw=weight,zorder=2))
        ax.set(xlim=(0,60),ylim=(0,60),xticks=[0,15,30,45,60],yticks=[0,15,30,45,60])
        ax.set_xlabel('Distance east (m)',fontsize=7.6,fontweight='bold',labelpad=2.7,color='black')
        if i==0:ax.set_ylabel('Distance north (m)',fontsize=7.6,fontweight='bold',labelpad=2.7,color='black')
        desc=f"Selected {rec.ndvi_selected:.3f}    Median {rec['median']:.3f}"
        fig.text((starts[i]+w/2)/W,(H-24)/H,desc,fontsize=7.25,ha='center',va='center')
    # Footprint axes are schematic within-cell distances. Both panels have the same calibrated scale.
    bar=fig.add_axes([(starts[0]+78)/W,18/H,(starts[1]+w-starts[0]-83)/W,6/H],label='<colorbar>')
    cb=fig.colorbar(mpl.cm.ScalarMappable(norm=norm,cmap=cmap),cax=bar,orientation='horizontal',ticks=np.arange(0,.81,.1))
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor('face')
    cb.outline.set_visible(False)
    bar.tick_params(labelsize=6.65,length=2,pad=2,width=.45)
    bar.text(-.047,.5,'PlanetScope NDVI',va='center',ha='right',transform=bar.transAxes,fontsize=7.4,weight='bold')
    ax=axes[-1]
    ax.set(xlim=(.20,.80),ylim=(.20,.80),xticks=[.2,.4,.6,.8],yticks=[.2,.4,.6,.8])
    assert xy.min()>.20 and xy.max()<.80
    ax.set_axisbelow(True)
    ax.grid(color='#DCE2E1',lw=.35)
    ax.plot([.20,.80],[.20,.80],lw=.7,color='black',ls=(0,(4,3)),zorder=1)
    color=['#007568','#BC5729']
    for m,clr in zip([hit,~hit],color):
        ax.scatter(xy[m,0],xy[m,1],s=11,facecolors=clr,edgecolors='white',linewidths=.27,alpha=.82,zorder=2)
    ax.scatter(examples['median'],examples.ndvi_selected,marker='s',s=38,facecolors='none',edgecolors='black',linewidths=.8,zorder=3)
    ax.set_xlabel('Median NDVI within the 60 m pixel',fontsize=7.6,weight='bold',labelpad=2.7,color='black')
    ax.set_ylabel('NDVI at the selected 5 m pixel',fontsize=7.6,weight='bold',labelpad=3.0,color='black')
    fig.text((starts[2]+w/2)/W,(H-24)/H,'Median paired difference  +0.056',fontsize=7.25,ha='center',va='center')
    for j,txt in enumerate(['Above median     314  (85.6%)','Below median       53  (14.4%)']):
        y0=22.3-10.5*j
        fig.add_artist(Line2D([(starts[2]+15)/W],[y0/H],marker='o',markersize=4.2,mec='none',
                              mfc=color[j],linestyle='None',transform=fig.transFigure))
        fig.text((starts[2]+21)/W,y0/H,txt,va='center',fontsize=7.15,color='black')
    export(fig,'NDVI_check',axes,['a','b','c'],row_groups=[['a','b','c']])

if __name__=='__main__':
    if '--only' not in sys.argv or '9' in sys.argv: plot_fig9()
    if '--only' not in sys.argv or 'S16' in sys.argv: plot_s16()
    if '--only' not in sys.argv or 'ndvi' in sys.argv: plot_ndvi()
