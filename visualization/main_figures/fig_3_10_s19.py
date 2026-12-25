"""Draw Figs. 3, 10 and S19 using the tables from prepare_fig_3_10_s19.py."""
import study_paths as study
from pathlib import Path
import sys, os, argparse, subprocess, json, itertools
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

ROOT=study.output_dir('14_spectral_weighting/part5_figures_tables')
QA=ROOT/'qa'
DATA=ROOT/'source_data'
PRE=ROOT/'previews'
for d in (QA,PRE):d.mkdir(exist_ok=True)
normal=next(name for name in ['Liberation Sans','Arial','DejaVu Sans'] if any(f.name==name for f in fm.fontManager.ttflist))
narrow=next(name for name in ['Liberation Sans Narrow','Arial Narrow',normal] if any(f.name==name for f in fm.fontManager.ttflist))
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':[normal,'DejaVu Sans'],
  'font.size':8,'text.color':'black','axes.edgecolor':'black','axes.labelcolor':'black','axes.titlecolor':'black',
  'xtick.color':'black','ytick.color':'black','axes.labelweight':'bold','axes.titleweight':'bold',
  'axes.linewidth':0.65,'axes.unicode_minus':True,'legend.frameon':False,'pdf.fonttype':42,
  'svg.fonttype':'none','ps.fonttype':42,'svg.hashsalt':'shift-g7','figure.facecolor':'white',
  'savefig.facecolor':'white','figure.dpi':300,'lines.solid_capstyle':'round','path.simplify':False})
TRAITS=['Chla+b','LWC','LDMC','LMA','Lignin','Cellulose','Hemicellulose','Carbon','Nitrogen','Phenolics','Phosphorus','Potassium','Sulfur']
ARCH=['MSAHFNet','TFNet']
BLUE,ORANGE='#145F9E','#B64B12'
def read(k):return pd.read_csv(DATA/(k+'.csv'))
def text_trait(t):return 'Chl a+b' if t=='Chla+b' else t
def title(ax,letter,text,size=9,dy=3):
    # Parenthesized letters are audited as complete headings, not bare letters.
    label=ax.annotate('('+letter+') '+text,(0,1),xycoords='axes fraction',xytext=(0,dy),
                      textcoords='offset points',weight='bold',fontsize=size,ha='left',va='baseline',
                      color='black',annotation_clip=False)
    label.set_gid('heading-'+letter)
    return label
def publish(fig,axes,name,preview=False):
    path=ROOT/name
    path.mkdir(exist_ok=True)
    stem=path/name
    ids=list('abcdefghijklm'[:len(axes)])
    fig.canvas.draw()
    rd=fig.canvas.get_renderer()
    for ax in axes:
        if hasattr(ax,'_tick_test'):assert [tick.get_text() for tick in ax.get_xticklabels()]==ax._tick_test
    anchors=[]
    for ax,k in zip(axes,ids):
        head=next(obj for obj in ax.texts if obj.get_gid()=='heading-'+k)
        box=head.get_window_extent(rd)
        rect=ax.get_window_extent(rd)
        anchors.append({'panel':k,'title':head.get_text(),'x':(box.x0-rect.x0)*72/fig.dpi,'y':(box.y0-rect.y1)*72/fig.dpi})
    for dim in ('x','y'):assert np.ptp([k[dim] for k in anchors])<1.5
    (QA/(name+'.headings.json')).write_text(json.dumps(anchors,indent=2))
    fig.savefig(stem.with_suffix('.pdf'),dpi=1000,metadata={'Creator':'Matplotlib','Title':name})
    fig.savefig(stem.with_suffix('.svg'),dpi=1000)
    fig.savefig(PRE/(name+'.png'),dpi=300)
    if not preview:
        fig.savefig(stem.with_suffix('.png'),dpi=1000)
        fig.savefig(stem.with_suffix('.tiff'),dpi=1000,pil_kwargs={'compression':'tiff_lzw'})
    print(name, 'preview' if preview else 'complete',flush=True)
    plt.close(fig)

def range_labels(ax,groups):
    # Place all labels in a dedicated strip. Separate close intervals without changing the bands.
    rr=ax.figure.canvas.get_renderer()
    props=fm.FontProperties(family=narrow,size=7.8 if 'Narrow' in narrow else 6.7)
    labels=[str(a)+'–'+str(b) for a,b in groups]
    width=ax.get_window_extent(rr).width
    radii=np.array([rr.get_text_width_height_descent(z,props,ismath=False)[0]/(2*width) for z in labels])
    centers=np.array([((l+r)/2-ax.get_xlim()[0])/np.ptp(ax.get_xlim()) for l,r in groups])
    xx=np.clip(centers,radii+.006,1-radii-.006)
    for _ in range(40):
        for i in range(len(xx)-1):
            gap=max(0,xx[i]+radii[i]+radii[i+1]+.010-xx[i+1])
            xx[i]-=gap/2; xx[i+1]+=gap/2
        xx=np.clip(xx,radii+.006,1-radii-.006)
    assert all(np.diff(xx)>(radii[:-1]+radii[1:]+.008))
    for x,lab in zip(xx,labels):
        ax.text(x,.906,lab,transform=ax.transAxes,ha='center',va='center',fontproperties=props)
def fig3(preview):
    # Original 10 x 8 inch plotting area, with the same outer space as the former tight export.
    w,h=10.767,8.676
    prof=read('Fig3_profiles')
    masks=read('Fig3_weights')
    intervals=read('Fig3_windows').set_index('trait')
    fig=plt.figure(figsize=(w,h))
    gs=fig.add_gridspec(7,2,left=.667/w,right=10.667/w,bottom=.456/h,top=8.456/h,wspace=.1,hspace=.4)
    axes=[]
    ticks=[500,50,500,100,3000,5000,5000,100,300,5000,20,15,4]
    for j,t in enumerate(TRAITS):
        ax=fig.add_subplot(gs[j//2,j%2]); axes.append(ax)
        f=prof[prof.trait==t]
        assert f.n_models.eq(200).all() and f.sd_coefficient.ge(0).all()
        x,y,sd=f[['wavelength_nm','mean_coefficient','sd_coefficient']].to_numpy().T
        assert (np.diff(x)>0).all()
        mask=masks[masks.trait==t]
        weighted=mask.loc[mask.is_weighted==1,'wavelength_nm'].to_numpy()
        groups=[(z[0],z[-1]) for z in np.split(weighted,np.flatnonzero(np.diff(weighted)>10)+1)]
        assert ', '.join(f'{a}–{b}' for a,b in groups)==intervals.loc[t,'windows_nm']
        if j<3:
            ax.set_xlim(302,2496)
            ax.set_xticks(np.arange(500,2251,250))
        else:
            ax.set_xlim(933,2466)
            ax.set_xticks(np.arange(1000,2401,200))
        dy=ticks[j]
        ymin=min((y-sd).min(),-dy); ymax=max((y+sd).max(),dy)
        extent=ymax-ymin
        ax.set_ylim(ymin-.062*extent,ymax+.30*extent)
        ax.set_yticks([-dy,0,dy])
        # Stop both the line and ribbon at gaps in the original AVIRIS-NG wavelengths.
        for idx in np.split(np.arange(x.size),np.flatnonzero(np.diff(x)>7.5)+1):
            ax.fill_between(x[idx],(y-sd)[idx],(y+sd)[idx],alpha=.1,color='blue',lw=.8,zorder=2)
            ax.plot(x[idx],y[idx],color='blue',linewidth=1.5,zorder=3)
        ax.axhline(0,color='red',linestyle='--',lw=1,zorder=4)
        for lo,hi in groups:
            # A band is drawn as a 10 nm bin. Text gives the extreme band centers.
            ax.axvspan(lo-5,hi+5,ymin=0,ymax=.818,facecolor='#D9D9D9',edgecolor='none',zorder=0)
        range_labels(ax,groups)
        title(ax,chr(97+j),text_trait(t),size=9,dy=2.8)
        ax.tick_params(labelsize=8,direction='in',length=3.2,width=.78,pad=3)
        for sp in ax.spines.values():sp.set_linewidth(.8)
        if j in [11,12]:ax.set_xlabel('Wavelength (nm)',fontsize=10,fontweight='bold',labelpad=3.5)
    fig.text(.166/w,4.456/h,'PLSR coefficients',fontsize=10,fontweight='bold',rotation=90,rotation_mode='anchor',va='center',ha='center')
    handles=[Line2D([],[],color='blue',lw=1.5,label='Mean PLSR coefficient'),
             Patch(facecolor='#E5E5FF',edgecolor='#BCBCFF',lw=.7,label='±1 SD across 200 models'),
             Patch(facecolor='#D9D9D9',edgecolor='none',label='Selected spectral features')]
    loc=gs[6,1].get_position(fig)
    fig.legend(handles=handles,loc='center',bbox_to_anchor=(loc.x0+loc.width/2,loc.y0+loc.height*.36),
               fontsize=9.5,handlelength=2.2,labelspacing=.44,ncol=1)
    publish(fig,axes,'Fig3',preview)


from matplotlib.patches import Rectangle

from matplotlib.patches import Rectangle
def paired_table():
    p=read('Fig10_pairs')
    summary=read('TableS10_traits').set_index(['architecture','trait'])
    overall=read('TableS10_medians').set_index('architecture')
    assert len(p)==130 and len(summary)==26 and summary.index.is_unique
    assert (p.base_RMSE>0).all() and not p.duplicated(['architecture','trait','seed']).any()
    rdelta=p.weighted_R2-p.base_R2
    ndelta=p.weighted_NRMSE_pct-p.base_NRMSE_pct
    reduction=100*(1-p.weighted_RMSE/p.base_RMSE)
    for a,b in [(rdelta,p.delta_R2),(ndelta,p.delta_NRMSE_pp),(reduction,p.RMSE_reduction_pct)]:
        np.testing.assert_allclose(a,b,rtol=0,atol=1.e-10)
    # Check concordance in the observed runs, without assuming it after averaging.
    assert ((rdelta>0)==(ndelta<0)).all() and ((ndelta<0)==(reduction>0)).all()
    assert np.all((reduction>0).astype(int)==p.both) and (abs(reduction)>1.e-9).all()
    rows=[]
    for a in ARCH:
        for t in TRAITS:
            f=p[(p.architecture==a)&(p.trait==t)].sort_values('seed')
            assert list(f.seed)==list(range(5))
            gain=100*(1-f.weighted_RMSE.mean()/f.base_RMSE.mean())
            dr=f.delta_R2.mean()
            dn=f.delta_NRMSE_pp.mean()
            seeds=f.RMSE_reduction_pct.to_numpy()
            wins=int((seeds>0).sum())
            z=summary.loc[(a,t)]
            np.testing.assert_allclose([gain,dr,dn,wins],[z.RMSE_reduction_pct,z.delta_R2,z.delta_NRMSE_pp,z.n_seeds_both],rtol=0,atol=1.e-10)
            rows.append(dict(architecture=a,trait=t,delta_R2=dr,delta_NRMSE_pp=dn,RMSE_reduction_pct=gain,
                        n_lower_RMSE=wins,**{f'seed_{i}_pct':u for i,u in enumerate(seeds)}))
    df=pd.DataFrame(rows)
    assert sum(df.n_lower_RMSE.between(1,4))==24
    for a in ARCH:
        g=df[df.architecture==a]
        for key in ['delta_R2','delta_NRMSE_pp','RMSE_reduction_pct']:
            np.testing.assert_allclose(g[key].median(),overall.loc[a,key],atol=1.e-10)
    df.to_csv(DATA/'Fig10_display.csv',index=False)
    return df
GOOD='#216CA1'
BAD='#BA5428'
SOFT=['#F9EAE0','#E1F0F8']
INK=['#80310E','#124D75']
def signed(x,dp):
    assert abs(x)>0.5*10**(-dp)
    return f'{x:+.{dp}f}'.replace('-','−')
def rect(ax,x,y,w,h,c,z=1):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=c,edgecolor='none',linewidth=0,zorder=z))
def label(ax,x,y,s,sz=8.4,bold=False,col='black',ha='center'):
    return ax.text(x,y,s,ha=ha,va='center',fontsize=sz,color=col,weight='bold' if bold else 'normal',zorder=4,clip_on=False)
def fig10(preview,metrics=False):
    df=paired_table()
    width_mm=182
    w=width_mm/25.4*72
    gap=17;left=67;right=4;hh=20
    half=(w-gap-left-right)/2
    top=51;bottom=32;h=top+bottom+hh*13
    fig,axes=plt.subplots(1,2,figsize=(width_mm/25.4,h/72),
          gridspec_kw=dict(left=left/w,right=1-right/w,bottom=bottom/h,top=1-top/h,wspace=gap/half))
    size=11.2
    heatleft=half-24.8-size*5
    countx=half-10.7
    barw=heatleft-8; center=barw/2
    scale=barw/6.00
    for j,(ax,a) in enumerate(zip(axes,ARCH)):
        ax.set_xlim(0,half)
        ax.set_ylim(13*hh,0)
        ax.set_axis_off()
        title(ax,chr(97+j),a,10.5,36)
        ax.plot([0,half],[-29,-29],lw=.75,color='#293943',clip_on=False)
        if not j:
            label(ax,-5,-9,'Trait',8.6,True,ha='right')
        sub=df[df.architecture==a].reset_index(drop=True)
        assert list(sub.trait)==TRAITS
        if metrics:
            label(ax,barw*.222,-14,'ΔR²',9.2,True)
            label(ax,barw*.72,-14,'ΔNRMSE (pp)',8.7,True)
        else:
            label(ax,center,-21,'RMSE reduction (%)',8.65,True)
            for tick in [-2,-1,0,1,2]:
                xp=center+tick*scale
                label(ax,xp,-8.5,str(tick).replace('-','−'),8)
                if tick==0:
                    ax.plot([xp,xp],[0,13*hh],lw=.72,color='#576779',zorder=.55)
                else:
                    ax.plot([xp,xp],[-2.3,0],lw=.65,color='#465667',clip_on=False)
        label(ax,heatleft+2.5*size,-21,'Seed pair',8.15,True)
        for s in range(5):
            label(ax,heatleft+(s+.5)*size,-8.5,str(s),7.7)
        label(ax,countx,-21,'Gains',7.8,True)
        label(ax,countx,-8.5,'(n/5)',7.5)
        for i,row in enumerate(sub.itertuples(index=False)):
            y=(i+.5)*hh
            if not j:label(ax,-5,y,text_trait(row.trait),8.35,True,ha='right')
            if metrics:
                for k,(val,improved,xx,span) in enumerate([
                    (row.delta_R2,row.delta_R2>0,0,barw*.445),
                    (row.delta_NRMSE_pp,row.delta_NRMSE_pp<0,barw*.445+2,barw*.555-2)]):
                    idx=int(improved)
                    rect(ax,xx,y-hh/2+1,span,hh-2,SOFT[idx])
                    label(ax,xx+span/2,y,signed(val,4),8.55,True,INK[idx])
            else:
                g=row.RMSE_reduction_pct
                stop=center+scale*g
                c=GOOD if g>0 else BAD
                rect(ax,min(center,stop),y-4.85,abs(stop-center),9.7,c)
                # Text is outside the bar. No lower bound is imposed on a small change.
                label(ax,stop+np.sign(g)*2.45,y,signed(g,3),7.7,False,'black','left' if g>0 else 'right')
            for s in range(5):
                win=getattr(row,f'seed_{s}_pct')>0
                x=heatleft+(s+.5)*size
                rect(ax,x-(size-1)/2,y-5.5,size-1,11,GOOD if win else BAD)
                # Simple vector plus and minus marks keep a second cue in grayscale.
                rect(ax,x-2.4,y-.51,4.8,1.02,'white',3)
                if win:rect(ax,x-.51,y-2.4,1.02,4.8,'white',3)
            label(ax,countx,y,str(row.n_lower_RMSE)+'/5',8.15,row.n_lower_RMSE in (0,5))
        for z in range(14):
            ax.plot([0 if j else -left+4,half],[z*hh]*2,color='#81919C' if z in [0,13] else '#DDE3E7',
                     lw=.65 if z in [0,13] else .42,clip_on=False,zorder=0)
    labels=['Better with weighting','Worse with weighting'] if metrics else ['Lower RMSE with weighting','Higher RMSE with weighting']
    handles=[Patch(facecolor=c,edgecolor='none',label=s) for c,s in zip([GOOD,BAD],labels)]
    fig.legend(handles=handles,ncol=2,handlelength=1.25,handleheight=.9,handletextpad=.55,columnspacing=2.6,
               loc='center',bbox_to_anchor=(.52,14/h),fontsize=8.6)
    publish(fig,axes,'Fig10_metrics' if metrics else 'Fig10',preview)

def frame(ax,n):
    ax.set_ylim(n-.5,-.5)
    ax.set_yticks(range(n))
    ax.set_yticklabels([])
    ax.tick_params(axis='y',length=0,pad=6)
    ax.tick_params(axis='x',direction='out',length=3,width=.7,pad=3,labelsize=8)
    for name in ['top','right','left']:ax.spines[name].set_visible(False)
    ax.spines['bottom'].set_linewidth(.7)
    for y in np.arange(n-1)+.5:
        ax.axhline(y,color='#E1E6EA',lw=.45,zorder=-2)
    ax.axvline(0,color='#526577',lw=.82,ls=(0,(3,2)),zorder=0)
    ax.axhline(-.5,color='#6E7F8D',lw=.6,zorder=0,clip_on=False)
def seed_offsets(xpoints):
    # Dodge only along the categorical axis, preserving every paired effect along x.
    pos=[0.,-1.85,1.85,-3.55,3.55,-4.95,4.95]
    viable=[[p for p in pos if np.hypot(z,p)>4.67] for z in xpoints]
    cand=[(sum(y*y for y in yy)+.35*sum(yy)**2,yy) for yy in itertools.product(*viable)
          if all(np.hypot(xpoints[j]-xpoints[i],yy[j]-yy[i])>3.28 for j in range(5) for i in range(j)
                 if abs(xpoints[j]-xpoints[i])<3.28)]
    if not cand:
        raise ValueError(f'Cannot separate the markers at offsets {xpoints}')
    return np.array(min(cand)[1])
def figs19(preview):
    dims=['N','W','R']
    single=read('FigS19_seed_medians').set_index(dims+['seed']).sort_index()
    combined=read('FigS19_overall').set_index(dims).sort_index()
    keys=list(itertools.product([5,10],[10,20],[3,10]))
    assert list(combined.index)==keys and len(single)==24
    width_mm=182; w=width_mm/25.4*72
    left=111; gap=50; right=39; hh=25
    half=(w-left-gap-right)/2; bot=54; top=40; h=8*hh+bot+top
    fig,axes=plt.subplots(1,2,figsize=(width_mm/25.4,h/72),
                     gridspec_kw=dict(left=left/w,right=1-right/w,bottom=bot/h,top=1-top/h,wspace=gap/half))
    marks=[('o','#145F9E',4.6),('s','#BA510F',4.3),('^','#147C6E',5.2)]
    centers=[15,51,87]
    for k,(ax,metric) in enumerate(zip(axes,['window_reduction_pct','RMSE_reduction_pct'])):
        frame(ax,8)
        title(ax,'ab'[k],['Spectral reconstruction','Trait estimation'][k],9.6,25)
        ax.set_xlim(-5,5)
        ax.set_xticks(np.arange(-4,5,2))
        ax.set_xlabel('Median RMSE reduction (%)',fontsize=9.1,labelpad=4)
        ax.annotate('Overall',(1,1),xycoords='axes fraction',xytext=(17.5,6),
             textcoords='offset points',ha='center',size=8,weight='bold')
        for col,word in enumerate(['Higher error','Lower error']):
            ax.annotate(word,(.25+.5*col,1),xycoords='axes fraction',xytext=(0,6),
                        textcoords='offset points',ha='center',va='baseline',size=7.6)
        for i,key in enumerate(keys):
            overall=combined.loc[key,metric]
            seedvals=single.loc[key,metric].to_numpy()
            assert len(seedvals)==3 and max(abs(seedvals))<4.7 and abs(overall)<4.7
            if key==(10,20,3):ax.axhspan(i-.5,i+.5,facecolor='#EAF0F5',edgecolor='none',zorder=-3)
            ax.plot([seedvals.min(),seedvals.max()],[i,i],lw=.8,color='#93A4B3',zorder=1)
            # Retain the original seed ID and keep neighboring symbols apart.
            offsets=[0.,0.,0.]
            pool=overall*half/10
            for j,val in enumerate(seedvals):
                xp=val*half/10
                for off in [0.,-6.,6.,-8.5,8.5]:
                    if np.hypot(xp-pool,off)>5.95 and all(np.hypot(xp-seedvals[l]*half/10,off-offsets[l])>5.5 for l in range(j)):
                        offsets[j]=off
                        break
                else:raise ValueError('Insufficient marker separation')
                marker,col,ms=marks[j]
                ax.plot(val,i+offsets[j]/hh,ls='none',marker=marker,mfc=col,ms=ms,mec='white',mew=.45,zorder=3)
            ax.plot(overall,i,ls='none',marker='D',ms=5.,mfc='#172129',mec='white',mew=.48,zorder=4)
            ax.annotate(f'{overall:+.2f}'.replace('-','−'),(1,i),xycoords=('axes fraction','data'),xytext=(17.5,0),
                        textcoords='offset points',ha='center',va='center',fontsize=8.1,weight='bold')
    for cent,field in zip(centers,['Bands','Window','Ratio']):
        fig.text(cent/w,(h-top+6)/h,field,ha='center',va='baseline',size=8,weight='bold')
    for i,(n,win,ratio) in enumerate(keys):
        primary=(n,win,ratio)==(10,20,3)
        for cent,field in zip(centers,[str(n),f'±{win} nm',f'{ratio}:1']):
            fig.text(cent/w,(h-top-(i+.5)*hh)/h,field,ha='center',va='center',fontsize=8.1,
                     weight='bold' if primary else 'normal')
    legend=[Line2D([],[],ls='none',marker=mark,color=c,ms=ms,label=f'Seed {s}') for s,(mark,c,ms) in enumerate(marks)]
    legend+=[Line2D([],[],marker='D',ms=4.65,color='#172129',ls='none',label='Overall'),
             Patch(facecolor='#EAF0F5',edgecolor='#99ACBA',linewidth=.5,label='Primary setting')]
    fig.legend(handles=legend,loc='center',bbox_to_anchor=(.52,11/h),ncol=5,
               fontsize=8.3,columnspacing=1.9,handlelength=1.4,handletextpad=.45)
    publish(fig,axes,'FigS19',preview)

if __name__=='__main__':
    plots={'Fig3':fig3,'Fig10':fig10,'FigS19':figs19}
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview',action='store_true')
    parser.add_argument('--only',choices=list(plots))
    args=parser.parse_args()
    for name,plot in plots.items():
        if not args.only or args.only==name:
            with mpl.rc_context({'font.family':'DejaVu Sans'} if name=='Fig3' else {}):
                plot(args.preview)
