"""All inferential units below are paired map comparisons, never independent field data."""
from project import *
MODES=['Fixed','Refitted']
SC=['S1','S2','S3']
def groups():
    yield 'Original','Original',0,slice(0,1)
    yield 'Matched mask','Original',0,slice(1,2)
    for j,sc in enumerate(SC):
        for i,mode in enumerate(MODES):
            yield sc,mode,i,slice(2+D*j,2+D*(j+1))
def q(x,k):
    a,b,c=np.quantile(x,[.025,.5,.975],axis=0)
    return {k:b,k+'_lo':a,k+'_hi':c}
def summarize(meta,cols):
    for sc,method,i,sl in groups():
        row=dict(**meta,scenario=sc,PLSR=method)
        for key,values in cols.items():
            x=values[i,sl]
            row.update(q(x,key))
        yield row
def contrast(meta,values):
    for sc,method,i,sl in groups():
        x=values[i,sl]
        yield dict(**meta,scenario=sc,PLSR=method,**q(x,'value'),positive=int((x>0).sum()),zero=int((x==0).sum()),draws=len(x))
def repeated(x):return np.broadcast_to(x,(2,len(x)))
def moments(n,y,yy,x,xx,xy,span):
    mse=(xx+yy-2*xy)/n
    assert np.min(mse)>-1e-8
    rmse=np.sqrt(np.maximum(0,mse))
    vy=yy*n-y*y;vx=xx*n-x*x
    assert (vy>0).all() and (vx>0).all()
    r=(xy*n-x*y)/np.sqrt(vy*vx)
    assert np.max(abs(r))<1.00000001
    return dict(r=r,R2=r*r,RMSE=rmse,NRMSE_pct=100*rmse/np.asarray(span)[...,0:1],
                NRMSE_draw_pct=100*rmse/span,bias=(x-y)/n,SD_ratio=np.sqrt(vx/vy),
                reference_SD=np.broadcast_to(np.sqrt(vy)/n,x.shape),map_SD=np.sqrt(vx)/n,
                reference_mean=np.broadcast_to(y/n,x.shape),map_mean=x/n)
def metrics(z,scale):
    if scale==5:
        v=moments(z[0],z[1],z[2],z[[3,8]],z[[4,9]],z[[5,10]],z[31]-z[30])
        v.update(pct_lt20=100*z[[6,11]]/z[0],pct_lt30=100*z[[7,12]]/z[0])
    elif scale==60:
        v=moments(z[13],z[14],z[15],z[[16,19]],z[[17,20]],z[[18,21]],z[33]-z[32])
        v.update(pct_abs_below_EMIT=100*z[[44,45]]/z[13])
    else:
        n=z[[22,24]];n2=z[[26,28]]
        v=dict(n_full=n,pct_negative=100*z[[23,25]]/n,n_half=n2,pct_negative_half=100*z[[27,29]]/n2,
            mean_r=z[[34,35]]/n,centered_RMSE=np.sqrt(z[[36,37]]/(144*n)),
            centered_SD_ratio=np.sqrt(z[[40,41]]/z[[38,39]]),
            centered_r=z[[42,43]]/np.sqrt(z[[38,39]]*z[[40,41]]))
    for k,a in v.items():assert a.shape==(2,1502) and np.isfinite(a).all(),(scale,k)
    return v
def points(file,h,save=None):
    old=pd.read_csv(MPT/'point_metrics.csv')
    old=old.loc[old.trait==L[h]].sort_values('point')
    regions=[];diff=[]
    for p,row in enumerate(old.itertuples()):
        y,x=file['point'+str(p)].astype(float)
        assert len(x)==row.n==144 and np.isfinite(x).all() and np.min(y)>=0
        sy=y.sum(0)
        X=np.stack([np.broadcast_to(x[:,:1],x.shape),x])
        count=len(x)
        m=moments(count,sy,(y*y).sum(0),X.sum(1),(X*X).sum(1),(X*y).sum(1),np.ptp(y,axis=0))
        m.update(ref_mean=repeated(y.mean(0)),pred_mean=X.mean(1))
        for key,ref in [('r',row.pearson_r),('R2',row.R2),('RMSE',row.RMSE),('NRMSE_pct',row.NRMSE_pct)]:
            diff.append(dict(trait=L[h],point=p+1,metric=key,original=ref,recovered=m[key][0,0],error=m[key][0,0]-ref))
        for (sc,mode,i,sl),rec in zip(groups(),summarize(dict(trait=L[h],point=p+1,figure=row.figure),m)):
            neg=m['r'][i,sl]<0
            rec.update(n_pixels=row.n,negative_draws=int(neg.sum()),draws=len(neg))
            regions.append(rec)
        if save is not None:
            save[(h,p)]=m
    return regions,diff
def parts(h):
    paths=list(PART.glob('map_'+str(h)+'_*.npz'))
    return sorted([p for p in paths if all(w not in p.name for w in ['pilot','tmp'])])
def read(h):
    allrows={};check=[];direct=[];pt=[];links=[];seen=[]
    for f in parts(h):
        with np.load(f) as z:
            assert int(z['h'])==h
            assert z['diagnostic'][:,5:].sum()==0
            v=z['diagnostic']
            check.append(dict(trait=L[h],file=f.name,**{sc+'_scale_ratio':np.sqrt(r[2]/r[3]) for sc,r in zip(SC,v)},
                       **{sc+'_n_zero':int(r[4]) for sc,r in zip(SC,v)}))
            for rec in z['checks']:
                tile,source,mx,rel,e,y=rec
                direct.append(dict(trait=L[h],source=P[int(source)],tile=int(tile),max_abs=mx,scaled=rel,
                    RMSE=np.sqrt(e),relative_rmse=np.sqrt(e/y)))
            if 7 in z['sources']:
                pt,links=points(z,h)
            for s,arr in zip(z['sources'],z['sums']):
                if s in allrows:
                    np.testing.assert_allclose(arr,allrows[s],atol=1e-7,rtol=1e-11)
                allrows[int(s)]=arr
    return allrows,check,direct,pt,links
def run(partial=False):
    runs=[h for h in range(13) if parts(h)]
    if not partial:assert len(runs)==13
    support=pd.read_csv(QC/'support.csv').set_index('trait')
    prior5=pd.read_csv(M5/'pixel_counts.csv').set_index(['trait','source'])
    prior60=pd.read_csv(M60/'map_metrics_60m.csv').set_index(['trait','source'])
    rows=[];pstats=[];diffs=[];checks=[];direct=[];bcheck=[];paired=[];ranks=[];winners=[]
    allvals={};names=[];collected=[];allpairs=[]
    for h in runs:
        data,z,k,point,df=read(h)
        if not partial:assert sorted(data)==list(range(11))
        if 7 not in data or 1 not in data:continue
        collected.append(h)
        print('summary',L[h],sorted(data),flush=True)
        pstats.extend(point);diffs.extend(df);checks.extend(z);direct.extend(k)
        for s,raw in sorted(data.items()):
            for scale in ([60] if not s else [5,60,'within']):
                meta=dict(trait=L[h],source=P[s],scale=scale)
                vals=metrics(raw,scale)
                allvals[h,s,scale]=vals
                if scale in [5,60]:
                    n=raw[0 if scale==5 else 13]
                    orig=(prior5 if scale==5 else prior60).loc[L[h],S[s]]
                    for key in (['pct_lt20','pct_lt30'] if scale==5 else ['R2','RMSE','NRMSE_pct']):
                        a=vals[key][0,0]
                        b=orig[key]
                        bcheck.append(dict(**meta,metric=key,archived=b,reproduced=a,error=a-b,mask_only=vals[key][0,1],
                                          mask_only_delta=vals[key][0,1]-a))
                    vals=dict(n=repeated(n),**vals)
                rows.extend(summarize(meta,vals))
        for s in sorted(data):
            if s<2:continue
            for scale in (5,60,'within'):
                for other in ([0,1] if scale==60 else [1]):
                    a=allvals[h,s,scale];b=allvals[h,other,scale]
                    qset=dict(relative_RMSE_reduction=100*(1-a['RMSE']/b['RMSE']),delta_R2=a['R2']-b['R2']) if scale!='within' else dict(delta_mean_r=a['mean_r']-b['mean_r'],delta_negative_pp=a['pct_negative']-b['pct_negative'])
                    if scale==5:qset.update({f'gain_{t}_pp':a[f'pct_lt{t}']-b[f'pct_lt{t}'] for t in (20,30)})
                    for name,v in qset.items():
                        meta=dict(trait=L[h],source=P[s],baseline=P[other],scale=scale,metric=name)
                        paired.extend(contrast(meta,v))
                        names.append([L[h],P[s],P[other],str(scale),name])
                        allpairs.append(v)
        if len(data)==11:
            r=np.stack([allvals[h,j,60]['R2'] for j in range(11)])
            e=np.stack([allvals[h,j,60]['RMSE'] for j in range(11)])
            top_r=r.argmax(0);top_e=e.argmin(0)
            winners.append(np.stack([top_r,top_e]))
            for sc,mode,i,sl in groups():
                a=top_r[i,sl];b=top_e[i,sl]
                for j in range(11):
                    ranks.append(dict(trait=L[h],source=P[j],scenario=sc,PLSR=mode,n=len(a),best_R2=int((a==j).sum()),
                              best_RMSE=int((b==j).sum()),best_both=int(((a==j)&(b==j)).sum())))
    assert rows
    dst=QC/'interim' if partial else OUT
    dst.mkdir(exist_ok=True)
    for scale,label in [(5,'metrics_5m'),(60,'metrics_60m'),('within','within_cell')]:
        pd.DataFrame([r for r in rows if r['scale']==scale]).to_csv(dst/(label+'.csv'),index=False)
    for name,v in [('point_metrics',pstats),('contrast_by_trait',paired),('rank_by_trait',ranks)]:
        if v:pd.DataFrame(v).to_csv(dst/(name+'.csv'),index=False)
    for name,v in [('point_check',diffs),('map_check',bcheck),('precision',direct),('reference_check',checks)]:
        f=pd.DataFrame(v);f.to_csv((dst if partial else QC)/(name+'.csv'),index=False)
        if 'error' in f:print(name,f.groupby('metric').error.agg(lambda x:x.abs().max()).to_dict())
    if not partial:
        assert len(ranks)==13*11*8 and len(pstats)==13*5*8
        np.savez_compressed(OUT/'comparisons.npz',columns=np.array(names),values=np.stack(allpairs),winners=np.stack(winners))
    return allvals
if __name__=='__main__':run('--partial' in sys.argv)
