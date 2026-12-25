"""Complete the five inset diagnostics, preserving x = ConSSFCNN and y = SHIFT."""
from summaries import *
def main():
    prior=pd.read_csv(MPT/'point_metrics.csv').set_index(['trait','point'])
    rows=[];qc=[];draws=[];short=[]
    for h,label in enumerate(L):
        path=next(p for p in parts(h) if '0-1-7' in p.name)
        with np.load(path) as raw:
            for p in range(5):
                y,x=raw[f'point{p}'].astype(float);e=raw[f'em{p}'].astype(float)
                old=prior.loc[label,p+1]
                for sc,method,i,sl in groups():
                    n=sl.stop-sl.start
                    t=y[:,sl]
                    z=x[:,sl] if i else np.broadcast_to(x[:,0:1],t.shape)
                    em=e[sl] if i else np.broadcast_to(e[0],(n,))
                    tm=t.mean(0);zm=z.mean(0)
                    dx=z-zm;dy=t-tm
                    cov=(dx*dy).sum(0);s1=(dx**2).sum(0);s2=(dy**2).sum(0)
                    r=cov/np.sqrt(s1*s2)
                    slopes=cov/s1
                    meta=dict(trait=label,point=p+1,figure=old.figure,scenario=sc,PLSR=method)
                    v=dict(ConSSFCNN=zm,SHIFT_mean=tm,EMIT=em,ConSSFCNN_mean_bias=zm-tm,
                        EMIT_mean_bias=em-tm,local_r=r,slope=slopes,intercept=tm-slopes*zm,
                        SD_ratio=np.sqrt(s1/s2),range_ratio=np.ptp(z,axis=0)/np.ptp(t,axis=0))
                    if sc=='Original':
                        for col in ('EMIT','ConSSFCNN','SHIFT_mean','slope','intercept'):
                            key='ConSSFCNN_mean' if col=='ConSSFCNN' else col
                            qc.append(dict(trait=label,point=p+1,metric=key,
                                error=float(v[col][0]-old[key])))
                    record=dict(**meta,draws=n,negative_r=int((r<0).sum()),EMIT_below=int((em<tm).sum()),
                             ConSSFCNN_below=int((zm<tm).sum()),smaller_ConSSFCNN_abs_bias=int((abs(zm-tm)<abs(em-tm)).sum()),
                             smaller_ConSSFCNN_SD=int((s1<s2).sum()))
                    for key,values in v.items():record.update(q(values,key))
                    rows.append(record)
                    draws.append(pd.DataFrame(dict(**meta,draw=np.arange(1,n+1) if n>1 else [0],**v)))
    data=pd.DataFrame(rows)
    checks=pd.DataFrame(qc)
    print('Max absolute errors from archived insets',checks.groupby('metric').error.agg(lambda x:x.abs().max()).to_dict())
    assert checks.error.abs().max()<1.e-5
    tbl=pd.read_csv(OUT/'point_metrics.csv')
    for k in ('trait','scenario','PLSR','point'):assert (data[k]==tbl[k]).all()
    np.testing.assert_allclose(data.local_r,tbl.r,atol=3e-9)
    np.testing.assert_array_equal(data.negative_r,tbl.negative_draws)
    full=pd.concat(draws,ignore_index=True)
    assert len(full)==65*3002
    for (sc,method),a in full.groupby(['scenario','PLSR'],sort=False):
        g=a.assign(negative=a.local_r<0,compressed=a.SD_ratio<1,em_below=a.EMIT_mean_bias<0,
               closer=abs(a.ConSSFCNN_mean_bias)<abs(a.EMIT_mean_bias)).groupby('draw')
        row=dict(scenario=sc,PLSR=method,draws=len(g))
        assert (g.size()==65).all()
        for name in ('negative','compressed','em_below','closer'):row.update(q(g[name].sum().values,name))
        short.append(row)
    out=pd.DataFrame(short)
    print(out[['scenario','PLSR','negative','compressed','em_below','closer']].to_string(index=False))
    checks.to_csv(QC/'inset_check.csv',index=False)
    data.to_csv(OUT/'inset_metrics.csv',index=False)
    out.to_csv(OUT/'inset_summary.csv',index=False)
    full.to_csv(OUT/'inset_draws.csv.gz',index=False,compression=dict(method='gzip',compresslevel=4,mtime=0))
if __name__=='__main__':main()
