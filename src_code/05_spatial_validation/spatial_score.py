"""Paired spatial sensitivity summaries. No refitting or tuning on test outcomes."""
from spatial_fit import P,R,FITS,engine,S,T,DISPLAY,LABEL,np,pd,cKDTree,GAP
NBOOT=1000
a=pd.read_csv(P/'locations.csv',index_col='point_id')
xy=a[['x','y']].to_numpy()
summary, pairs, metrics, ncomp, traitrows, regions=[],[],[],[],[],[]

def archive():
    data=[]
    for k in range(5):
        split=pd.read_csv(R/f'5_random_modeling_clean/splits/split{k}_ids.csv')
        with np.load(R/f'7_temporal_revision/cache/full{k}.npz') as z:
            names=list(z['sources'])
            ids=z['ids']
            assert np.array_equal(ids,np.sort(split.query('set=="val"').point_id))
            assert a.main.iloc[ids].all()
            data.append((ids,z['err2'][:,[names.index(s) for s in S[1:]]]))
    return data

def loadfold(tag,k):
    pp=[]; yy=[]
    for i,s in enumerate(S):
        with np.load(FITS/f'{tag}_{s}_{k}.npz') as z:
            if not i:
                tr,te=z['train'],z['test']
                assert not np.intersect1d(tr,te).size and len(np.unique(te))==len(te)
                if tag.startswith('spatial'):
                    assert (a.distance_m.iloc[np.r_[tr,te]]>GAP).all()
                    assert (cKDTree(xy[tr]).query(xy[te])[0]>GAP).all()
                    assert (a.region.iloc[te]==k).all()
                elif tag=='matched_random':
                    assert (a.distance_m.iloc[np.r_[tr,te]]>GAP).all()
                    assert (a.random_fold.iloc[te]==k).all()
                else:
                    assert a.inside.iloc[tr].all() and not a.inside.iloc[te].any()
            assert np.array_equal(z['train'],tr) and np.array_equal(z['test'],te)
            y=z['truth']; p=z['pred'][0]
            # Original LWC is fresh-mass water %. LDMC = 100 minus this quantity.
            y[:,2]=100-y[:,2]; p[:,2]=100-p[:,2]
            if i>1: np.testing.assert_array_equal(y,yy[1])
            yy.append(y); pp.append(p)
            for t,v in enumerate(z['selected'][0]):
                ncomp.append((tag,k,LABEL[i],DISPLAY[t],int(v)))
    return (te,np.stack(yy,1),np.stack(pp,1))

def within(data,mask):
    return [tuple(v[mask.iloc[row[0]].values] for v in row) for row in data]

def bootstrap(data,km):
    u=np.unique(np.concatenate([i for i,e in data]))
    grid,ind=np.unique(np.floor(xy[u]/(1000*km)),axis=0,return_inverse=True)
    nb=len(grid)
    ix=pd.Series(ind,index=u)
    w=np.vstack([np.ones(nb),np.random.default_rng(86010+km).multinomial(nb,np.full(nb,1/nb),size=NBOOT)])
    avg=0.
    for i,e in data:
        bins=ix.loc[i].values
        totals=np.zeros((nb,130))
        np.add.at(totals,bins,e.reshape(len(i),130))
        n=w@np.bincount(bins,minlength=nb)
        assert n.min()>0
        avg+=np.sqrt((w@totals)/n[:,None]).reshape(len(w),10,13)/len(data)
    vals=np.median(100*(1-avg[:,1:]/avg[:,:1]),axis=(1,2))
    return nb,vals[0],*np.percentile(vals[1:],[2.5,97.5])

def score(name,data,mask):
    # The repeat-random design averages split RMSEs. New designs use exactly one prediction per location.
    dat=within(data,mask)
    sizes=[len(z[0]) for z in dat]
    ux=np.unique(np.concatenate([z[0] for z in dat]))
    if len(dat)==1: assert np.array_equal(ux,np.flatnonzero(mask))
    delta=None
    if len(dat[0])==3:
        ids,y,p=dat[0]
        err=p-y
        sq=[(ids,err[:,1:]**2)]
        r1=y-y.mean(axis=0); r2=p-p.mean(axis=0)
        corr=(r1*r2).sum(axis=0)/np.sqrt((r1**2).sum(axis=0)*(r2**2).sum(axis=0))
        delta=corr[2:]**2-corr[1]**2
        root=np.sqrt((err**2).mean(axis=0))
        nrmse=100*root/np.ptp(y,axis=0)
        bias=err.mean(axis=0)
        for i,s in enumerate(LABEL):
            for t,trait in enumerate(DISPLAY):
                metrics.append((name,s,60 if i==0 else 5,trait,len(ids),root[i,t],nrmse[i,t],
                               corr[i,t],corr[i,t]**2,bias[i,t]))
    else:
        sq=dat
    avg=np.mean([np.sqrt(e.mean(0)) for i,e in sq],axis=0)
    imp=100*(1-avg[1:]/avg[0])
    assert imp.shape==(9,13) and np.isfinite(imp).all()
    row=dict(analysis=name,eligible=int(mask.sum()),n_unique=len(ux),min_test=min(sizes),max_test=max(sizes),
             lower_RMSE=int((imp>0).sum()),median_reduction_pct=np.median(imp))
    for km in [1,2]:
        nb,m,l,h=bootstrap(sq,km)
        assert np.isclose(np.median(imp),m,atol=1.e-7)
        row.update({f'blocks_{km}km':nb,f'lo_{km}km':l,f'hi_{km}km':h})
    if delta is not None:
        row.update(higher_r2=int((delta>0).sum()),median_delta_r2=np.median(delta))
    summary.append(row)
    for t,trait in enumerate(DISPLAY):
        traitrows.append((name,trait,int((imp[:,t]>0).sum()),np.median(imp[:,t]),imp[:,t].min(),imp[:,t].max()))
        for i,s in enumerate(LABEL[2:]):
            pairs.append((name,s,trait,avg[0,t],avg[i+1,t],imp[i,t],delta[i,t] if delta is not None else np.nan))
    print(f'{name:<27} n={len(ux):>5d} median={np.median(imp):6.2f}% CI [{row["lo_1km"]:6.2f}, {row["hi_1km"]:6.2f}] positive={row["lower_RMSE"]:3d}/117',flush=True)

if __name__=='__main__':
    d=a.distance_m
    masks={'all':a.main,'inside':a.main&a.inside,'outside':a.main&~a.inside,
           'outside_low':a.main&~a.inside&(a.hls_mean_abs_z<.5),'exclude3':a.main&(d>0),
           'exclude3_120m':a.main&(d>120),'strict':a.main&a.strict}
    rand=archive()
    for key,mask in masks.items(): score('random_'+key,rand,mask)
    for key in ['main','no_trim']:
        use=a[key]
        transfer=[loadfold('transfer_'+key,0)]
        if key=='main':
            for what in ['outside','exclude3','exclude3_120m']:
                score('transfer_'+what,transfer,masks[what])
        score('transfer_'+key+'_strict',transfer,use&a.strict)
        five=[loadfold('spatial_'+key,k) for k in range(5)]
        ids,y,p=[np.concatenate(q) for q in zip(*five)]
        assert len(ids)==len(np.unique(ids)) and np.array_equal(np.sort(ids),np.flatnonzero(use&a.strict))
        score('spatial_'+key,[(ids,y,p)],use&a.strict)
        for k,(u,yy,pp) in enumerate(five):
            mse=np.sqrt(((pp[:,1:]-yy[:,1:])**2).mean(0))
            change=100*(1-mse[1:]/mse[0])
            regions.append((key,k,len(u),int((change>0).sum()),np.median(change),change.min(),change.max()))
        if key=='main':
            score('spatial_main_low',[(ids,y,p)],use&a.strict&(a.hls_mean_abs_z<.5))
    folds=[loadfold('matched_random',k) for k in range(5)]
    ids,y,p=[np.concatenate(q) for q in zip(*folds)]
    assert np.array_equal(np.sort(ids),np.flatnonzero(a.main&a.strict))
    score('matched_random',[(ids,y,p)],a.main&a.strict)
    out=pd.DataFrame(summary)
    expected=pd.read_csv(R/'7_temporal_revision/tables/blocks.csv')
    for k,name in [('full','random_all'),('outside_low','random_outside_low')]:
        for km in [1,2]:
            prev=expected.query("group==@k and block_km==@km and baseline=='Planet'").iloc[0]
            vals=out.query('analysis==@name').iloc[0]
            np.testing.assert_allclose([vals.median_reduction_pct,vals[f'lo_{km}km'],vals[f'hi_{km}km']],
                                       [prev.reduction_pct,prev.lower,prev.upper],rtol=1e-7)
    out.to_csv(P/'summary.csv',index=False)
    for name,rows,cols in [
        ('by_trait',traitrows,'analysis trait lower_of_9 median_reduction_pct min_pct max_pct'),
        ('by_pair',pairs,'analysis product trait RMSE_PlanetScope RMSE_fused reduction_pct delta_r2'),
        ('metrics',metrics,'analysis product reference_m trait n RMSE NRMSE_pct pearson_r r_squared bias'),
        ('components',ncomp,'design fold product trait components'),
        ('by_region',regions,'sample fold n lower_of_117 median_reduction_pct min_pct max_pct')]:
        pd.DataFrame(rows,columns=cols.split()).to_csv(P/(name+'.csv'),index=False)
