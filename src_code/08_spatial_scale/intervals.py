"""Repeat the manuscript's paired block resampling, with the fits held fixed."""
from metrics import *
def resample(km):
    occupied=u['val'].any(axis=0)
    keys,which=np.unique(np.floor(u['xy'][occupied]/(1000*km)),axis=0,return_inverse=True)
    nb=len(keys)
    mapping=np.full(len(ids),-1,dtype=int)
    mapping[occupied]=which.reshape(-1)
    draws=np.random.default_rng(86010+km).multinomial(nb,np.full(nb,1/nb),size=1000)
    w=np.vstack([np.ones(nb),draws])
    rms=np.zeros((len(w),21,13))
    for j,v in enumerate(u['val']):
        bins=mapping[v]
        assert bins.min()>=0
        counts=w@np.bincount(bins,minlength=nb)
        assert (counts>0).all() and counts[0]==3831
        coarse=[]
        for source in sources:
            with np.load(FITS/f'full_{source}_{j}.npz') as m:
                assert np.array_equal(m['test'],ids[v])
                coarse.append((m['pred']-m['truth'])**2)
        fine=(p5[:,j]-y5[j])**2
        err=np.concatenate([fine,np.stack(coarse)],axis=0).transpose(1,0,2).reshape(3831,-1)
        grouped=np.zeros((nb,21*13))
        np.add.at(grouped,bins,err)
        rms+=np.sqrt((w@grouped)/counts[:,None]).reshape(len(w),21,13)/5
    fine,coarse=rms[:,:10],rms[:,10:]
    results=[]
    def append(scale,base,x,model='Nine fused products'):
        z=x.reshape(len(w),-1)
        margin=np.median(z,axis=1)
        lo,hi=np.percentile(margin[1:],[2.5,97.5])
        results.append([km,occupied.sum(),nb,1000,scale,model,base,z.shape[1],(z[0]>0).sum(),margin[0],lo,hi])
    for scale,est,base,label in [(5,fine[:,1:],fine[:,0],'PlanetScope'),(60,coarse[:,2:],coarse[:,1],'PlanetScope'),(60,coarse[:,2:],coarse[:,0],'EMIT')]:
        change=100*(1-est/base[:,None,:])
        append(scale,label,change)
        for i,prod in enumerate(names[2:]):
            append(scale,label,change[:,i,:],prod)
    append(60,'PlanetScope',100*(1-coarse[:,0,:]/coarse[:,1,:]),'EMIT')
    old=pd.read_csv(T/'tables/blocks.csv').query('group=="full" and baseline=="Planet" and block_km==@km').iloc[0]
    np.testing.assert_allclose(results[0][-3:],old[['reduction_pct','lower','upper']].to_numpy(dtype=float),atol=1e-7)
    return results
if __name__=='__main__':
    q=pd.DataFrame(resample(1)+resample(2),columns=['block_km','unique_validation_sites','blocks','draws','scale_m','product','baseline','comparisons','lower_RMSE','median_reduction_pct','p025','p975'])
    check=pd.read_csv(DATA/'comparison_by_trait.csv')
    for i,row in q[q['product']=='Nine fused products'].iterrows():
        subset=check[check.design==('original_5m' if row.scale_m==5 else 'refit_60m_full')]
        r=subset['reduction_ps' if row.baseline=='PlanetScope' else 'reduction_em']
        assert np.isclose(r.median(),row.median_reduction_pct) and (r>0).sum()==row.lower_RMSE
    q.to_csv(DATA/'block_intervals.csv',index=False)
    print(q[q['product'].isin(['Nine fused products','ConSSFCNN','EMIT'])].round(3).to_string(index=False))
