"""Conditional intervals for fixed PLSR predictions, sharing spatial blocks across treatments, seeds, traits, splits."""
from audit_predictions import *
def main():
    score=pd.read_csv(out/'all_traits.csv').set_index(['N','W','R','trait'])
    # First model = common baseline, then the 8 settings. Same order at all locations.
    held=[]
    for k in range(5):
        v=pd.read_csv(base/'BASELINE_S0'/f'LMA_split{k}_df.csv',usecols=['point_id','x','y']).sort_values('point_id')
        held.append(v)
    loc=pd.concat(held,ignore_index=True).drop_duplicates('point_id').set_index('point_id').sort_index()
    weights={}
    for km in (1,2):
        blocks,which=np.unique(np.floor(loc[['x','y']].to_numpy()/(km*1000)),axis=0,return_inverse=True)
        nb=len(blocks); rng=np.random.default_rng(86010+km)
        wt=np.vstack((np.ones((1,nb)),rng.multinomial(nb,np.full(nb,1/nb),size=1000)))
        result=np.zeros((len(wt),13,9,3))
        weights[km]=(wt,pd.Series(which,index=loc.index),result)
    for k in range(5):
        errors=np.empty((3831,13,9,3))
        for i,raw in enumerate(traits):
            for j,setting in enumerate([None]+settings):
                for s in range(3):
                    path=base/f'BASELINE_S{s}' if setting is None else guid/safe(raw)/tag(raw,*setting,s).upper()
                    v=pd.read_csv(path/f'{raw}_split{k}_df.csv',usecols=['point_id','mean',raw]).sort_values('point_id')
                    assert np.array_equal(v.point_id,held[k].point_id)
                    errors[:,i,j,s]=(v['mean']-v[raw])**2
        for km,(wt,bins,result) in weights.items():
            ids=bins.loc[held[k].point_id].to_numpy()
            total=np.zeros((wt.shape[1],errors.size//3831))
            np.add.at(total,ids,errors.reshape(3831,-1))
            count=wt@np.bincount(ids,minlength=wt.shape[1])
            assert (count>0).all()
            result+=np.sqrt((wt@total)/count[:,None]).reshape(result.shape)/5
        print('split',k,'done',flush=True)
    output=[]
    for km,(wt,bins,result) in weights.items():
        for j,(n,w,r) in enumerate(settings,1):
            x=100*(1-result[:,:,j,:].mean(axis=2)/result[:,:,0,:].mean(axis=2))
            for i,t in enumerate(list(traits.values())+['Median']):
                a=x[:,i] if i<13 else np.median(x,axis=1)
                if i<13:np.testing.assert_allclose(a[0],score.loc[(n,w,r,t),'RMSE_reduction_pct'],atol=1e-9)
                L,U=np.percentile(a[1:],[2.5,97.5])
                output.append(dict(N=n,W=w,R=r,trait=t,km=km,n_blocks=wt.shape[1],B=1000,RMSE_reduction_pct=a[0],lo_pct=L,hi_pct=U))
    df=pd.DataFrame(output)
    df.to_csv(out/'conditional_blocks.csv',index=False)
    print(df[df.trait=='Median'].round(4).to_string(index=False))
if __name__=='__main__':main()
