"""Separate CPU fits for selected buffered and matched random folds, using archived sample IDs."""
from formal_inputs import *
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import train_test_split
def check(tag,src,j,h,sc,d):
    i=2+D*SC.index(sc)+d-1
    idx=ftab().index
    with np.load(R/f'9_spatial_independence/fits/{tag}_{src}_{j}.npz') as f:
        tr=idx.get_indexer(f['train'])
        te=idx.get_indexer(f['test'])
    with np.load(FIT/f'{tag}_{src}_{j}.npz') as z:
        np.testing.assert_array_equal(tr,z['train'])
        np.testing.assert_array_equal(te,z['test'])
        k=z['k'][i,h]
        target=z['mse'][1,i,h]
    X=np.load(CACHE/f'X_{src}.npy')
    y=np.load(DATA/f'five_{sc}_{h}.npy',mmap_mode='r')[:,d-1]
    best,curve=base.select_components(X[tr],y[tr],seed=j)
    assert best==k
    preds=[]
    for repeat in range(20):
        keep=train_test_split(tr,test_size=.30,random_state=repeat)[0]
        preds.append(PLSRegression(n_components=best,scale=True).fit(X[keep],y[keep]).predict(X[te]).ravel())
    mse=np.mean((np.mean(preds,axis=0)-y[te])**2)
    err=abs(mse/target-1)
    assert err<1e-6
    return dict(design=tag,source=src,trait=NAMES[h],split=j,scenario=sc,draw=d,components=k,
                cpu_mse=mse,batch_mse=target,relative_error=err)
if __name__=='__main__':
    tests=[(design,s,j,h,sc,d) for design in ['spatial_main','matched_random']
           for s,j,h,sc,d in [('Planet',2,1,'S3',2),('CONSSFCNN',2,1,'S3',2),('Planet',0,7,'S2',317),
             ('MSAHFNET',0,7,'S2',317),('Planet',4,3,'S3',492),('RESTFNET',4,3,'S3',492)]]
    df=pd.DataFrame(Parallel(n_jobs=4)(delayed(check)(*args) for args in tests))
    df.to_csv(QC/'spatial_cpu.csv',index=False)
    print('Checks',len(df),'maximum relative MSE error',df.relative_error.max())
