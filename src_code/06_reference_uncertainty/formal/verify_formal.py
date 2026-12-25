"""Spot-check perturbed outcomes against the original sklearn pipeline and check spatial ranks."""
from formal_inputs import *
from sklearn.model_selection import train_test_split
from sklearn.cross_decomposition import PLSRegression

def check(src,h,j,sc,d):
    pos=2+SC.index(sc)*D+d-1
    with np.load(FIT/f'{src}_{j}.npz') as z:
        tr,te=z['train'],z['test']
        k0=z['components'][pos,h]
        i=pos*13+h
        b=z['coefs'][i]
        a=z['constant'][i]
        pc=z['press'][i]
        mse=z['stats'][1,pos,h,0]
    x=np.load(CACHE/f'X_{src}.npy')
    y=np.load(DATA/f'{"sixty" if src=="EMIT" else "five"}_{sc}_{h}.npy',mmap_mode='r')[:,d-1]
    cal,val=split_indices(ftab().index,j)
    np.testing.assert_array_equal(cal,tr)
    np.testing.assert_array_equal(val,te)
    k,press=base.select_components(x[tr],y[tr],seed=j)
    assert k==k0,(src,h,j,sc,d,k,k0)
    direct=[]
    for it in range(20):
        rows=train_test_split(tr,test_size=.30,random_state=it)[0]
        direct.append(PLSRegression(n_components=k,scale=True).fit(x[rows],y[rows]).predict(x[te]).ravel())
    pred=np.mean(direct,axis=0)
    e=float(abs(pred-(x[te]@b+a)).max())
    r=float(abs(press.cv_press.to_numpy()/pc-1).max())
    m=float(abs(np.mean((y[te]-pred)**2)/mse-1))
    assert e<1e-4 and r<1e-5 and m<1e-6,(e,r,m)
    return dict(source=src,trait=NAMES[h],split=j,scenario=sc,draw=d,components=k,max_abs_prediction_error=e,
                max_relative_PRESS_error=r,relative_MSE_error=m,n_predictions=len(pred))

def dependence():
    bl=np.load(DATA/'block_codes.npy')
    idx=np.argsort(bl)
    a=idx[1:];b=idx[:-1]
    same=bl[a]==bl[b]
    rows=[]
    for h,t in enumerate(T):
        original=None
        for sc in SC:
            z=np.load(DATA/f'five_{sc}_{h}.npy')
            avg=z.mean(1)
            if sc=='S1':original=np.sort(z,axis=1)
            if sc=='S2':
                np.testing.assert_array_equal(np.sort(z,axis=1),original)
            z-=avg[:,None]
            z/=np.linalg.norm(z,axis=1)[:,None]
            r=(z[a]*z[b]).sum(1)
            rows.append(dict(trait=NAMES[h],scenario=sc,n_blocks=len(np.unique(bl)),within_mean=r[same].mean(),
                         across_mean=r[~same].mean(),within_min=r[same].min(),within_max=r[same].max()))
    out=pd.DataFrame(rows)
    out.to_csv(QC/'block_diagnostics.csv',index=False)
    print(out.groupby('scenario')[['within_mean','across_mean']].mean())
if __name__=='__main__':
    tests=[('Planet',2,0,'S1',1),('Planet',1,1,'S2',241),('Planet',4,2,'S3',487),
           ('DSSFNET',4,2,'S1',499),('CONSSFCNN',1,0,'S2',487),('MSAHFNET',7,4,'S3',500),
           ('EMIT',2,3,'S1',217),('EMIT',9,1,'S2',432),('EMIT',3,2,'S3',34),
           ('TFNET',5,3,'S1',83),('SSRNET',6,4,'S2',147),('MSHFNET',10,1,'S3',250)]
    out=pd.DataFrame(Parallel(n_jobs=4)(delayed(check)(*args) for args in tests))
    out.to_csv(QC/'direct_checks.csv',index=False)
    print(out.to_string(index=False),flush=True)
    dependence()
