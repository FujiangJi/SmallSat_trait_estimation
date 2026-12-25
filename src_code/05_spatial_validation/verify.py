"""Cross-check selected fits with direct (uncompressed) PLSR and saved per-split values."""
from spatial_fit import P,R,FITS,engine,S,T,DISPLAY,LABEL,np,pd,table
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import train_test_split
from importlib.metadata import version
import sys
def check():
    t=table()
    checks=[]
    for tag,k,s,tr in [('spatial_main',0,'Planet','LMA'),('spatial_main',1,'CONSSFCNN','LMA'),
                       ('spatial_main',2,'EMIT','LMA'),('spatial_main',3,'MSAHFNET','LWC'),
                       ('spatial_main',4,'DSSFNET','nitrogen'),('transfer_main',0,'MSHFNET','chl_area')]:
        with np.load(FITS/f'{tag}_{s}_{k}.npz') as z:
            train,test=z['train'],z['test']
            X=t[engine.m.refl_columns(s)].to_numpy()
            y=t[engine.m.ref_column(s,tr)].to_numpy()
            j=T.index(tr)
            np.testing.assert_allclose(y[test],z['truth'][:,j],atol=0,rtol=0)
            n,press=engine.m.select_components(X[train],y[train],k)
            assert n==z['selected'][0,j]
            press_err=max(abs(press.cv_press.to_numpy()/z['press'][j]-1))
            assert press_err<1.e-5
            pred=[]
            for it in range(20):
                u=train_test_split(train,test_size=.3,random_state=it)[0]
                fit=PLSRegression(n_components=n,scale=True).fit(X[u],y[u])
                pred.append(fit.predict(X[test]).ravel())
            err=max(abs(np.mean(pred,0)-z['pred'][0,:,j]))
            assert err<1.e-5
            checks.append((tag,k,LABEL[S.index(s)],DISPLAY[j],n,press_err,err))
    df=pd.DataFrame(checks,columns=['design','fold','product','trait','ncomp','max_relative_press_error','max_prediction_error'])
    print(df.to_string(index=False))
    df.to_csv(P/'direct_checks.csv',index=False)
    # Compute the pooled 9 x 13 result from the raw prediction archives without the scoring routine.
    for name in ['spatial_main','spatial_no_trim','matched_random']:
        sums=[]
        for s in S[1:]:
            parts=[]
            for k in range(5):
                with np.load(FITS/f'{name}_{s}_{k}.npz') as z:
                    parts.append(((z['pred'][0]-z['truth'])**2).sum(axis=0))
            sums.append(np.sum(parts,axis=0))
        gain=100*(1-np.sqrt(np.stack(sums[1:])/sums[0]))
        pairs=pd.read_csv(P/'by_pair.csv')
        v=pairs.loc[pairs.analysis==name,'reduction_pct'].to_numpy().reshape(13,9).T
        np.testing.assert_allclose(gain,v,rtol=1.e-8,atol=1.e-8)
        print('pooled',name,int((gain>0).sum()),np.median(gain))
    # Reaggregate the original 5 m holdout predictions directly, independently of the cached errors.
    q=pd.read_csv(P/'locations.csv',index_col='point_id')
    for key,mask in [('random_strict',q.strict),('random_all',q.main)]:
        mean=[]
        for s in S[1:]:
            rr=[]
            for k in range(5):
                with np.load(R/f'8_protocol_check/fits/clean_{s}_{k}.npz') as z:
                    rr.append(np.sqrt(np.mean((z['pred'][0]-z['truth'])[mask.loc[z['test']].values]**2,axis=0)))
            mean.append(np.mean(rr,axis=0))
        gain=100*(1-np.stack(mean[1:])/mean[0])
        v=pairs.loc[pairs.analysis==key,'reduction_pct'].to_numpy().reshape(13,9).T
        np.testing.assert_allclose(gain,v,rtol=1.e-6,atol=1.e-6)
        print('held-out',key,int((gain>0).sum()),np.median(gain))
    with (P/'versions.txt').open('w') as f:
        print('Python',sys.version,file=f)
        for pkg in ['scikit-learn','numpy','scipy','pandas','geopandas','rasterio','shapely','joblib','openpyxl']:
            print(pkg,version(pkg),file=f)
if __name__=='__main__': check()
