"""Mimic the mean of 5 x 20 predictions in the full scene for every formal draw."""
from project import *
def weights(s):
    dest=PRE/f'weights{s}.npz'
    if dest.exists():return
    src=S[s]
    with np.load(apply.CACHE/f'{src}_weights.npz') as w:
        B0=w['slope'].T
        A0=w['intercept']
    co=np.zeros((1502,13,B0.shape[1]))
    a=np.zeros((1502,13))
    for j in range(5):
        with np.load(fi.FIT/f'{src}_{j}.npz') as z:
            assert z['n']==D and z['offset']==0
            co+=z['coefs'].reshape(co.shape)/5.
            a+=z['constant'].reshape(a.shape)/5.
    # Use the original archived mapping coefficients for BOTH controls.
    x=np.load(fi.CACHE/f'X_{src}.npy')
    diff=np.max(np.abs((x@co[0].T+a[0])-(x@B0.T+A0)))
    assert diff<1.e-5,(s,diff)
    co[:2]=B0;a[:2]=A0
    assert np.isfinite(co).all() and np.isfinite(a).all()
    tmp=dest.with_suffix('.tmp.npz')
    np.savez(tmp,co=co.transpose(1,2,0).copy(),a=a.T.copy(),baseline_check=diff)
    tmp.replace(dest)
    print(src,diff,flush=True)
if __name__=='__main__':
    for s in [0,1,7,2,3,4,5,6,8,9,10]:weights(s)
