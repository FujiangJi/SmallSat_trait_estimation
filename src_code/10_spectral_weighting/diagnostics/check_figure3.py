"""Compare the original Fig. 3 script's shaded intervals with the nominal trained weights."""
from audit_predictions import *
def merge(xs,gap=0):
    z=[]
    for a,b in sorted(xs):
        if z and a-z[-1][1]<=gap:z[-1]=(z[-1][0],max(b,z[-1][1]))
        else:z.append((a,b))
    return z
def original(waves,mcoef):
    # Check the display order and spectral windows for Fig. 3.
    top=np.argsort(abs(mcoef))[-10:][::-1]
    xx=[(int(np.floor((x-20)/10)*10),int(np.ceil((x+20)/10)*10)) for x in np.array([round(float(i),2) for i in waves])[top]]
    xx=merge(xx)
    for lo,hi in [(1320,1440),(1770,2040)]:
        z=[]
        for a,b in xx:
            if b<=lo or a>=hi:z.append((a,b))
            else:
                if a<lo:z.append((a,lo))
                if b>hi:z.append((hi,b))
        xx=z
    return [(a,b) for a,b in merge(xx,20) if b-a>=30]
def ranges(x):
    return ', '.join(str(a) if a==b else f'{a}–{b}' for a,b in x)
def main():
    rows=[]; cfg=[]
    for d in [base,old]+[guid/safe(t) for t in traits]:
        c=load(d/'run_config.json')
        assert [c[key] for key in ['n_points','n_splits','test_size','max_components','cv_folds','n_iter','bands_hyperspectral']]==[19152,5,.2,30,5,20,160]
        assert c['bad_windows_nm']==[[1320,1440],[1770,2040]]
    for raw,t in traits.items():
        p=next((project/'0_shift_hr_traits_paras'/'SHIFT_PLSR_raw_coef').glob(f'PLSR_raw_coef_{raw}_[[]*.json'))
        j=load(p)
        a=original(j['wavelengths'],np.mean(j['model']['coefficients'],axis=0))
        before={int(x) for x in band if any(l<=x<=u for l,u in a)}
        model=tag(raw,10,20,3,0)
        meta=load(fusion/'2_saved_models'/model/(model+'_band_weights.json'))
        after=set(meta['window_bands_nm'])
        centers=meta['per_trait'][raw]['top_bands_nm']
        rows.append(dict(trait=t,original_script_nm=ranges(a),as_trained_nm=ranges(merge([(x,x) for x in after],10)),n_original_on_grid=len(before),n_as_trained=len(after),n_shared=len(before&after),n_old_only=len(before-after),n_new_only=len(after-before),Jaccard=len(before&after)/len(before|after)))
        for x in band:
            cfg.append(dict(trait=t,wavelength_nm=x,old_shading=int(x in before),is_center=int(x in centers),is_weighted=int(x in after),weight_ratio=3 if x in after else 1,used_in_PLSR=int(x in pls)))
    d=pd.DataFrame(rows);d.to_csv(out/'figure3_windows.csv',index=False)
    pd.DataFrame(cfg).to_csv(out/'figure3_bands.csv',index=False)
    print('Different display vs weights',sum(d.Jaccard<1),'of 13')
    print(d[['trait','n_original_on_grid','n_as_trained','n_shared','Jaccard']].round(3).to_string(index=False))
    print(d.iloc[0,:3])
if __name__=='__main__':main()
