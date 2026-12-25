"""Build Tables S2 and S5 from the study records.
The archived source identifiers S3 and S4 are mapped to S2 and S5 by collect_tables.py.
"""
import study_paths as study
from pathlib import Path
import os
for env in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[env]="1"
import importlib.util
import sys
import json
import numpy as np
import pandas as pd
import rasterio

base=study.output_dir('7_temporal_revision')
root=base.parent
T=base/"tables"
target=T/"Tables_S3_S4/source_data"
target.mkdir(parents=True,exist_ok=True)
Q=base/"qa/Tables_S3_S4"
Q.mkdir(parents=True,exist_ok=True)
F1=base/"figures/Fig_S1/source_data"
F4=base/"figures/Fig_4/source_data"
F17=base/"figures/Fig_S17/source_data"
Y=root/"1_Temporal_mismatch"
annual=Y/"2_year_comparison"
def read(path):
    return pd.read_csv(path,float_precision="round_trip")
def match(a,b,atol=5e-10):
    np.testing.assert_allclose(a,b,atol=atol,rtol=1e-10)
def save(code,df):
    assert len(df)>0 and not df.columns.duplicated().any()
    assert not np.isinf(df.select_dtypes(include="number").to_numpy()).any()
    df.to_csv(target/(code+".csv"),index=False)
    print(code,df.shape,flush=True)

# Table S3a: recompute the pixelwise metric on one common mask for all flights.
def dates():
    keys=["NDVI","NDMI","DMCI"]
    date23="2023-04-22"
    metas=read(F1/"candidate_dates.csv").sort_values("shift_date").reset_index(drop=True)
    dm=read(annual/"date_means.csv")
    assert len(metas)==metas.shift_date.nunique()==13 and (metas.hls23==date23).all()
    scales=dm.loc[dm.doy.between(60,151),[k+"_sd" for k in keys]].median().to_numpy()
    match(scales,metas.iloc[0,-3:].to_numpy(dtype=float))
    ok=dm.loc[dm.good].dropna(subset=[k+"_mean" for k in keys])
    assert ok.groupby("year").size().tolist()==[54,34]
    imgs={}
    geometry=None
    for day,d in list(zip(metas.shift_date,metas.hls22))+[(date23,date23)]:
        cand=ok.assign(offset=(pd.to_datetime(ok.date)-pd.Timestamp(day)).dt.days.abs())
        best=cand.sort_values(["offset","aoi_valid_frac","date"],ascending=[True,False,True]).iloc[0]
        assert best.date==d and best.offset<=2
        with rasterio.open(Y/"HLS_timeseries/indices"/("HLS_indices_"+d+".tif")) as src:
            assert [src.descriptions[k-1] for k in [1,4,6]]==keys
            geom=(src.shape,src.transform,src.crs)
            if geometry is None: geometry=geom
            assert geometry==geom
            imgs[d]=src.read([1,4,6]).reshape(3,-1)
    assert len(imgs)==14
    common=np.logical_and.reduce([np.isfinite(a).all(axis=0) for a in imgs.values()])
    assert common.sum()==120288
    orig=read(T/"date_pixels.csv").query("support=='fixed_EMIT'").set_index("shift_date")
    rows=[]
    for r in metas.itertuples():
        doy_diff=abs(pd.Timestamp(r.shift_date).dayofyear-pd.Timestamp(date23).dayofyear)
        offset=(pd.Timestamp(r.hls22)-pd.Timestamp(r.shift_date)).days
        diff=imgs[date23][:,common].astype(float)-imgs[r.hls22][:,common].astype(float)
        comp=np.abs(diff).mean(axis=1)/scales
        match(comp.mean(),r.D)
        match(comp.mean(),orig.at[r.shift_date,"D_pixel"])
        rows.append([r.shift_date,r.hls22,doy_diff,offset,*comp,comp.mean(),int(common.sum())])
    a=pd.DataFrame(rows,columns=["flight","hls","doy_gap","offset","ndvi","ndmi","swir","D","pixels"])
    a["rank"]=a.D.rank(method="min").astype(int)
    assert a["rank"].tolist()==metas["rank"].tolist()
    assert a.loc[a.D.idxmin(),"flight"]=="2022-03-16"
    assert a.loc[a.doy_gap.idxmin(),"flight"]=="2022-04-20"
    save("S3a",a)
    # S3b uses only the two April HLS dates, with all common valid pixels.
    two=["2022-04-19",date23]
    assert a.loc[a.flight=="2022-04-20","hls"].item()==two[0]
    valid=np.logical_and.reduce([np.isfinite(imgs[d]).all(axis=0) for d in two])
    assert valid.sum()==257674
    x,y=[imgs[d][:,valid].astype(float) for d in two]
    fig=read(F1/"april_summary.csv").set_index("index")
    orig=read(annual/"pair_pixel_agreement.csv").set_index("index")
    rows=[]
    for k,xx,yy in zip(keys,x,y):
        signed=yy-xx
        slope,intercept=np.polyfit(xx,yy,1)
        numbers=[xx.mean(),yy.mean(),signed.mean(),np.sqrt(np.mean(signed**2)),np.corrcoef(xx,yy)[0,1]**2,slope,intercept]
        match(numbers,orig.loc[k,["mean_2022","mean_2023","bias_2023_minus_2022","rmsd","r2","slope_2023_on_2022","intercept"]].to_numpy(float),atol=1e-6)
        positive=int((signed>0).sum())
        if k in fig.index:
            match([signed.mean(),positive],[fig.at[k,"mean"],fig.at[k,"positive"]])
        scale=(xx.std()+yy.std())/2
        rows.append(["SWIR contrast" if k=="DMCI" else k,len(signed),*numbers,positive,100*positive/len(signed),scale])
    b=pd.DataFrame(rows,columns=["index","pixels","mean22","mean23","mean_delta","rmsd","r2","slope","intercept","positive","positive_pct","april_sd"])
    save("S3b",b)
    # S3c: LOESS predictions at the target days, independent of nearest HLS observation dates.
    sys.dont_write_bytecode=True
    mod=importlib.util.spec_from_file_location("hls_annual",study.TEMPORAL/"2_hls_year_comparison.py")
    hls=importlib.util.module_from_spec(mod)
    mod.loader.exec_module(hls)
    ref=read(T/"date_curves.csv").query("proxy=='HLS' and emit_date=='2023-04-22'").set_index("shift_date").loc[a.flight]
    c=[]
    for span in [.25,.35,.45]:
        pred={}
        for year in (2022,2023):
            for k in keys:
                data=ok[ok.year==year]
                pred[year,k]=hls.loess(data.doy,data[k+"_mean"],data[k+"_fixed_valid"],hls.DOY_GRID,span=span)
        at=lambda d: np.array([pred[pd.Timestamp(d).year,k][pd.Timestamp(d).dayofyear-1] for k in keys])
        regional=np.array([at(date23)-at(d) for d in a.flight])
        means=(abs(regional)/scales).mean(axis=1)
        ranks=pd.Series(means).rank(method="min").astype(int)
        key="D3" if span==.35 else "D3_span"+str(round(100*span))
        match(means,ref[key].to_numpy(),atol=2e-7)
        assert ranks.tolist()==ref[key+"_rank13"].tolist()
        for i,day in enumerate(a.flight):
            c.append([span,day,*regional[i],means[i],ranks.iloc[i]])
    c=pd.DataFrame(c,columns=["span","flight","ndvi_delta","ndmi_delta","swir_delta","difference","rank"])
    assert c.query("span==0.35 and rank==1").flight.item()=="2022-02-28"
    save("S3c",c)
    save("scales",pd.DataFrame(dict(index=b["index"],spring_sd=scales,april_sd=b.april_sd)))
    print("Matched 13 dates, 3 April indices and 39 regional comparisons.",flush=True)


# S4: all differences use the same five split IDs within a calibration protocol.
def sample_data():
    use=["point_id","x","y","keep_main","veg60_ok","hls_mean_abs_z","s2_mean_abs_z","in_fusion_train_area",
         "hls_NDVI_z","hls_NDMI_z","hls_DMCI_z"]
    d=pd.read_csv(root/"4_sample_table_clean/sample_table.csv",usecols=use)
    tab=d.query("keep_main==1 and veg60_ok==1").set_index("point_id").sort_index()
    assert len(d)==21209 and len(tab)==19152 and tab.index.is_unique and not tab.duplicated(["x","y"]).any()
    z=tab[use[-3:]].abs()
    C=tab.hls_mean_abs_z
    match(C,z.mean(axis=1,skipna=False),2e-6)
    assert C.notna().sum()==14415 and (z.notna().all(axis=1)==C.notna()).all()
    s2=tab.s2_mean_abs_z
    masks=dict(full=tab.x.notna(),scored=C.notna(),unscored=C.isna(),C050=C<.5,mid=C.between(.5,1,inclusive="left"),high=C>=1,
               outside_low=(C<.5)&tab.in_fusion_train_area.eq(0),C025=C<.25,C075=C<.75,C100=C<1,
               onlyNDVI=z.iloc[:,0]<.5,noNDVI=z.iloc[:,1:].mean(axis=1,skipna=False)<.5,
               all3low=z.lt(.5).all(axis=1),bothlow=(C<.5)&(s2<.5))
    prev=read(T/"sample_accounting.csv").set_index("group")
    checks=index_checks()
    order=["scored","onlyNDVI","noNDVI","C050","mid","high","all3low","bothlow"]
    g,h=[],[]
    for k,m in masks.items():
        n=int(m.sum())
        n2=int((m&s2.notna()).sum())
        inside=int(tab.loc[m,"in_fusion_train_area"].sum())
        match([n,n2,inside/n],prev.loc[k,["n_sites","n_s2","fraction_inside"]].values)
        g.append([k,n,int(C[m].count()),n2,inside,n-inside,100*inside/n,C[m].mean()])
        if k not in ["full","unscored"]:
            counts=z.loc[m].ge(.5).sum().tolist()
            if k in order: match([n,*counts],checks.iloc[order.index(k),1:5].to_numpy(float))
            h.append([k,n,*counts,*[100*v/n for v in counts]])
    save("S4g",pd.DataFrame(g,columns=["group","n","scored","sentinel","inside","outside","inside_pct","mean_C"]))
    save("S4h",pd.DataFrame(h,columns=["group","n","ndvi","ndmi","swir","ndvi_pct","ndmi_pct","swir_pct"]))
    masks["control"]=masks["refit"]=masks["C050"]
    return tab,masks

def errors(tab,masks,sources):
    folders={"full":root/"5_random_modeling_clean/splits","control":base/"matched_control","refit":root/"5_random_modeling_clean_stable/splits"}
    all_splits={}
    for name,folder in folders.items():
        series=[]
        for j in range(5):
            part=read(folder/f"split{j}_ids.csv").rename(columns={"role":"set"})
            assert part.point_id.is_unique and part.point_id.isin(tab.index).all()
            val=np.sort(part.loc[part.set.eq("val"),"point_id"].values)
            cal=part.loc[part.set.eq("cal"),"point_id"]
            assert (len(cal),len(val))==((15321,3831) if name=="full" else (5475,1369))
            if name!="full":
                assert masks["C050"].loc[val].all()
                assert masks["scored" if name=="control" else "C050"].loc[cal].all()
            with np.load(base/f"cache/{name}{j}.npz") as p:
                np.testing.assert_array_equal(val,p["ids"])
                # Only PlanetScope and the nine standard fusion products use the 5 m comparison.
                se=p["err2"][:,[list(p["sources"]).index(s) for s in sources],:]
                assert se.shape==(len(val),10,13) and np.isfinite(se).all()
            series.append((val,se))
        all_splits[name]=series
    for v,w in zip(all_splits["control"],all_splits["refit"]): np.testing.assert_array_equal(v[0],w[0])
    return all_splits

def resample(tab,items,km):
    # As in 04_blocks.py, give each block the same draw weight in every split and comparison.
    ids=np.unique(np.concatenate([x for x,_ in items]))
    xy=tab.loc[ids,["x","y"]].to_numpy()
    grid,which=np.unique(np.floor(xy/(1000*km)),axis=0,return_inverse=True)
    nb=len(grid)
    ix=pd.Series(which.ravel(),index=ids)
    rng=np.random.default_rng(86010+km)
    weights=np.vstack([np.ones(nb),rng.multinomial(nb,np.full(nb,1/nb),size=1000)])
    avg=np.zeros((1001,10,13))
    for v,sq in items:
        block=ix.loc[v].to_numpy()
        sums=np.zeros((nb,130))
        np.add.at(sums,block,sq.reshape(len(v),-1))
        counts=weights@np.bincount(block,minlength=nb)
        assert (counts>0).all()
        avg+=np.sqrt((weights@sums)/counts[:,None]).reshape(avg.shape)/len(items)
    assert (avg[:,0,:]>0).all()
    red=100*(1-avg[:,1:]/avg[:,:1])
    med=np.median(red,axis=(1,2))
    return med[0],*np.percentile(med[1:],[2.5,97.5]),len(ids),nb,red

def traits():
    tab,masks=sample_data()
    cfg=json.loads((root/"5_random_modeling_clean/run_config.json").read_text())
    sources=["Planet"]+cfg["sources"][3:12]
    ts=cfg["traits"]
    fig4=read(F4/"validation_means.csv")
    labels=fig4.set_index("trait").trait_label.to_dict()
    units={i:r.strip("()") for i,r in fig4.set_index("trait").unit.to_dict().items()}
    products=fig4.set_index("source").model.to_dict()
    assert products.keys()==set(["EMIT"]+sources) and set(ts)==labels.keys()
    assert labels["LWC"]=="LDMC" and labels["LWC_area"]=="LWC"
    groups=["full","C050","mid","high","outside_low","control","refit"]
    criteria=["C025","C050","C075","C100","onlyNDVI","noNDVI","all3low","bothlow"]
    order=list(dict.fromkeys(groups+criteria))
    cache=errors(tab,masks,sources)
    m=read(T/"metrics_splits.csv")
    m=m.loc[m.group.isin(order)&m.source.isin(["EMIT"]+sources)].copy()
    # Both prediction and target for fresh-mass water (%) change sign plus a constant
    # when expressed as LDMC. The only signed quantity below is mean prediction bias.
    m.loc[m.trait=="LWC","bias"]*=-1
    dim=["group","source","trait"]
    assert not m.duplicated(dim+["split"]).any() and m.groupby(dim).size().eq(5).all()
    val=m.groupby(dim).agg(r2=("r2","mean"),rmse=("RMSE","mean"),sd_r2=("r2","std"),sd_rmse=("RMSE","std"),
                           bias=("bias","mean"),n0=("n","min"),n1=("n","max"))
    v=val.loc["full"].loc[fig4.set_index(dim[1:]).index]
    match(v[["r2","rmse"]],fig4[["r2","RMSE"]])
    seen=read(F17/"r2_pairs.csv").set_index(["source","trait"])
    for k,l in [("C050","r2_low"),("high","r2_high")]:
        match(val.loc[k].loc[seen.index,"r2"],seen[l])
    assert (seen.r2_high<seen.r2_low).groupby(seen["product"]).sum().to_dict()=={"EMIT":12,"Fused HR-HSI":109,"PlanetScope":13}
    ref=read(F17/"rmse_groups.csv").set_index("group")
    by_pair=read(F17/"rmse_by_model_trait.csv").set_index(dim)
    by_trait=read(F17/"rmse_traits.csv").set_index(["group","trait"])
    intervals=read(T/"blocks.csv").query("baseline=='Planet'").set_index(["group","block_km"])
    index=pd.MultiIndex.from_product([sources,ts],names=dim[1:])
    results=[]; detailed=[]; bytr=[]; selection=[]
    for k in order:
        strategy=k if k in ["control","refit"] else "full"
        items=[]
        for j,(ids,sq) in enumerate(cache[strategy]):
            take=masks[k].loc[ids].to_numpy()
            items.append((ids[take],sq[take]))
            sub=m[(m.group==k)&(m.split==j)].set_index(dim[1:]).loc[index]
            assert sub.n.eq(take.sum()).all()
            match(np.sqrt(sq[take].mean(axis=0)),sub.RMSE.to_numpy().reshape(10,13))
        r=val.loc[k].loc[index]
        rms=r.rmse.to_numpy().reshape(10,13)
        rr=r.r2.to_numpy().reshape(10,13)
        red=100*(1-rms[1:]/rms[:1])
        match(red,by_pair.loc[k].loc[index[13:],"reduction_pct"].to_numpy().reshape(9,13))
        point,lo,hi,n,nb,r1=resample(tab,items,1)
        point2,lo2,hi2,n2,nb2,r2=resample(tab,items,2)
        match(red,r1[0]);match(red,r2[0])
        assert n==n2
        sizes=[len(ids) for ids,_ in items]
        match([point,lo,hi,n,nb,min(sizes),max(sizes)],
              ref.loc[k,["reduction_pct","lower","upper","unique_test_sites","occupied_blocks","n_min","n_max"]].to_numpy(float))
        for km,z in [(1,[point,lo,hi,n,nb]),(2,[point2,lo2,hi2,n,nb2])]:
            if (k,km) in intervals.index:
                match(z,intervals.loc[(k,km),["reduction_pct","lower","upper","unique_test_sites","occupied_blocks"]].to_numpy(float))
        results.append([k,15321 if strategy=="full" else 5475,int(masks[k].sum()),*sizes,min(sizes),max(sizes),n,
                        nb,nb2,int((red>0).sum()),int((rr[1:]>rr[:1]).sum()),point,lo,hi,lo2,hi2])
        for a,tr in enumerate(ts):
            vals=np.median(r1[:,:,a],axis=1)
            b=[vals[0],*np.percentile(vals[1:],[2.5,97.5])]
            if k in ["full","C050"]:
                match(b,by_trait.loc[(k,tr),["reduction_pct","lower","upper"]].to_numpy(float))
            bytr.append([k,labels[tr],int((red[:,a]>0).sum()),*b])
            for i,src in enumerate(sources[1:]):
                detailed.append([k,products[src],labels[tr],units[tr],rms[0,a],rms[i+1,a],red[i,a],rr[0,a],rr[i+1,a]])
    res=pd.DataFrame(results,columns=["group","ncal","eligible","s1","s2","s3","s4","s5","vmin","vmax","unique","blocks1","blocks2",
                                      "lower_rmse","higher_r2","median","lo1","hi1","lo2","hi2"]).set_index("group")
    save("S4a",res.loc[groups].reset_index())
    save("S4b",res.loc[criteria].reset_index())
    save("S4c",pd.DataFrame(bytr,columns=["group","trait","lower_rmse","median","lo1","hi1"]))
    save("S4d",pd.DataFrame(detailed,columns=["group","model","trait","unit","rmse_ps","rmse_f","reduction","r2_ps","r2_f"]))
    rows=[]
    for src in ["EMIT"]+sources:
        for tr in ts:
            r=val.loc[(slice(None),src,tr),:].droplevel(["source","trait"])
            row=[products[src],labels[tr],60 if src=="EMIT" else 5]
            for k in ["full","C050","mid","high"]:
                row.append(r.loc[k,"r2"])
            row+=[r.at["high","r2"]-r.at["C050","r2"],units[tr]]
            row+=[r.loc[k,"rmse"] for k in ["full","C050","mid","high"]]
            rows.append(row)
            if src!="EMIT":
                x,y=r.loc["control"],r.loc["refit"]
                selection.append([products[src],labels[tr],units[tr],x.rmse,y.rmse,100*(1-y.rmse/x.rmse),x.r2,y.r2,y.r2-x.r2])
    save("S4e",pd.DataFrame(rows,columns=["model","trait","resolution","r2_all","r2_low","r2_mid","r2_high","change","unit","rmse_all","rmse_low","rmse_mid","rmse_high"]))
    save("S4f",pd.DataFrame(selection,columns=["model","trait","unit","mixed","low","reduction","r2_mixed","r2_low","change"]))
    assert len(rows)==143 and len(selection)==130 and len(detailed)==1638
    print("Verified 1,638 five-split comparisons and 143 paired R² values. Blocks checked at 1 and 2 km.")
    print(res[["lower_rmse","median","lo1","hi1","lo2","hi2"]].round(4).to_string())

def index_checks():
    site=pd.read_csv(root/'4_sample_table_clean/sample_table.csv',usecols=lambda c:c in ['keep_main','veg60_ok'] or c.startswith(('s2_','hls_'))).query('keep_main==1 and veg60_ok==1')
    h=site.hls_mean_abs_z
    s=site.s2_mean_abs_z
    nd=site.hls_NDVI_z.abs()
    nm=site.hls_NDMI_z.abs()
    sw=site.hls_DMCI_z.abs()
    sc=[('HLS available',h.notna()),('NDVI only < 0.5',nd<.5),('No NDVI, mean < 0.5',(nm+sw)/2<.5),('Low change',h<.5),('Intermediate',(h>=.5)&(h<1)),('High change',h>=1),('All indices < 0.5',(nd<.5)&(nm<.5)&(sw<.5)),('HLS and S2 low',(h<.5)&(s<.5))]
    indexrows=[]
    for group,m in sc:
        rec={'Screen':group,'n':int(m.sum()),'NDVI ≥ 0.5 SD':int((m&(nd>=.5)).sum()),'NDMI ≥ 0.5 SD':int((m&(nm>=.5)).sum()),'SWIR contrast ≥ 0.5 SD':int((m&(sw>=.5)).sum()),'S2 available':int((m&s.notna()).sum())}
        for key in ['hls_NDVI_d','hls_NDMI_d','hls_DMCI_d','s2_NDRE_d']:
            rec['Median abs change '+key[:-2]]=site.loc[m,key].abs().median()
        indexrows.append(rec)
    extra=pd.DataFrame(indexrows)
    assert extra.iloc[1]['n']==7058 and extra.iloc[1]['NDMI ≥ 0.5 SD']==2186
    extra.to_csv(T/'index_checks.csv',index=False)
    return extra

if __name__=="__main__":
    dates()
    traits()
