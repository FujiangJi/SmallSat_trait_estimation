"""Verify rankings, sign maps and denominators using the unrounded results."""
from summaries import *
def run():
    allmetrics=pd.read_csv(OUT/'overall.csv')
    selected=allmetrics.loc[(allmetrics.metric=='relative_RMSE_reduction') &
        (((allmetrics.baseline=='PlanetScope')&(allmetrics.products=='All nine')) |
         ((allmetrics.baseline=='EMIT')&(allmetrics.products=='ConSSFCNN')))].copy()
    columns=['products','baseline','grid','scenario','PLSR','pairs','median','median_lo','median_hi',
             'n_positive','positive_draws','draws','pairs_always_positive']
    assert len(selected)==24
    selected[columns].to_csv(OUT/'benchmark_summary.csv',index=False)
    zero=[];lead=[];assoc=[]
    pts=pd.read_csv(OUT/'point_metrics.csv')
    areas=pd.read_csv(OUT/'within_cell.csv')
    original_cases=pd.read_csv(MPT/'locations.csv')
    for h,label in enumerate(L):
        vals,_,_,_,_=read(h)
        ref=next(p for p in parts(h) if '0-1-7' in p.name)
        with np.load(ref) as f:
            for sc,m in zip(SC,f['diagnostic']):
                zero.append(dict(trait=label,scenario=sc,diagnostic_draw_values=int(m[0]),
                    mean_shift=m[1]/m[0],target_rms=np.sqrt(m[3]/m[0]),simulated_rms=np.sqrt(m[2]/m[0]),
                    ratio=np.sqrt(m[2]/m[3]),rounded_to_zero=int(m[4]),pct_rounded_to_zero=100*m[4]/m[0]))
        by={s:metrics(z,60) for s,z in vals.items()}
        rb=np.stack([by[j]['R2'] for j in range(11)])
        eb=np.stack([by[j]['RMSE'] for j in range(11)])
        for sc,mode,k,sl in groups():
            dx=np.sort(rb[:,k,sl],axis=0)
            de=np.sort(eb[:,k,sl],axis=0)
            a=dx[-1]-dx[-2];b=de[1]-de[0]
            assert min(a)>0 and min(b)>0
            disagree=(np.argmax(rb[:,k,sl],axis=0)!=np.argmin(eb[:,k,sl],axis=0))
            lead.append(dict(trait=label,scenario=sc,PLSR=mode,draws=len(a),minimum_R2_gap=min(a),
                    minimum_RMSE_gap=min(b),different_leaders=int(disagree.sum())))
        with rio.open(HERE/f'maps/{label}_spatial_60m.tif') as ds:
            assert ds.count==22 and ds.crs.to_epsg()==32611
            cols=[ds.index(row.X,row.Y) for row in original_cases.itertuples()]
            a=ds.read(3)
            b=areas[(areas.trait==label)&(areas.source=='ConSSFCNN')&(areas.scenario=='Original')].iloc[0]
            assert (a<0).sum()==round(b.n_full*b.pct_negative/100)
            for j,sc in enumerate(SC):
                for mode,idx in [('Fixed',14+j),('Refitted',6+j*3)]:
                    data=ds.read(idx)
                    f=pts[(pts.trait==label)&(pts.scenario==sc)&(pts.PLSR==mode)].sort_values('point')
                    counts=np.rint(np.asarray([data[xy] for xy in cols])*D).astype(int)
                    np.testing.assert_array_equal(counts,f.negative_draws)
                    assoc.append(dict(trait=label,scenario=sc,PLSR=mode,raster_band=idx,
                         maximum_count_difference=max(abs(f.negative_draws.to_numpy()-counts))))
    a=pd.DataFrame(zero)
    a.to_csv(QC/'spread.csv',index=False)
    print('Diagnostics',a.groupby('scenario')[['ratio','pct_rounded_to_zero']].agg(['min','max']))
    pd.DataFrame(lead).to_csv(QC/'leader_margin.csv',index=False)
    print('Smallest lead for R2 or RMSE',pd.DataFrame(lead)[['minimum_R2_gap','minimum_RMSE_gap']].min().values)
    pd.DataFrame(assoc).to_csv(QC/'raster_points.csv',index=False)
    print('Confirmed counts at 5 points in 78 sign layers.')
if __name__=='__main__':run()
