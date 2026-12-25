"""Build the portable plotting tables from the checked mixed-pixel analysis outputs."""
import study_paths as study
from pathlib import Path
import pandas as pd
import numpy as np
import json
here=study.output_dir('13_sparse_vegetation/part2')
inputs=here.parent/'part1'/'inputs'
res=here.parent/'part1'/'results'
out=here/'source_data'
out.mkdir(exist_ok=True)
qa=here/'qa'
qa.mkdir(exist_ok=True)
assert json.loads((here.parent/'part1/qa/verification.json').read_text())['status']=='passed'
labels=['Chl a+b','LWC','LDMC','LMA','Lignin','Cellulose','Hemicellulose','Carbon','Nitrogen','Phenolics','Phosphorus','Potassium','Sulfur']
names=['EMIT','PlanetScope','DSSFNet','MSHFNet','MSAHFNet','SSFCNN','TFNet','ConSSFCNN','ResTFNet','MSDCNN','SSRNet']
raw=['chl_area','LWC_area','LWC','LMA','lignin','cellulose','hemicellulose','%C','nitrogen','phenolics_mg_g','phosphorus','potassium','sulfur']
arch=['EMIT','Planet','DSSFNET','MSHFNET','MSAHFNET','SSFCNN','TFNET','CONSSFCNN','RESTFNET','MSDCNN','SSRNET']
units=['μg cm⁻²','mol m⁻²','% FW','g m⁻²']+['mg g⁻¹']*3+['% DM']+['mg g⁻¹']*5
# LWC_area and LWC have already been converted to LWC per area and LDMC respectively.
def relabel(d):
    r=d.copy()
    if 'source' in r:
        r['source']=r['source'].map(dict(zip(arch,names)))
    r['trait']=r.trait.map(dict(zip(raw,labels)))
    assert r.notna().all().all()
    r.insert(r.columns.get_loc('trait')+1,'unit',r.trait.map(dict(zip(labels,units))))
    return r
m=relabel(pd.read_csv(res/'metrics_5split.csv'))
p=relabel(pd.read_csv(res/'paired_vs_planetscope.csv'))
pred=relabel(pd.read_csv(res/'validation_predictions.csv.gz'))
assert len(m)==143 and len(p)==117 and len(pred)==52910
assert pred.groupby(['trait','source','split']).size().eq(74).all()
assert pred.groupby(['split','emit_cell','trait']).size().eq(11).all()
assert pred.groupby(['split','emit_cell','trait','resolution_m']).reference.nunique().eq(1).all()
assert (pred.estimate<0).sum()==1
assert pred.emit_cell.nunique()==241 and pred.groupby(['source','trait']).size().eq(370).all()
# Image-to-cell index derived from the same geographic pairing at both scales.
sites=pd.read_csv(inputs/'paired_sites_367.csv')
assert len(sites)==sites.emit_cell.nunique()==367
codes=dict(zip(sites.emit_cell,range(1,368)))
pred['pair_id']=pred.emit_cell.map(codes)
pred=pred.drop(columns=['emit_cell'])
assert pred.pair_id.notna().all()
per=[]
for (s,t,k),v in pred.groupby(['source','trait','split']):
    x,y=v.estimate.to_numpy(),v.reference.to_numpy()
    rmse=np.sqrt(np.mean((x-y)**2))
    per.append([s,t,k,np.corrcoef(x,y)[0,1]**2,rmse,100*rmse/np.ptp(y)])
per=pd.DataFrame(per,columns=['source','trait','split','R2','RMSE','NRMSE_pct'])
aver=per.groupby(['source','trait']).mean().drop(columns='split')
idx=m.set_index(['source','trait'])
for tag in ['R2','RMSE','NRMSE_pct']:
    np.testing.assert_allclose(aver[tag],idx.loc[aver.index,'mean_'+tag],rtol=1e-9,atol=1e-9)
rc=aver.RMSE.unstack().loc[names[1:],labels]
delta=100*(1-rc.loc[names[2:]]/rc.loc['PlanetScope'])
np.testing.assert_allclose(delta,p.pivot(index='source',columns='trait',values='reduction_pct').loc[names[2:],labels],atol=1e-9)
assert int((delta.values>0).sum())==106
m.to_csv(out/'validation_means.csv',index=False)
p.to_csv(out/'rmse_reduction_5m.csv',index=False)
pred.to_csv(out/'split_predictions.csv.gz',index=False,compression={'method':'gzip','mtime':0})
per.to_csv(out/'split_metrics.csv',index=False)
q=np.load(inputs/'reference_support.npz')
assert np.array_equal(q['ids'],sites.emit_cell) and q['ndvi'].shape==(367,144)
vals=q['ndvi']
i=q['selected']
sel=vals[np.arange(367),i]
md=np.median(vals,axis=1)
di=sel-md
np.testing.assert_allclose(sel,sites.ndvi_selected)
np.testing.assert_allclose(md,sites.ndvi_cell_median)
assert (di>0).sum()==314 and (di<0).sum()==53
examples=[]
for label,test in [('a',di>0),('b',di<0)]:
    s=np.flatnonzero(test)
    # Lower middle observed difference in an even-sized group. No manual choice.
    ind=s[np.argsort(di[s],kind='stable')[(len(s)-1)//2]]
    examples.append(dict(panel=label,pair_id=ind+1,selected_index=i[ind],ndvi_selected=sel[ind],median=md[ind],difference=di[ind]))
ex=pd.DataFrame(examples)
ex.to_csv(out/'ndvi_examples.csv',index=False)
pd.DataFrame(dict(pair_id=np.arange(367)+1,selected_index=i,ndvi_selected=sel,ndvi_median=md,paired_difference=di)).to_csv(out/'ndvi_points.csv',index=False)
pd.DataFrame(vals,columns=[f'r{a+1:02}c{b+1:02}' for a in range(12) for b in range(12)],index=range(1,368)).rename_axis('pair_id').to_csv(out/'ndvi_grids.csv')
print('Verified 715 split-level metrics, 143 R², 143 NRMSE and 117 relative reductions. All 52,910 estimates retained.')
print(ex.to_string(index=False))
