"""The 140 nominal runs. The original 44 runs stay at their existing paths."""
import study_paths as study
from pathlib import Path
import os, json, datetime, hashlib, csv, sys
SRC=Path(__file__).resolve().parent
H = study.WEIGHTED
Q = H / "part2_retraining"
RD = study.RESULTS
F = study.GRID
OLD_B=RD/'5_random_modeling_clean_fusion_baseline'
OLD_G=RD/'5_random_modeling_clean_fusion_pertrait'
PLS=H/'part3_PLSR_modeling'; STATS=H/'part4_statistical_analysis'
LOG=Q/'1_logs'; STATUS=Q/'5_training_status'
FUSION={'MSAHFNet':Q/'2_MSAHFNet','TFNet':Q/'3_TFNet'}
TRAITS=['chl_area','LWC_area','LWC','LMA','lignin','cellulose','hemicellulose','%C','nitrogen','phenolics_mg_g','phosphorus','potassium','sulfur']
LABEL=dict(zip(TRAITS,['Chla+b','LWC','LDMC','LMA','Lignin','Cellulose','Hemicellulose','Carbon','Nitrogen','Phenolics','Phosphorus','Potassium','Sulfur']))
def now():return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def safe(raw):return 'carbon' if raw=='%C' else raw
def jload(path):return json.loads(Path(path).read_text())
def write_text(p,txt):
    p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_name('.'+p.name+'.'+str(os.getpid())+'.tmp')
    tmp.write_text(txt)
    os.replace(tmp,p)
def save(p,x):write_text(p,json.dumps(x,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
def job(arch,seed,trait):
    old=arch=='MSAHFNet' and (not trait or seed<3)
    base=('guided_n10_w20_r3_'+safe(trait) if trait else 'baseline')+'_s'+str(seed)
    tag=base if old else arch.lower()+'_'+base
    folder=(F/'2_saved_models' if old else FUSION[arch])/tag
    points=(F if old else Q)/'4_point_samples'/(tag+'_reflectance.csv')
    pls=(OLD_G/safe(trait) if trait else OLD_B) if old else PLS/tag
    return dict(tag=tag,arch=arch,seed=seed,trait=trait or '',reuse=old,folder=str(folder),points=str(points),pls=str(pls),source=tag.upper())
ALL=[job(a,s,t) for a in FUSION for s in range(5) for t in ['']+TRAITS]
RUNS={j['tag']:j for j in ALL}
NEW=[j for j in ALL if not j['reuse']]
assert len(RUNS)==140 and len(NEW)==96 and sum(x['arch']=='MSAHFNet' for x in NEW)==26
def train_ok(j):
    p=Path(j['folder'])/'run_summary.json'
    return p.is_file() and Path(j['points']).is_file() and jload(p)['tag']==j['tag']
def pls_ok(j):return j['reuse'] or (Path(j['pls'])/'validated.json').is_file()
def check():
    for a in FUSION:print(a, sum(j['arch']==a and j['reuse'] for j in ALL),'reused,',sum(j['arch']==a for j in NEW),'additional',flush=True)
    for j in ALL:
        if not j['reuse']:continue
        assert train_ok(j),j['tag']
        cfg=jload(Path(j['folder'])/'run_summary.json')
        assert cfg['args']['seed']==j['seed'] and cfg['n_bands_model']==162
        assert cfg['args']['traits']==(j['trait'] or 'all13')
        assert [cfg['args'][k] for k in ['epochs','patience','min_epochs','lr','patch']]==[500,50,100,.0001,120]
        if j['trait']:assert [cfg['args'][k] for k in ['n_bands','window','ratio']]==[10,20,3]
        for t in ([j['trait']] if j['trait'] else TRAITS):
            for k in range(5):
                assert (Path(j['pls'])/j['source']/f'{t}_split{k}_df.csv').is_file()
    for row in csv.DictReader(open(H/'part1/data/splits.csv')):
        assert hashlib.sha256((OLD_B/'splits'/('split'+row['split']+'_ids.csv')).read_bytes()).hexdigest()==row['sha256']
    save(STATUS/'design.json',ALL)
    with open(STATUS/'runs.csv','w',newline='') as file:
        w=csv.DictWriter(file,fieldnames=list(ALL[0]));w.writeheader();w.writerows(ALL)
    print('Preflight passed, existing results protected')
if __name__=='__main__':check()
