"""Shared definitions for the visually selected pairs."""
import study_paths as study
from pathlib import Path
import os, sys, runpy, json
for term in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[term]='1'
os.environ['GDAL_PAM_ENABLED']='NO'
os.environ.pop('PROJ_LIB',None)
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, KFold
HERE=study.output_dir('13_sparse_vegetation/part1')
REDO=HERE.parents[1]
BASE=REDO.parent
DATA=HERE/'inputs'
QA=HERE/'qa'
FIT=HERE/'models'
OUT=HERE/'results'
for directory in (DATA,QA,FIT,OUT):
    directory.mkdir(exist_ok=True)
CLEAN=runpy.run_path(str(study.PLSR))
SOURCE=['EMIT','Planet']+CLEAN['FUSED']
FINE=SOURCE[1:]
FUSED=SOURCE[2:]
NAMES=dict(zip(SOURCE,['EMIT','PlanetScope','DSSFNet','MSHFNet','MSAHFNet','SSFCNN','TFNet',
                       'ConSSFCNN','ResTFNet','MSDCNN','SSRNet']))
TRAITS=CLEAN['TRAITS']
LABEL=dict(zip(TRAITS,['Chla+b','LWC','LDMC','LMA','Lignin','Cellulose','Hemicellulose',
                        'Carbon','Nitrogen','Phenolics','Phosphorus','Potassium','Sulfur']))
SEEDS=range(5)
N_REP=20
def coords(t,x,y):
    assert t.d==t.b==0 and t.e<0 and t.a>0
    return np.floor((y-t.f)/t.e).astype(int), np.floor((x-t.c)/t.a).astype(int)
def region(t,grid,row,col):
    """Locate the 12 by 12 pixel centers inside each EMIT footprint."""
    assert t.a==-t.e==5 and grid.a==-grid.e==60
    top=np.ceil((t.f-grid.f+60*row)/5-.5).astype(int)
    left=np.ceil((grid.c+60*col-t.c)/5-.5).astype(int)
    rr=top[:,None]+np.repeat(np.arange(12),12)
    cc=left[:,None]+np.tile(np.arange(12),12)
    r,c=coords(grid,t.c+5*(cc+.5),t.f-5*(rr+.5))
    assert (r==row[:,None]).all() and (c==col[:,None]).all()
    assert rr.min()>=0 and cc.min()>=0
    return rr,cc
def make_split(size,seed):
    train,test=train_test_split(np.arange(size),test_size=.20,random_state=seed)
    return np.sort(train),np.sort(test)
def store_json(p,data):
    p.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def read_data():
    return dict(np.load(DATA/'modelling_data.npz',allow_pickle=False))
def response(source):
    return 'y60' if source=='EMIT' else 'y5'
