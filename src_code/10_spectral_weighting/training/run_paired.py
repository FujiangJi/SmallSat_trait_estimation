"""Run one additional paired model on CUDA, with the original loss and input data."""
from design import *
import time, fcntl
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
os.environ['GDAL_PAM_ENABLED']='NO'
import numpy as np,torch,pandas as pd
torch.set_num_threads(4)
from data_extraction import data_extraction
from modeling_data_load import modeling_data_loader
from models.MSAHFNET import MSAHFNET
from models.TFNet import TFNet
from models.loss import WeightedFusionLoss
from band_weights import build_weights,TRAITS13
from train import model_training,set_seed
from evaluate_tiles import model_testing
from fuse_full_area import fuse_area,sample_points
def run(j):
    assert not j['reuse'] and TRAITS==TRAITS13
    if train_ok(j):print('already complete');return
    assert torch.cuda.is_available(),'CUDA required'
    t0=time.time()
    tag,seed,trait=j['tag'],j['seed'],j['trait']
    out=Path(j['folder']);out.mkdir(exist_ok=True,parents=True)
    marker=STATUS/(tag+'.json')
    settings=dict(seed=seed,traits=trait or 'all13',variant='guided' if trait else 'baseline',patch=120,
        n_bands=10,window=20.,ratio=3.,epochs=500,lr=1.e-4,patience=50,min_epochs=100,arch=j['arch'],tag=tag)
    print(now(),settings,torch.cuda.get_device_name(0),torch.__version__,flush=True)
    save(marker,dict(phase='input',when=now(),pid=os.getpid(),tag=tag))
    set_seed(seed)
    tr,tt,va,sr,waves,hr_wvl,whole,exc,gt,proj=data_extraction(str(F)+'/', '2_SHIFT', 5)
    assert len(waves)==162 and len(hr_wvl)==8 and int(sr)==12
    loader,valid,test=modeling_data_loader(tr,tt,va,120,sr,seed=seed)
    del tr,tt,va
    assert len(loader)==60
    names=[trait] if trait else TRAITS
    w,mask,meta=build_weights(waves,names,10,20.,3.)
    if trait:
        tmpl='guided_n10_w20_r3_'+safe(trait)+'_s0'
        old=jload(F/'2_saved_models'/tmpl/(tmpl+'_band_weights.json'))
        assert old['window_bands_nm']==meta['window_bands_nm'] and old['ratio']==meta['ratio']
        save(out/(tag+'_band_weights.json'),meta)
    criterion=WeightedFusionLoss(w if trait else None).cuda()
    set_seed(seed)
    cls={'MSAHFNet':MSAHFNET,'TFNet':TFNet}[j['arch']]
    model=cls(int(sr),len(hr_wvl),len(waves)).cuda()
    init=hashlib.sha256()
    for p in model.parameters():init.update(p.detach().cpu().numpy().tobytes())
    init_hash=init.hexdigest()
    info=out/'fit.json'
    if not info.exists():
        best_path,epoch,loss=model_training(model,criterion,loader,valid,sr,mask,500,1.e-4,50,100,str(out),tag,seed,paired=True)
        save(info,dict(best_epoch=int(epoch),best_val_loss=float(loss),init_hash=init_hash,
             config=settings,train_seconds=time.time()-t0,fast_validation=jload(marker)['fast_validation']))
    fit=jload(info)
    assert fit['init_hash']==init_hash and fit['config']==settings
    save(marker,dict(phase='test',when=now(),pid=os.getpid(),tag=tag,best_epoch=fit['best_epoch']))
    del loader
    torch.cuda.empty_cache()
    ck=torch.load(str(out/(tag+'_best.pth')),map_location='cuda')
    assert ck['tag']==tag and ck['seed']==seed and ck['epoch']==fit['best_epoch']
    model.load_state_dict(ck['model_state_dict'])
    def measure(x,name):
        met=model_testing(model,criterion,x,sr,mask,exc,whole,gt,proj,str(out),tag,name,write_tile=False)
        return {k:float(v) if isinstance(v,np.floating) else v for k,v in met.items()}
    val_metrics=measure(valid,'validate')
    assert np.isclose(val_metrics['loss'],fit['best_val_loss'],atol=1e-7,rtol=1e-6),(val_metrics,fit)
    test_metrics=measure(test,'test')
    assert np.isfinite([val_metrics['RMSE'],test_metrics['RMSE']]).all()
    del valid,test,ck
    torch.cuda.empty_cache()
    save(marker,dict(phase='sampling',when=now(),pid=os.getpid(),tag=tag,best_epoch=fit['best_epoch']))
    cube,bad,geo,_=fuse_area(model,exc,sr)
    p=j['points']
    sample_points(cube,bad,geo,exc,whole,tag.upper(),p+'.partial')
    del cube
    pts=pd.read_csv(p+'.partial',usecols=['point_id']+[f"{tag.upper()}_model_{int(v)}_nm" for v in waves])
    assert pts.point_id.is_unique and len(pts)==21209
    sample=pd.read_csv(RD/'4_sample_table_clean/sample_table.csv',usecols=['point_id','keep_main','veg60_ok'])
    ids=sample.loc[(sample.keep_main==1)&(sample.veg60_ok==1),'point_id']
    assert len(ids)==19152 and np.isfinite(pts.set_index('point_id').loc[ids].to_numpy()).all()
    os.replace(p+'.partial',p)
    save(out/'run_summary.json',dict(tag=tag,args=settings,traits=names,n_bands_model=162,init_hash=init_hash,
        best_epoch=fit['best_epoch'],best_val_loss=fit['best_val_loss'],test=test_metrics,validate=val_metrics,
        companion_csv=p,finished=now(),hours=(time.time()-t0)/3600,peak_GiB=torch.cuda.max_memory_allocated()/2**30))
    save(marker,dict(phase='gpu_done',when=now(),tag=tag,best_epoch=fit['best_epoch']))
    print(now(),'GPU completed',tag,flush=True)
if __name__=='__main__':
    STATUS.mkdir(parents=True,exist_ok=True)
    j=RUNS[sys.argv[1]]
    with open(STATUS/(j['tag']+'.lock'),'a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(j)
