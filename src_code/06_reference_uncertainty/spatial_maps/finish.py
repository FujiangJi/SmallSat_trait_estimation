"""Run remaining bands; regenerate four calibration-footprint caches in memory to limit disk access.
Equivalent to mapping.py --sources 0 1 7 2 3 4 5 6 8 9 10 --traits 0 1 2 3 and
mapping.py --sources 0 5 6 8 9 10 --traits 4 5 6 7 8 9 10 11 12.
"""
import mapping as mod
from project import *
import replay
import time,os
from concurrent.futures import ThreadPoolExecutor
def ready(items):
    return all(mod.pathx(j).exists() and (PRE/f'basis{j}.npz').exists() for j in items)
def launch():
    print('GPU available',mod.tt.cuda.get_device_name(0),flush=True)
    # Preallocate the reusable pinned staging arrays before CPU workers start.
    for width in [(2,D),(8,),(160,)]:mod.upload(np.zeros((2,*width),'f4'))
    with np.load(G) as g:geo={k:g[k] for k in ['point','active','ptr','block','baseix']}
    ss=[0,1,7,2,3,4,5,6,8,9,10]
    todo=[h for h in range(4) if not (PART/f"map_{h}_0-1-7-2-3-4-5-6-8-9-10.npz").exists()]
    t0=time.monotonic()
    if os.environ.get('USE_RAM','1')=='1' and todo:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for h,a in zip(todo,pool.map(lambda i:replay.run(i,memory=True),todo)):
                mod.REPLAY_RAM[h]=a
        del a
    print('Ready for final products',round(time.monotonic()-t0,1),flush=True)
    while not ready(ss):
        time.sleep(10)
        if time.monotonic()-t0>2000:raise TimeoutError('Check input product preparation')
    products={j:mod.Product(j) for j in ss}
    for h in todo:
        mod.run(h,products,geo)
    smaller={j:products[j] for j in (0,5,6,8,9,10)}
    for h in range(4,13):
        mod.run(h,smaller,geo)
    print('complete',flush=True)
if __name__=='__main__':launch()
