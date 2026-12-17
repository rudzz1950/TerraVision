"""RGB-only sensitivity test near MALiBU3D's average horizontal sampling density."""
from .data import OUT,NAMES
from .litept import LitePT
from scipy.spatial import cKDTree
import numpy as np,json

def test(folder,model):
    xyz=np.load(folder/'xyz.npy')
    rgb=np.load(folder/'rgb.npy')
    # Stable scatter sampling. Never invent additional points in sparse regions.
    groups=np.floor((xyz[:,:2]-xyz[:,:2].min(0))/.2).astype(int)
    keys=groups[:,0]*10000+groups[:,1]
    # Allow multiple surfaces in a column if at least 1m apart.
    keys=keys*1000+np.floor(xyz[:,2]-xyz[:,2].min()).astype(int)
    _,ids=np.unique(keys,return_index=True)
    p=xyz[ids].copy()
    p[:,:2]-=(p[:,:2].min(0)+p[:,:2].max(0))*.5
    p[:,2]-=p[:,2].min()
    g=np.floor(p/.1).astype(int)
    g-=g.min(0)
    _,unique=np.unique(g,axis=0,return_index=True)
    ids=ids[unique]
    print(folder,len(ids),flush=True)
    pred=model(g[unique],p[unique],rgb[ids])
    lbl=pred.argmax(1).astype('uint8')
    old=np.load(folder/'labels.npy')
    print('Predictions',np.bincount(lbl,minlength=15),'agree',np.mean(old[ids]==lbl),flush=True)
    np.savez_compressed(folder/'sparse_test.npz',ids=ids,labels=lbl,confidence=pred.max(1))
    (folder/'sensitivity.json').write_text(json.dumps(dict(agreement=float(np.mean(old[ids]==lbl)),counts={k:int((lbl==i).sum()) for i,k in enumerate(NAMES)}),indent=2))
if __name__=='__main__':
    model=LitePT()
    for name in ['vineyard','outdoor']:test(OUT/name,model)
