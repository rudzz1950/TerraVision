import numpy as np,json
from .data import OUT,NAMES
from .litept import LitePT

def predict(name,model,span=36,pad=6):
    folder=OUT/name
    xyz,rgb=[np.load(folder/(key+'.npy'),mmap_mode='r') for key in ('xyz','rgb')]
    # Core tiles have disjoint ownership. Halo voxels provide context only.
    origin=xyz[:,:2].min(0)
    index=np.floor((xyz[:,:2]-origin)/span).astype(int)
    labels=np.full(len(xyz),255,np.uint8)
    confidence=np.zeros(len(xyz),np.float32)
    counts=[]
    for ij in np.unique(index,axis=0):
        lo=origin+ij*span
        choose=np.flatnonzero(((xyz[:,:2]>=lo-pad)&(xyz[:,:2]<lo+span+pad)).all(1))
        pts=xyz[choose].copy()
        pts[:,:2]-=(pts[:,:2].min(0)+pts[:,:2].max(0))*.5
        pts[:,2]-=pts[:,2].min()
        g=np.floor(pts/.1).astype(np.int64)
        g-=g.min(0)
        key=(g[:,0]*65536+g[:,1])*65536+g[:,2]
        _,ids,inv=np.unique(key,return_index=True,return_inverse=True)
        inv=inv.ravel()
        p=pts[ids]
        p[:,:2]-=(p[:,:2].min(0)+p[:,:2].max(0))*.5
        print(name,ij,len(p),flush=True)
        prob=model(g[ids],p,rgb[choose[ids]])
        keep=(index[choose]==ij).all(1)
        owner=choose[keep]
        labels[owner]=prob.argmax(1)[inv[keep]]
        confidence[owner]=prob.max(1)[inv[keep]]
        counts.append([*ij.tolist(),len(p),len(owner)])
    assert labels.max()<15 and np.isfinite(confidence).all()
    np.save(folder/'labels.npy',labels)
    np.save(folder/'confidence.npy',confidence)
    stats={n:int((labels==i).sum()) for i,n in enumerate(NAMES)}
    print(name,stats,float(confidence.mean()),flush=True)
    (folder/'stats.json').write_text(json.dumps(dict(counts=stats,tiles=counts,mean_max_probability=float(confidence.mean()),strength_mask_value=model.sd['strength_mask_value'].item()),indent=2))

if __name__=='__main__':
    model=LitePT()
    print(model.device,model.sd['strength_mask_value'])
    for name in ['outdoor','vineyard']:predict(name,model)
