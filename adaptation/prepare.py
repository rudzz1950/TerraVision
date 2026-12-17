from pathlib import Path
import numpy as np
from fusion.maps import image_votes,source
from scipy.spatial import cKDTree
out=Path('runs/adapt')
out.mkdir(exist_ok=True,parents=True)
scenes=['outdoor','vineyard']
def getmap(scene):return dict(np.load('runs/fusion/'+scene+'/map.npz'))

def labels(scene,a):
    # ROI coordinates from visual inspection, not network predictions.
    h=a['height']
    lab=np.zeros(h.shape,'u1');split=lab.copy()
    if scene=='vineyard':
        # Top-down RGB pixels, x bounds and separate y ranges for bare and green cover
        for k,(x,X,soil,grass) in enumerate([(140,210,(335,420),(205,265)),(242,318,(355,432),(228,283)),(375,451,(389,452),(297,327))],1):
            for cls,(y,Y) in [(2,soil),(3,grass)]:
                lab[::-1][y:Y,x:X]=cls;split[::-1][y:Y,x:X]=k
    else:
        # Asphalt between paint lines in overhead view. Split by X in metres.
        y,x=np.indices(h.shape)
        X,Y=x*a['cell']+a['origin'][0],y*a['cell']+a['origin'][1]
        for k,(lo,hi) in enumerate([(-40.5,-37),(-36.4,-35.2),(-34.6,-33.35)],1):
            mask=(X>=lo)&(X<hi)&(Y>=-22.45)&(Y<=-21.15)
            lab[mask]=1;split[mask]=k
    ok=np.isfinite(h)&(a['quality']>.3)
    return lab*ok,split*ok

def prepare(scene,model):
    a=getmap(scene);h=a['height']
    xyz,rgb,lab,score=source(scene)
    y,x=np.where(np.isfinite(h))
    q=np.c_[a['origin']+a['cell']*np.c_[x,y],h[y,x]]
    dist,ids=cKDTree(xyz).query(q,workers=3)
    # Extract identical tiled LitePT-B embeddings for surface representatives.
    origin=xyz[:,:2].min(0);span=36
    core=np.floor((xyz[ids,:2]-origin)/span).astype(int)
    feat=np.empty((len(x),72),'f')
    for ij in np.unique(core,axis=0):
        keep=np.where((core==ij).all(1))[0]
        lo=origin+ij*span
        sel=np.flatnonzero(((xyz[:,:2]>=lo-6)&(xyz[:,:2]<lo+span+6)).all(1))
        pts=xyz[sel].copy()
        pts[:,:2]-=(pts[:,:2].min(0)+pts[:,:2].max(0))*.5
        pts[:,2]-=pts[:,2].min()
        g=np.floor(pts/.1).astype(np.int64);g-=g.min(0)
        _,rep,inv=np.unique((g[:,0]*65536+g[:,1])*65536+g[:,2],return_index=True,return_inverse=True)
        p=pts[rep];p[:,:2]-=(p[:,:2].min(0)+p[:,:2].max(0))*.5
        emb=model(g[rep],p,rgb[sel[rep]],return_features=True)
        feat[keep]=emb[inv.ravel()[np.searchsorted(sel,ids[keep])]]
    probs,n=image_votes(scene,h,a['origin'],a['cell'],full=True)
    target,fold=labels(scene,a)
    assert np.isfinite(feat).all()
    np.savez(out/(scene+'.npz'),features=feat,y=y,x=x,ids=ids,rgb=probs[y,x],views=n[y,x],raw=lab[ids],target=target[y,x],fold=fold[y,x])
    print(scene,[(k,len(np.unique(ids[fold[y,x]==k]))) for k in (1,2,3)],flush=True)
if __name__=='__main__':
    from semantics.litept import LitePT
    model=LitePT()
    np.savez(out/'init.npz',w=model.sd['seg_heads.segment.weight'].cpu().numpy(),b=model.sd['seg_heads.segment.bias'].cpu().numpy())
    for s in scenes:prepare(s,model)
