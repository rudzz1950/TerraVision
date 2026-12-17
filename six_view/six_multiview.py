"""Fuse static surfaces from different capture times before synthetic completion."""
from . import six_complete as scene
import numpy as np
import cv2,json
from functools import lru_cache

folder=scene.p/'multiview'
folder.mkdir(exist_ok=True)
H,W=scene.Z.shape[1:]

@lru_cache(None)
def samples(j):
    m=scene.clean[j]
    return scene.world(j,m,scene.Z[j]).astype('f'),np.flatnonzero(m).astype('i')

from static_project import project as project_static

def project(i,mask):
    return project_static(i,mask,scene,samples)

def recover(i):
    a,b,z=project(i,scene.holes[i])
    ok=a>=0
    assert ((a[ok]//(W*H)%14!=b[ok]//(W*H)%14)&(a[ok]//(W*H)%14!=i%14)).all()
    assert scene.clean.ravel()[a[ok]].all() and scene.clean.ravel()[b[ok]].all()
    np.savez_compressed(folder/f'donors_{i:02}.npz',primary=a,support=b)
    if i%7==0:print(i,ok.sum(),flush=True)
    return ok,z,scene.rgb.reshape(-1,3)[a]

def test():
    rows=[]
    for i in [3,8,12,22,36,50,64,78]:
        mask=scene.valid[i]&(((scene.X//32+scene.Y//32)%3)==0)
        a,b,z=project(i,mask)
        new=scene.rgb.reshape(-1,3)[a]
        oldmask=scene.holes[i].copy()
        try:
            scene.holes[i]=mask
            old,od,oc=scene.recover(i)
        finally:
            scene.holes[i]=oldmask
        both=old&(a>=0)
        def metrics(m,c,d):
            return [int(m.sum()),int(abs(c[m].astype(int)-scene.rgb[i][m]).sum()),int((abs(d[m]-scene.Z[i][m])<.15).sum())]
        rows.append([metrics(old,oc,od),metrics(a>=0,new,z),metrics(both,oc,od),metrics(both,new,z)])
    totals=np.sum(rows,axis=0)
    print(totals,flush=True)
    (folder/'test.json').write_text(json.dumps(dict(rows=rows,totals=totals.tolist()),indent=2))

if __name__=='__main__':
    test()
    scene.complete(folder,recover)
