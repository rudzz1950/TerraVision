from .street15 import root
from static_project import project
import cv2,numpy as np,trimesh,json
from types import SimpleNamespace
from functools import lru_cache
path=root/'model'
info=json.loads((path/'poses.json').read_text())
views=sorted(info['views'],key=lambda v:v['name'])
n=len(views)
M=np.array([v['world_to_camera'] for v in views])
K=np.array(views[0]['K'])
assert all(np.allclose(K,v['K']) for v in views)
rgb=np.stack([cv2.imread(str(path/'scene/images'/v['name'])) for v in views])
Z=np.stack([np.load(path/'depth'/(v['name']+'.npy')) for v in views])
labels=np.load(root/'labels.npy')
assert labels.shape==Z.shape
H,W=Z.shape[1:]
Y,X=np.indices((H,W))
rays=np.stack([X,Y,np.ones_like(X)],2)@np.linalg.inv(K).T
moving=np.isin(labels,[12,20,76,80,83,102,103,116,126,127])
holes=np.stack([cv2.dilate(m.astype('u1'),np.ones((5,5),'u1'))>0 for m in moving])
rig=np.load(root/'rig.npy')>0
holes|=rig
scene=SimpleNamespace(views=views,M=M,K=K,rgb=rgb,labels=labels)
clean=(~holes)&(Z>0)&(labels!=2)
@lru_cache(None)
def samples(i):
    m=clean[i]
    xyz=(rays[m]*Z[i][m,None]-M[i,:,3])@M[i,:,:3]
    return xyz.astype('f'),np.flatnonzero(m)
points=[];colors=[];summary=[];strips=[];tests=[]
for i,v in enumerate(views):
    hidden=(~holes[i])&(labels[i]!=2)&(((X//22+Y//22)%5)==0) if i%5==0 else np.zeros_like(holes[i])
    a,b,z=project(i,holes[i]|hidden,scene,samples,n,0.)
    if hidden.any():
        check=hidden&(a>=0)
        error=cv2.absdiff(rgb[i],rgb.reshape(-1,3)[a])
        tests.append([int(hidden.sum()),int(check.sum()),int(error[check].sum())])
        a[hidden]=-1
        b[hidden]=-1
    ok=a>=0
    assert not (ok&~holes[i]).any()
    assert (a[ok]//(H*W)!=b[ok]//(H*W)).all()
    assert clean.ravel()[a[ok]].all() and clean.ravel()[b[ok]].all()
    static=rgb[i].copy()
    static[holes[i]]=0
    static[ok]=rgb.reshape(-1,3)[a[ok]]
    missing=holes[i]&~ok
    filled=cv2.inpaint(static,missing.astype('u1'),3,cv2.INPAINT_NS)
    state=np.where(ok,2,np.where(missing,3,1)).astype('u1')
    np.savez_compressed(root/(v['name']+'.npz'),source=state,primary=a,support=b,depth=np.where(ok,z,np.where(clean[i],Z[i],0)))
    points.append(samples(i)[0]);colors.append(rgb[i][clean[i]][:,::-1])
    summary.append([v['name'],int(holes[i].sum()),int(ok.sum()),int((ok&~rig[i]).sum()),int((holes[i]&~rig[i]).sum())])
    strips.append(np.hstack([rgb[i],static,filled]))
cloud=trimesh.PointCloud(np.vstack(points),colors=np.vstack(colors))
cloud.export(root/'static.ply')
stats=dict(registered=n,points=len(cloud.vertices),masked=sum(x[1] for x in summary),recovered=sum(x[2] for x in summary),frames=summary,heldout=tests,rig_recovered=sum(x[2]-x[3] for x in summary),other_recovered=sum(x[3] for x in summary),other_masked=sum(x[4] for x in summary))
print(stats)
(root/'stats.json').write_text(json.dumps(stats,indent=2))
header=np.full((30,W*3,3),30,'u1')
for k,title in enumerate(['Input','Static recovery only','With inpainting']):
    cv2.putText(header,title,(W*k+8,21),0,.55,(245,245,245),1,cv2.LINE_AA)
best=sorted(range(n),key=lambda i:summary[i][2],reverse=True)
chosen=[]
for i in best:
    if all(abs(i-j)>4 for j in chosen):chosen.append(i)
    if len(chosen)==3:break
cv2.imwrite(str(root/'comparison.jpg'),np.vstack([header]+[strips[i] for i in sorted(chosen)]))
writer=cv2.VideoWriter(str(root/'comparison.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),3,(3*W,H+30))
timeline={int(v['name'][:3]):strip for v,strip in zip(views,strips)}
for i in range(45):
    if i in timeline:
        strip=timeline[i]
    else:
        strip=np.zeros_like(strips[0])
        strip[:,:W]=cv2.resize(cv2.imread(str(root/'frames'/f'{i:03}.jpg')),(W,H))
        cv2.putText(strip,'Camera not registered',(W+20,H//2),0,.55,(255,255,255),1,cv2.LINE_AA)
    writer.write(np.vstack([header,strip]))
writer.release()
