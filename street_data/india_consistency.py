"""Cross-view road checks on registered LingBot output, distances in fitted metres."""
import cv2,json,trimesh
import numpy as np
from pathlib import Path
from scipy.ndimage import distance_transform_edt,label
import sys
p=Path('runs/india')/sys.argv[sys.argv.index('--stage')+1] if '--stage' in sys.argv else Path('runs/india/six') if '--six' in sys.argv else Path('runs/india/ride360' if '--ride360' in sys.argv else 'runs/india/street')
out=p/'consistency'
out.mkdir(exist_ok=True)
g=np.load(p/'grid.npz')
c=np.load(p/'classes.npz')
cloud=trimesh.load(p/'dense.ply',process=False)
xyz=np.asarray(cloud.vertices)
d=np.load(p/'sequence.npz')
depth=d['depth'][...,0]*np.load(p/'registration.npz')['scale']
conf=d['depth_conf']
views=json.loads((p/'poses.json').read_text())['views']
assert len(c['frame'])==len(xyz)
votes=np.zeros(len(xyz),'u1')
seen=np.zeros_like(votes)
same_seen=np.zeros_like(seen);same_ok=np.zeros_like(seen)
frame=c['frame']
source=c['source'] if 'source' in c else frame
for i,view in enumerate(views):
    M=np.array(view['world_to_camera'])
    K=np.array(view['K'])
    own=xyz[source==i]
    if len(own):
        q0=(own@M[:,:3].T+M[:,3])@K.T
        uv=q0[:,:2]/q0[:,2:]
        ix,iy=np.rint(uv).astype(int).T
        assert np.max(abs(uv-np.rint(uv)))<.02
        assert np.max(abs(depth[i,iy,ix]-q0[:,2]))<.002
    t=view.get('time',i)
    ids=np.flatnonzero((abs(frame-t)<=3)&(frame!=t))
    q=(xyz[ids]@M[:,:3].T+M[:,3])@K.T
    z=q[:,2]
    x,y=np.rint(q[:,:2]/np.maximum(z[:,None],.01)).astype(int).T
    h,w=depth[i].shape
    k=np.where((z>.1)&(x>=0)&(x<w)&(y>=0)&(y<h))[0]
    mask=cv2.imread(str(p/view['mask']),0)
    valid=(mask==0)&(conf[i]>np.percentile(conf[i],25))
    k=k[valid[y[k],x[k]]]
    seen[ids[k]]+=1
    same=(source[ids[k]]//14==i//14)
    same_seen[ids[k[same]]]+=1
    err=abs(depth[i,y[k],x[k]]-z[k])
    votes[ids[k[err<=.15]]]+=1
    same_ok[ids[k[same&(err<=.15)]]]+=1
ok=votes>0
road=c['ade']==6
xy=(xyz[:,:2]-g['offset'])@g['basis']
x,y=np.rint((xy-g['origin'])/g['cell']).astype(int).T
shape=g['safe'].shape
k=ok&road
count=np.zeros(shape,int)
np.add.at(count,(y[k],x[k]),1)
valid=(count>=2)&(g['frames']>=2)&(g['state']==1)
safe=g['safe']&(distance_transform_edt(valid)>.45/g['cell'])
regions,n=label(safe)
sizes=np.bincount(regions.ravel())[1:]
row,l,r=g['route']
if '--six' in sys.argv:
    ref=np.load(p.parent/'ride360/grid.npz')
    delta=(ref['origin']-g['origin'])/g['cell']
    assert np.allclose(delta,np.rint(delta)) and np.allclose(g['basis'],ref['basis'])
    dx,dy=np.rint(delta).astype(int)
    row,l,r=ref['route']+[dy,dx,dx]
stats=dict(points=len(ok),testable=int((seen>0).sum()),matched=int(ok.sum()),road=int(road.sum()),matched_road=int(k.sum()),supported_cells=int(valid.sum()),footprint_cells=int(safe.sum()),largest_component=int(sizes.max(initial=0)),previous_route_cells=int(safe[row,l:r+1].sum()),previous_total=int(r-l+1))
if '--six' in sys.argv:
    for j in range(6):
        use=(source//14)==j
        print('face',j,'same view tested and passed, any view passed',int((same_seen[use]>0).sum()),int((same_ok[use]>0).sum()),int(ok[use].sum()))
    stats.update(same_testable=int((same_seen>0).sum()),same_pass=int((same_ok>0).sum()))
print(stats)
(out/'metrics.json').write_text(json.dumps(stats,indent=2))
np.savez_compressed(out/'support.npz',votes=votes,seen=seen,valid=valid,safe=safe)
if ok.any():trimesh.PointCloud(xyz[ok],colors=cloud.colors[ok]).export(out/'consistent.ply')
im=np.full((*shape,3),[35,26,20],'u1')
im[g['state']==1]=[100,83,70]
im[valid]=[60,194,242]
im[safe]=[104,233,79]
cv2.line(im,(l,row),(r,row),(65,70,255),2)
cv2.imwrite(str(out/'coverage.png'),cv2.resize(im[::-1],None,fx=2,fy=2,interpolation=0))
