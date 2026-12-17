"""Recompute longer-baseline checks and verify completion sidecars."""
from .six_faces import faces,out
from .six_metrics import compare
import numpy as np,json,cv2
from pathlib import Path
import trimesh

labels=np.concatenate([np.load(out/f/'full_labels.npy') for f in faces])
p=out.parent/'six_refined'
metrics={stage:compare(out.parent/stage,labels) for stage in ['six_joint','six_refined'] if (out.parent/stage/'sequence.npz').exists()}
print(metrics)
(p/'depth_metrics.json').write_text(json.dumps(metrics,indent=2))
src=p/'completion'
states=[]
for i in range(84):
    f=np.load(src/f'{i:02}.npz')
    s,z=f['source'],f['depth']
    assert s.shape==z.shape==(308,308)
    assert np.isfinite(z).all() and np.array_equal(s>0,z>0)
    assert s.max()<=3
    assert not ((s==1)&(cv2.imread(str(p/f'{i:02}.png'),0)>0)).any()
    states.append(s)
states=np.stack(states)
print(np.bincount(states.ravel()))
pool=np.load(src/'provenance.npz')
assert np.array_equal(states[tuple(pool['view_y_x'].T)],pool['source'])
cloud=trimesh.load(src/'appearance.ply',process=False)
assert len(cloud.vertices)==len(pool['source']) and np.isfinite(cloud.vertices).all()
display=p/'display'
if (display/'center_sources.npz').exists():
    ids=np.load(display/'indices.npy')
    assert len(ids)==180000
    meta=np.load(display/'center_sources.npz')
    assert np.array_equal(meta['source'],pool['source'][ids])
    with open(display/'splats.ply','rb') as f:
        while f.readline().strip()!=b'end_header':
            assert f.tell()<4096 and f.peek(1)
        values=np.fromfile(f,'<f4').reshape(len(ids),17)
    assert np.isfinite(values).all()
    assert np.allclose(values[:,:3],cloud.vertices[ids])
print('Verified')
