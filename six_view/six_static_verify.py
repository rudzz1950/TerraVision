import numpy as np,cv2,trimesh,json
from pathlib import Path
p=Path('runs/india/six_refined')
q=p/'static_fusion'
counts=np.array(json.loads((q/'coverage.json').read_text()))
assert counts.shape==(84,3)
print(counts.sum(0),counts.reshape(6,14,3).sum(1))
for i in range(84):
    a=np.load(p/f'completion/{i:02}.npz')
    b=np.load(q/f'{i:02}.npz')
    old=a['source']==2
    assert (b['source'][old]==2).all()
    assert np.array_equal(a['depth'][old],b['depth'][old])
    assert np.isfinite(b['depth']).all()
    extra=np.load(q/f'extended_{i:02}.npz')
    assert np.array_equal(np.flatnonzero((b['source']==2)&~old),extra['target'])
    assert np.array_equal(cv2.imread(str(p/f'completion/{i:02}.png'))[old],cv2.imread(str(q/f'{i:02}.png'))[old])
pool=np.load(q/'provenance.npz')
cloud=trimesh.load(q/'static.ply',process=False)
assert np.isfinite(cloud.vertices).all()
assert len(cloud.vertices)==(pool['source']!=3).sum()
print(len(cloud.vertices))
