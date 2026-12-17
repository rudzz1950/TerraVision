"""Display-only splat fit. Center provenance is stored in PLY vertex order."""
import json,shutil
from pathlib import Path
import cv2,numpy as np
import splat

root=Path('runs/india/six_refined')
src=root/'completion'
out=root/'display'
images=out/'scene/images'
images.mkdir(exist_ok=True,parents=True)
shutil.copyfile(root/'poses.json',out/'poses.json')
shutil.copyfile(src/'appearance.ply',out/'dense.ply')
views=json.loads((out/'poses.json').read_text())['views']
for v in views:
    name=v['name']
    state=np.load(src/(name[:-4]+'.npz'))['source']
    shutil.copyfile(src/name,images/name)
    cv2.imwrite(str(out/v['mask']),(state==0).astype('u1')*255)
splat.train(out,504,limit=180000,enhanced=True,previews=range(8,84,14))
pool=np.load(src/'provenance.npz')
idx=np.load(out/'indices.npy')
np.savez(out/'center_sources.npz',**{key:pool[key][idx] for key in pool.files})
print(np.bincount(pool['source'][idx]))
