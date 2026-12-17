from pathlib import Path
import json
import cv2
import numpy as np
p=Path('runs/vines')
info=json.loads((p/'poses.json').read_text())
centers=[]
for v in sorted(info['views'],key=lambda v:v['name']):
    P=np.array(v['world_to_camera'])
    centers.append(-P[:,:3].T@P[:,3])
print(len(centers),info['baseline'],info['reprojection_error'],np.round(np.linalg.norm(np.diff(centers,axis=0),axis=1),2))
for name in ['points','gaussian']:
    raw=np.fromfile(p/(name+'.rgba'),np.uint8).reshape(650,1100,4)
    cv2.imwrite(str(p/(name+'.png')),raw[:,:,[2,1,0,3]])
h=np.load(p/'surface.npz')['height']
print(h.shape,np.nanpercentile(h,[1,25,50,75,99]))
for name in ['overhead','preview','points','gaussian']:
    img=cv2.imread(str(p/(name+'.png')))
    print(name,img.shape,img.mean())
    cv2.imwrite(str(p/(name+'_small.jpg')),cv2.resize(img,(360,220)))
