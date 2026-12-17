from .street15 import root
import numpy as np,cv2,trimesh,json
for name in ('input','comparison'):
    v=cv2.VideoCapture(str(root/f'{name}.mp4'))
    fps=v.get(5)
    count=0
    while v.grab():count+=1
    v.release()
    assert count/fps==15
    print(name,count,fps)
s=json.loads((root/'stats.json').read_text())
cloud=trimesh.load(root/'static.ply',process=False)
assert len(cloud.vertices)==s['points'] and np.isfinite(cloud.vertices).all()
for i,(name,masked,ok,*_) in enumerate(s['frames']):
    data=np.load(root/(name+'.npz'))
    state=data['source']
    assert (state==2).sum()==ok and (state>1).sum()==masked
    assert np.isfinite(data['depth']).all()
    for key in ['primary','support']:
        idx=data[key][state==2]
        assert (idx>=0).all() and (idx//state.size!=i).all()
total,recovered,error=np.sum(s['heldout'],axis=0)
print({k:v for k,v in s.items() if k not in ('frames','heldout')})
print('hidden',total,recovered,error/max(1,recovered*3))
