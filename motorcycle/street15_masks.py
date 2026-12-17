"""Clip-specific camera rig exclusions in quarter-resolution source coordinates."""
import numpy as np,cv2
from .street15 import root

def rig(i):
    mask=np.zeros((135,240),'u1')
    if i<=3:
        cx=[120,128,136,166][i]
        cy=[50,55,61,68][i]
        cv2.circle(mask,(cx,cy),20,1,-1)
        x=[14,22,30,55][i]
        cv2.fillPoly(mask,[np.array([(x,78),(x+43,68),(x+78,106),(cx,cy+18),(239,120),(239,134),(x+20,134)])],1)
    else:
        cx=[104,119,120,120][i-4] if i<8 else 131
        top=73 if i==4 else 78 if i<21 else 83
        cv2.rectangle(mask,(cx-29,top),(cx+29,134),1,-1)
        left=0 if i<8 else 33
        right=202 if i==4 else 222 if i<9 else 237
        for x in [left,right]:
            cv2.circle(mask,(x,91 if i<27 else 102),23,1,-1)
        cv2.fillPoly(mask,[np.array([(0,104),(55,113),(103,130),(168,122),(239,100),(239,134),(0,134)])],1)
    return cv2.resize(mask,(960,540),interpolation=cv2.INTER_NEAREST)

if __name__=='__main__':
    import pycolmap as pc,json
    p=root/'model'
    m=pc.Reconstruction(p/'aligned')
    cam=next(iter(m.cameras.values()))
    views=sorted(json.loads((p/'poses.json').read_text())['views'],key=lambda v:v['name'])
    h,w=cv2.imread(str(p/'scene/images'/views[0]['name'])).shape[:2]
    y,x=np.indices((h,w))
    rays=np.stack([x,y,np.ones_like(x)],2)@np.linalg.inv(views[0]['K']).T
    uv=(cam.img_from_cam(rays.reshape(-1,3)).reshape(h,w,2)-.5).astype('f')
    labels=np.load(root/'raw_labels.npy')
    def warp(a):
        return cv2.remap(a,uv,None,cv2.INTER_NEAREST,borderMode=cv2.BORDER_REPLICATE)
    ids=[int(v['name'][:3]) for v in views]
    np.save(root/'labels.npy',np.stack([warp(labels[i]) for i in ids]))
    np.save(root/'rig.npy',np.stack([warp(rig(i)) for i in ids]))
