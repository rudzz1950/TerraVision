import cv2,numpy as np,json
from .street15 import root
cv2.setNumThreads(3)
out=root/'clean_splats'
w,h=768,386
y,x=np.indices((h,w),dtype='f')
grid=np.stack([x,y],2)
dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
def small(a):
    return cv2.resize(cv2.cvtColor(a,cv2.COLOR_BGR2GRAY),(w//2,h//2),interpolation=cv2.INTER_AREA)
def flow(a,b):
    return grid+2*cv2.resize(dis.calc(small(a),small(b),None),(w,h))
def warp(a,m):
    return cv2.remap(a,m,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
def combine(now,adjacent,m):
    a=warp(adjacent,m)
    error=cv2.cvtColor(cv2.absdiff(a,now),cv2.COLOR_BGR2GRAY)
    lut=(.53*np.exp(-np.square(np.arange(256)/14))).astype('f')
    mix=cv2.LUT(error,lut)
    return cv2.blendLinear(now,a,1-mix,mix)
def read(i):
    return cv2.imread(str(out/'frames'/f'{i:03}.png'))
def run():
    before=cv2.VideoCapture(str(root/'ellipsoids/drive.mp4'))
    writer=cv2.VideoWriter(str(out/'drive.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),30,(w,h))
    assert writer.isOpened()
    rows=[]
    motion=[]
    prev=None
    for i in range(450):
        ok,old=before.read()
        assert ok
        raw=read(i)
        if i==0:filtered=raw
        else:filtered=combine(raw,prev,flow(raw,prev_raw))
        prev=filtered
        if i<449:
            nxt=read(i+1)
            filtered=combine(filtered,nxt,flow(raw,nxt))
        # Keep high contrast detail while suppressing isolated subpixel specks.
        median=cv2.medianBlur(filtered,3)
        filtered=cv2.addWeighted(filtered,.72,median,.28,0)
        writer.write(filtered)
        if i in [112,253,391]:
            cv2.imwrite(str(out/f'sample_{i}.png'),filtered)
            rows.append(np.hstack([cv2.resize(f,(480,242),interpolation=cv2.INTER_AREA) for f in [old,filtered]]))
        if i%15==0:print(i,flush=True)
        prev_raw=raw
    writer.release()
    before.release()
    header=np.full((32,960,3),30,'u1')
    for j,title in enumerate(['Previous','Refined + temporal filtering']):
        cv2.putText(header,title,(12+480*j,22),0,.57,(240,240,240),1,cv2.LINE_AA)
    cv2.imwrite(str(out/'compare.png'),np.vstack([header]+rows))
    videos=[cv2.VideoCapture(str(root/d/'drive.mp4')) for d in ['ellipsoids','clean_splats']]
    assert all(v.get(5)==30 for v in videos)
    for i in range(450):
        pair=[v.read()[1] for v in videos]
        assert all(a.shape==(h,w,3) for a in pair)
        if i and i%3==0 and i<440:
            m=flow(pair[0],last[0])
            motion.append([float(cv2.absdiff(cur,warp(prior,m))[10:-10,10:-10].mean()) for cur,prior in zip(pair,last)])
        last=pair
    assert not any(v.grab() for v in videos)
    stats=json.loads((out/'quality.json').read_text())
    stats['motion_residual']=np.mean(motion,0).tolist()
    print(stats)
    (out/'quality.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':run()
