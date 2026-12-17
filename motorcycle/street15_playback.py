from . import street15_ellipsoids as s
from scipy.spatial.transform import Rotation,Slerp
import cv2,torch,json,numpy as np
d=s.dest
data=np.frombuffer((d/'splats.ply').read_bytes().split(b'end_header\n')[1],'<f4').reshape(-1,17)
assert np.isfinite(data).all()
s.base=s.tensor(data[:,:3].copy())
s.delta=torch.zeros_like(s.base)
s.unit=s.tensor(np.exp(data[:,10:13]))
s.logscale=torch.zeros_like(s.base)
s.rot=s.tensor(data[:,13:].copy())
s.alpha=s.tensor(data[:,9:10].copy())
s.rgb=torch.logit(s.tensor(.5+.28209479*data[:,6:9]),eps=.00001)
def frame(i):
    return (s.render(i).cpu().numpy()[:,:,::-1]*255).clip(0,255).astype('u1')
def metrics(a,b,m):
    def edges(x):
        y=cv2.cvtColor(x,cv2.COLOR_BGR2GRAY)
        return np.stack([cv2.Sobel(y,cv2.CV_32F,k,1-k) for k in (0,1)],2)
    return [float(cv2.absdiff(a,b)[m].mean()),float(abs(edges(a)-edges(b))[m].mean())]
report=[]
rows=[]
for i in s.test:
    new=frame(i)
    ref=cv2.imread(str(d/f'best_{i:02}.png'))
    assert cv2.absdiff(new,ref).mean()<.1
    old=cv2.resize(cv2.imread(str(s.root/'display_splats'/f'view_{i:02}.png')),(s.w,s.h))
    report.append([metrics(a,s.im[i],~s.mask[i]) for a in [old,new]])
    if i in [11,25,39]:rows.append(np.hstack([old,new]))
header=np.full((32,2*s.w,3),28,'u1')
for k,title in enumerate(['Previous render','Optimized Gaussian render']):
    cv2.putText(header,title,(k*s.w+10,22),0,.55,(244,244,244),1,cv2.LINE_AA)
cv2.imwrite(str(d/'comparison.png'),np.vstack([header]+rows))
stats=dict(centers=len(data),indices=s.test,mae_sobel=np.mean(report,0).tolist(),per_view=report)
print(stats,flush=True)
(d/'metrics.json').write_text(json.dumps(stats,indent=2))
t=np.minimum(np.arange(450)/10,44)
R=Slerp(np.arange(45),Rotation.from_matrix(s.M[:,:,:3]))(t).as_matrix()
c=np.stack([np.interp(t,np.arange(45),x) for x in s.C.T],1)
s.cam=s.tensor(np.concatenate([R,-R@c[:,:,None]],2))
s.w*=2;s.h*=2
s.intr[:2]*=2
s.intr[:2,2]+=.5
writer=cv2.VideoWriter(str(d/'drive.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),30,(s.w,s.h))
assert writer.isOpened()
for i in range(450):
    a=frame(i)
    if i in [112,253,391]:cv2.imwrite(str(d/f'sample_{i}.png'),a)
    writer.write(a)
writer.release()
v=cv2.VideoCapture(str(d/'drive.mp4'))
count=0
while v.grab():count+=1
assert count==450 and v.get(5)==30
print('verified',count)
