"""Refine the saved ellipsoids at playback resolution with edge-aware regularization."""
from . import street15_ellipsoids as s
import torch,cv2,numpy as np,pycolmap,json
from pathlib import Path
src=s.dest
out=src.parent/'clean_splats'
out.mkdir(exist_ok=True)
s.dest=out
s.w*=2;s.h*=2
s.intr[:2]*=2
s.intr[:2,2]+=.5
def load(path):
    data=np.frombuffer(path.read_bytes().split(b'end_header\n')[1],'<f4').reshape(-1,17).copy()
    assert np.isfinite(data).all()
    s.base=s.tensor(data[:,:3])
    s.delta=torch.zeros_like(s.base)
    s.unit=s.tensor(np.exp(data[:,10:13]))
    s.logscale=torch.zeros_like(s.base)
    s.rot=s.tensor(data[:,13:])
    s.alpha=s.tensor(data[:,9:10])
    s.rgb=torch.logit(s.tensor(.5+.28209479*data[:,6:9]),eps=.00001)
def references():
    m=pycolmap.Reconstruction(s.root/'model/aligned')
    camera=next(iter(m.cameras.values()))
    y,x=np.indices((s.h,s.w))
    r=np.stack([x,y,np.ones_like(x)],2)@np.linalg.inv(s.intr.cpu().numpy()).T
    uv=(camera.img_from_cam(r.reshape(-1,3)).reshape(s.h,s.w,2)-.5).astype('f')
    for i in range(45):
        raw=cv2.imread(str(s.root/'frames'/f'{i:03}.jpg'))
        ref=cv2.remap(raw,uv,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        valid=cv2.resize((~s.mask[i]).astype('u1'),(s.w,s.h),interpolation=cv2.INTER_NEAREST)>0
        sky=cv2.resize((s.labels[i]==2).astype('u1'),(s.w,s.h),interpolation=cv2.INTER_NEAREST)>0
        fill=cv2.resize(s.images[i][:,:,::-1],(s.w,s.h))
        # Suppress texture copied across occlusions.
        ref[~valid]=cv2.GaussianBlur(fill,(0,0),2)[~valid]
        yield ref,valid,sky

def stats(pred,ref,valid,sky):
    def gray(img):return cv2.cvtColor(img,cv2.COLOR_BGR2GRAY).astype('f')
    a,b=gray(pred),gray(ref)
    g=lambda im:np.stack([cv2.Sobel(im,-1,1,0),cv2.Sobel(im,-1,0,1)],2)
    flat=valid&sky&(np.linalg.norm(g(b),axis=2)<15)
    return [float(cv2.absdiff(pred,ref)[valid].mean()),float(abs(g(a)-g(b))[valid].mean()),float(abs(a-cv2.GaussianBlur(a,(0,0),1.2))[flat].mean())]

def train():
    checkpoint=src/'splats.ply'
    if not checkpoint.exists():checkpoint=out/'splats.ply'
    load(checkpoint)
    refs=list(references())
    target=s.tensor(np.stack([a[:,:,::-1] for a,b,c in refs]))/255
    valid=s.tensor(np.stack([b for a,b,c in refs]))
    sky=s.tensor(np.stack([c for a,b,c in refs]))
    params=(s.delta,s.logscale,s.rot,s.alpha,s.rgb)
    opt=torch.optim.Adam([dict(params=[v.requires_grad_()],lr=lr) for v,lr in zip(params,[.004,.007,.003,.018,.021])],fused=True)
    best=np.inf
    for step in range(586):
        if step%39==0:
            with torch.no_grad():
                tests=[]
                for i in s.test:
                    a=(s.render(i).cpu().numpy()[:,:,::-1]*255).clip(0,255).astype('u1')
                    tests.append(stats(a,*refs[i]))
                m=np.mean(tests,0)
                print(step,m,flush=True)
                score=m[0]+.15*m[1]+m[2]
                if score<best:
                    best=score
                    s.export(step)
            order=s.rng.permutation(s.train)
        if step==585:break
        if step==390:
            for g in opt.param_groups:g['lr']*=.3
        i=int(order[step%39])
        opt.zero_grad()
        pred=s.render(i)
        diff=pred-target[i]
        loss=((diff.square()+.00006).sqrt().mean(2)*(.16+.84*valid[i])).mean()
        for axis in [0,1]:
            d=pred.diff(dim=axis)
            truth=target[i].diff(dim=axis)
            smooth=(.15+.8*sky[i]+.35*(1-valid[i])).narrow(axis,0,d.shape[axis])
            loss=loss+(.12*(d-truth).abs().mean(2)+smooth*torch.exp(-25*truth.abs().mean(2))*d.abs().mean(2)).mean()
        loss.backward()
        opt.step()
        with torch.no_grad():
            s.delta.clamp_(-.5,.5)
            s.logscale.clamp_(-.7,.7)
if __name__=='__main__':train()
