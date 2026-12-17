"""Optimize ellipsoidal Gaussians on the motorcycle clip, with disjoint RGB evaluation views."""
from alpha_cuda import Draw,torch
from .street15_restore import *
from scipy.spatial import cKDTree
import time
dest=root/'ellipsoids'
dest.mkdir(exist_ok=True)
test=[4,11,18,25,32,39]
train=[i for i in range(45) if i not in test]
rng=np.random.default_rng(42)
def tensor(a):
    return torch.as_tensor(np.ascontiguousarray(a),device='cuda',dtype=torch.float32)
images=np.array([cv2.imread(str(root/'blended'/f'{i:03}.png'))[:,:,::-1] for i in range(45)])
target=tensor(images)/255
weight=tensor(np.where(mask,.28,1.))
cam=tensor(M)
intr=tensor(K)
def init():
    sparse=np.asarray(trimesh.load(p/'sparse.ply',process=False).vertices)
    points=[];scales=[];colors=[]
    for i in train:
        r,z,ground=geometry(i)
        q=(sparse-C[i])@M[i,:,:3].T@K.T
        uv=q[:,:2]/q[:,2:]
        inside=(q[:,2]>.32)&(uv[:,0]>0)&(uv[:,0]<w-1)&(uv[:,1]>0)&(uv[:,1]<h-1)
        ids=np.flatnonzero(inside)
        u,v=np.rint(uv[ids]).astype(int).T
        ids=ids[~mask[i,v,u]]
        sky=labels[i]==2
        z[sky]=80/np.linalg.norm(r[sky],axis=1)
        edge=cv2.Sobel(cv2.cvtColor(images[i],cv2.COLOR_RGB2GRAY),cv2.CV_32F,1,0)
        prob=np.where(sky,.012,np.where(mask[i],.019,.036))+.05*(abs(edge)>45)
        use=rng.random(z.shape)<prob
        d=z[use]
        dis,ind=cKDTree(uv[ids]).query(np.stack([x[use],y[use]],1),k=4)
        good=(dis[:,0]<16)&~sky[use]&~mask[i][use]&(~ground[use]|(labels[i][use]!=6))
        d[good]=np.median(q[ids[ind[good]],2],axis=1)
        points.append(C[i]+r[use]*d[:,None])
        scales.append(d[:,None]/K[0,0])
        colors.append(images[i][use])
    return tensor(np.vstack(points)),tensor(np.vstack(scales)),tensor(np.vstack(colors))/255

def render(i):
    R=cam[i,:,:3]
    q=(base+delta*unit)@R.T+cam[i,:,3]
    uv=q[:,:2]/q[:,2:].clamp_min(.01)
    pixel=uv*intr.diagonal()[:2]+intr[:2,2]
    idx=torch.where((q[:,2]>.06)&(pixel[:,0]>-20)&(pixel[:,0]<w+20)&(pixel[:,1]>-20)&(pixel[:,1]<h+20))[0]
    z=q[idx,2]
    qw,a,b,c=torch.nn.functional.normalize(rot[idx]).unbind(1)
    T=torch.stack([1-2*(b*b+c*c),2*(a*b-c*qw),2*(a*c+b*qw),2*(a*b+c*qw),1-2*(a*a+c*c),2*(b*c-a*qw),2*(a*c-b*qw),2*(b*c+a*qw),1-2*(a*a+b*b)],1).reshape(-1,3,3)
    axes=(R@T)*(unit[idx]*logscale[idx].clamp(-3,2).exp())[:,None,:]
    J=(axes[:,:2]-uv[idx,:,None]*axes[:,2:])*intr.diagonal()[:2,None]/z[:,None,None]
    A=(J[:,0]**2).sum(1)+.16
    B=(J[:,0]*J[:,1]).sum(1)
    D=(J[:,1]**2).sum(1)+.16
    det=(A*D-B**2).clamp_min(.0001)
    conic=torch.stack([D,-B,A],1)/det[:,None]
    params=torch.cat([pixel[idx],conic,alpha[idx].sigmoid().clamp(.001,.995),rgb[idx].sigmoid()],1)
    pred=Draw.apply(params,z.detach(),(3.2*torch.maximum(A,D).sqrt()).clamp_max(max(h,w) if w>384 else 24).detach(),h,w)
    return pred
def optimize():
    return torch.optim.Adam([dict(params=[v],lr=l) for v,l in zip((delta,rot,logscale,rgb,alpha),(.038,.012,.024,.058,.041))],fused=True)
def export(step):
    vals=torch.cat([base+delta*unit,torch.zeros_like(base),(rgb.sigmoid()-.5)/.28209479,alpha,unit.log()+logscale.clamp(-3,2),torch.nn.functional.normalize(rot)],1)
    assert torch.isfinite(vals).all()
    with (dest/'splats.ply').open('wb') as f:
        f.write(f'ply\nformat binary_little_endian 1.0\nelement vertex {len(vals)}\n'.encode())
        for name in 'x y z nx ny nz f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3'.split():
            f.write(f'property float {name}\n'.encode())
        f.write(b'end_header\n')
        vals.cpu().numpy().astype('<f4').tofile(f)
    print('saved',len(vals),step,flush=True)
def evaluate(step,allviews=False):
    errors=[[],[]]
    for i in range(45) if allviews else test:
        prediction=(render(i).cpu().numpy()[:,:,::-1]*255).clip(0,255).astype('u1')
        cv2.imwrite(str(dest/f'view_{i:02}.png'),prediction)
        if i in test:
            baseline=root/'display_splats'/f'view_{i:02}.png'
            previous=cv2.resize(cv2.imread(str(baseline)),(w,h)) if baseline.exists() else None
            for j,img in enumerate([previous,prediction]):
                if img is None:continue
                errors[j].append(cv2.absdiff(img,im[i])[~mask[i]].mean())
    metrics=[float(np.mean(e)) if e else None for e in errors]
    print('validation',step,metrics,flush=True)
    return metrics[1]
if __name__=='__main__':
    base,unit,color=init()
    print('init',len(base),flush=True)
    delta=torch.zeros_like(base).requires_grad_()
    logscale=torch.zeros_like(base).requires_grad_()
    rot=torch.zeros((len(base),4),device='cuda');rot[:,0]=1;rot.requires_grad_()
    alpha=torch.full_like(unit,-.3,requires_grad=True)
    rgb=torch.logit(color,eps=.02).requires_grad_()
    opt=optimize()
    score=torch.zeros_like(unit[:,0])
    start=time.time()
    best=1e6
    for step in range(1170):
        if step%len(train)==0:order=rng.permutation(train)
        i=int(order[step%len(train)])
        opt.zero_grad()
        pred=render(i)
        diff=pred-target[i]
        loss=(diff.abs().mean(2)*weight[i]).mean()
        loss=loss+.09*sum(diff.diff(dim=k).abs().mean() for k in [0,1])
        loss.backward()
        with torch.no_grad():
            score+=delta.grad.norm(dim=1)
            opt.step()
            if step in [233,545]:
                pick=score.topk(22000).indices
                offset=torch.randn_like(base[pick])*.45
                base=torch.cat([base,base[pick]+unit[pick]*offset])
                unit=torch.cat([unit,unit[pick]])
                logscale[pick]-=.2
                delta,rot,logscale,rgb,alpha=[torch.cat([v,v[pick]]).requires_grad_() for v in (delta,rot,logscale,rgb,alpha)]
                score=torch.zeros_like(unit[:,0])
                opt=optimize()
            if step==858:
                for g in opt.param_groups:g['lr']*=.35
            if step in [0,38,194,389,779,1169]:
                print('step',step,loss.item(),time.time()-start,flush=True)
                e=evaluate(step)
                if e<best:
                    best=e
                    export(step)
                    for k in range(45):
                        img=(render(k).cpu().numpy()[:,:,::-1]*255).clip(0,255).astype('u1')
                        cv2.imwrite(str(dest/f'best_{k:02}.png'),img)
