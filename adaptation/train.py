"""Local head adaptation. These are weak region labels, not ground truth."""
from .prepare import out,scenes,getmap
from fusion.maps import taxonomy
import torch,numpy as np,json,cv2
from scipy.special import softmax
from scipy.optimize import minimize_scalar

def train():
    torch.set_num_threads(3)
    ds=[dict(np.load(out/(s+'.npz'))) for s in scenes]
    for d in ds:
        _,j=np.unique(d['ids'],return_inverse=True)
        bit=np.zeros(j.max()+1,int)
        np.bitwise_or.at(bit,j,1<<d['fold'])
        good=(d['fold']>0)&((bit[j]&14)==(1<<d['fold']))
        ix=np.where(good)[0]
        ix=ix[np.argsort(-d['views'][ix].astype(int))]
        keep=ix[np.unique(j[ix],return_index=True)[1]]
        d['use']=np.zeros(len(j),int)
        d['use'][keep]=d['fold'][keep]
    X,Y,R,V,S=[np.concatenate([d[k] for d in ds]) for k in ('features','target','rgb','views','use')]
    init=np.load(out/'init.npz')
    W,B=[torch.tensor(init[k],dtype=torch.float32) for k in ('w','b')]
    model=torch.nn.Linear(72,15)
    model.load_state_dict(dict(weight=W,bias=B))
    t=S==1
    x=torch.tensor(X[t]);y=torch.tensor(Y[t].astype(np.int64))
    opt=torch.optim.Adam(model.parameters(),lr=.006)
    for _ in range(90):
        loss=torch.nn.functional.cross_entropy(model(x),y+1,reduction='none')
        obj=sum(loss[y==k].mean() for k in (1,2,3))/3+.01*((model.weight-W)**2).sum()
        opt.zero_grad();obj.backward();opt.step()
    torch.save(model.state_dict(),out/'head.pt')
    def grouped(z):return softmax(z,axis=1)@np.eye(7,dtype='f')[taxonomy]
    base=grouped(X@W.numpy().T+B.numpy())
    tuned=grouped(model(torch.tensor(X)).detach().numpy())
    def scale(p,T):return softmax(np.log(p.clip(1e-8))/T,axis=1)
    def metrics(p,mask):
        a=p[mask];b=Y[mask]
        return dict(n=len(b),recall=[float((a[b==k].argmax(1)==k).mean()) if (b==k).any() else None for k in (1,2,3)],
                    nll=float(-np.log(a[np.arange(len(b)),b].clip(1e-8)).mean()) if len(b) else None)
    def fit(p,m):
        return float(minimize_scalar(lambda T:-np.log(scale(p[m],T)[np.arange(m.sum()),Y[m]].clip(1e-8)).mean(),bounds=(.5,5),method='bounded').x) if m.any() else 1.
    # Fit only the calibration split
    tp=fit(tuned,S==2);tr=fit(R,(S==2)&(V>0))
    point=scale(tuned,tp);rgb=scale(R,tr)
    fused=np.where((V>0)[:,None],(point+rgb)/2,point)
    report=dict(point_T=tp,rgb_T=tr,fold_counts=[np.bincount(Y[S==i],minlength=4).tolist()[1:] for i in (1,2,3)])
    for key,p in dict(base=base,tuned=tuned,point=point,rgb_raw=R,rgb=rgb,fused=fused).items():
        report[key]=metrics(p,(S==3)&((V>0) if key.startswith('rgb') else True))
    print(report)
    (out/'metrics.json').write_text(json.dumps(report,indent=2))
    palette=np.array([[34,30,28],[210,210,210],[60,145,203],[67,175,78],[84,70,221],[35,95,15],[230,130,30]],'u1')
    i=0
    for scene,d in zip(scenes,ds):
        a=getmap(scene);y,x=d['y'],d['x'];n=len(y)
        # Keep local classifier confined to reviewed street corridor or soil/green cover.
        xy=a['origin']+np.c_[x,y]*a['cell']
        domain=((abs(xy[:,1]+21.8)<1.45)&(abs(xy[:,0]+37)<4)) if scene=='outdoor' else np.isin(a['lite'][y,x],[2,3])
        p=np.where(domain[:,None],fused[i:i+n],base[i:i+n]);i+=n
        g=a['geometric'];label=np.zeros_like(g);score=np.zeros(g.shape,'f')
        label[y,x]=p.argmax(1);score[y,x]=p.max(1)
        cost=np.full(g.shape,np.inf,'f')
        cost[y,x]=p@np.array([3,0,1,2,6,5,8])+1-a['quality'][y,x]
        cost[g!=1]=np.inf
        np.savez_compressed(out/(scene+'_map.npz'),label=label,score=score,cost=cost,**{k:a[k] for k in ('height','geometric','origin','cell')})
        review=a['source_rgb'][:,:,::-1].copy()
        for k,c in enumerate([(255,255,0),(255,0,255),(0,255,255)],1):
            mask=d['fold']==k
            review[y[mask],x[mask]]=(review[y[mask],x[mask]]*.5+np.array(c)*.5)
        arr=np.hstack([review[::-1],palette[a['lite'][::-1]],palette[label[::-1]]])
        cv2.imwrite(str(out/(scene+'.png')),arr)
if __name__=='__main__':train()
