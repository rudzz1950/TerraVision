import cv2,numpy as np,json
def compare(p, labels=None):
    by_class=np.zeros((256,2),int)
    v=json.loads((p/'poses.json').read_text())['views']
    K=np.array([a['K'] for a in v])
    M=np.array([a['world_to_camera'] for a in v])
    centers=-np.einsum('nji,nj->ni',M[:,:,:3],M[:,:,3])
    assert np.ptp(centers.reshape(6,14,3),axis=0).max()<1e-4
    d=np.load(p/'sequence.npz')
    D=d['depth'][...,0]*np.load(p/'registration.npz')['scale']
    conf=d['depth_conf']
    good=(conf>np.percentile(conf,25,axis=(1,2))[:,None,None])&np.stack([cv2.imread(str(p/a['mask']),0)==0 for a in v])
    tested=matched=0
    for i in range(84):
        y,x=np.where(good[i])
        pts=(np.c_[x,y,np.ones(len(x))]@np.linalg.inv(K[i]).T*D[i,y,x,None]-M[i,:,3])@M[i,:,:3]
        for j in [i+2,i+3]:
            if j//14!=i//14:continue
            q=(pts@M[j,:,:3].T+M[j,:,3])@K[j].T
            u,w=np.rint(q[:,:2]/np.maximum(q[:,2:],.01)).astype(int).T
            k=np.where((q[:,2]>.1)&(u>=0)&(u<308)&(w>=0)&(w<308))[0]
            k=k[good[j,w[k],u[k]]]
            tested+=len(k)
            matched+=int((abs(D[j,w[k],u[k]]-q[k,2])<=.15).sum())
            if labels is not None:
                cls=labels[i,y[k],x[k]]
                passed=abs(D[j,w[k],u[k]]-q[k,2])<=.15
                by_class[:,0]+=np.bincount(cls[passed],minlength=256)
                by_class[:,1]+=np.bincount(cls,minlength=256)
    if labels is not None:
        return dict(overall=[matched,tested,matched/tested],classes={key:by_class[idx].tolist() for key,idx in dict(building=1,road=6,pavement=11,tree=4).items()})
    return [matched,tested,matched/tested]
