"""Compare adjacent views using relative camera-depth residuals, independent of scale."""
import numpy as np,cv2,json
from pathlib import Path

def evaluate(p):
    a=np.load(p/'sequence.npz')
    Z=a['depth'][...,0];K=a['intrinsic'];P=a['extrinsic'];conf=a['depth_conf']
    masks=np.array([cv2.imread(str(p/f'{i:02}.png'),0)==0 for i in range(len(Z))])
    valid=masks&(conf>np.percentile(conf,25,axis=(1,2))[:,None,None])&(Z>0)
    h,w=Z.shape[1:]
    stats=[]
    for i in range(len(Z)-1):
        j=i+1
        y,x=np.where(valid[i])
        points=np.c_[x,y,np.ones(len(x))]@np.linalg.inv(K[i]).T*Z[i,y,x,None]
        world=(points-P[i,:,3])@P[i,:,:3]
        q=(world@P[j,:,:3].T+P[j,:,3])@K[j].T
        z=q[:,2]
        u,v=np.rint(q[:,:2]/np.maximum(z[:,None],1e-6)).astype(int).T
        k=np.where((z>0)&(u>=0)&(u<w)&(v>=0)&(v<h))[0]
        k=k[valid[j,v[k],u[k]]]
        residual=np.abs(Z[j,v[k],u[k]]/z[k]-1)
        stats.append([i,len(x),len(k),int((residual<.05).sum())])
    np.savetxt(p/'pairs.csv',stats,delimiter=',',fmt='%d',header='pair,valid,projected,within_5_percent')
    _,n,seen,matched=np.sum(stats,0)
    print(p,n,seen,matched,matched/seen)
if __name__=='__main__':
    for name in ['street','continuous','ride360']:
        p=Path('runs/india')/name
        if (p/'poses.json').exists():evaluate(p)
