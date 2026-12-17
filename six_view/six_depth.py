"""Joint optimisation of smooth log depth corrections across time and rig faces."""
from .six_stage import *
from scipy.sparse import coo_matrix,eye
from scipy.sparse.linalg import spsolve
L=6
n=84*L*L
def weights(i,x,y):
    u=x*(L-1)/307;v=y*(L-1)/307
    a=np.minimum(u.astype(int),L-2);b=np.minimum(v.astype(int),L-2)
    u-=a;v-=b
    return (i*L*L+b*L+a)[:,None]+[0,1,L,L+1],np.stack([(1-u)*(1-v),u*(1-v),(1-u)*v,u*v],1)
def adjust():
    conf=np.load(root/'sequence.npz')['depth_conf']
    mask=np.stack([cv2.imread(str(root/v['mask']),0)==0 for v in views])
    mask&=(conf>np.percentile(conf,25,axis=(1,2))[:,None,None])&(D>0)
    ids=np.arange(n).reshape(84,L,L)
    links=np.concatenate([np.stack([ids[:,:-1].ravel(),ids[:,1:].ravel()],1),np.stack([ids[:,:,:-1].ravel(),ids[:,:,1:].ravel()],1)])
    G=coo_matrix((np.tile([1.,-1.],len(links)),(np.arange(len(links)).repeat(2),links.ravel())),shape=(len(links),n)).tocsr()
    prior=2*eye(n)+12*G.T@G
    z=D.copy();par=np.zeros(n)
    stage='six_refined' if '--refine' in sys.argv else 'six_joint'
    for iteration in range(10 if '--refine' in sys.argv else 5):
        step=iteration%6
        rows=[];targets=[];coef=[];pairs=np.zeros((6,6),int)
        for i in idx:
            y,x=np.where(mask[i]&(X%6==step)&(Y%6==step))
            ray=rays[y,x]@mat[i]
            for j in idx[(abs(idx%14-i%14)<=1)&(idx!=i)]:
                direction=ray@mat[j].T
                q=(direction*z[i,y,x,None]+(center[i]-center[j])@mat[j].T)@K.T
                u,v=np.rint(q[:,:2]/np.maximum(.01,q[:,2:])).astype(int).T
                k=np.where((q[:,2]>.2)&(u>=0)&(u<308)&(v>=0)&(v<308))[0]
                k=k[mask[j,v[k],u[k]]]
                if not len(k):continue
                r=np.log(q[k,2]/z[j,v[k],u[k]])
                keep=abs(r)<.38
                k=k[keep];r=r[keep]
                if not len(k):continue
                a,w=weights(i,x[k],y[k]);b,h=weights(j,u[k],v[k])
                deriv=direction[k,2]*z[i,y[k],x[k]]/q[k,2]
                robust=(1+(r/.065)**2)**(-.25)
                rows.append(np.c_[a,b]);targets.append(-r*robust)
                coef.append(np.c_[w*deriv[:,None],-h]*robust[:,None])
                pairs[i//14,j//14]+=len(k)
        b=np.concatenate(targets)
        J=coo_matrix((np.vstack(coef).ravel(),(np.arange(len(b)).repeat(8),np.vstack(rows).ravel())),shape=(len(b),n)).tocsr()
        par=np.clip(par+.8*spsolve(J.T@J+prior,J.T@b-prior@par),-.32,.32)
        for i in idx:
            grid=par.reshape(84,L,L)[i]
            z[i]=D[i]*np.exp(cv2.remap(grid,(X*(L-1)/307).astype('f'),(Y*(L-1)/307).astype('f'),cv2.INTER_LINEAR))
        print(step,len(b),pairs.sum(1),np.median(abs(par)),flush=True)
    assert (pairs.sum(1)>0).all()
    export(stage,z)
    np.savez(base/stage/'corrections.npz',log_grid=par.reshape(84,L,L),links=pairs)
if __name__=='__main__':adjust()
