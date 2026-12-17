"""Approximate road and verge reprojection for this shot only."""
from .street15_scene import *
from scipy.ndimage import distance_transform_edt
out=root/'restored'
out.mkdir(exist_ok=True)
forward=C[-1]-C[5]
forward/=np.linalg.norm(forward)
down=np.cross(forward,M[8:,0,:3].mean(0))
down/=np.linalg.norm(down)
right=np.cross(down,forward)
labels=np.load(root/'labels.npy')
# Keep mirrors and hands away from the texture pool.
for i in range(45):
    if i<4:mask[i]|=(y>135)&(x>170)
    mask[i]=cv2.dilate(mask[i].astype('u1'),np.ones((5,5),'u1'))>0
def geometry(i):
    r=rays@M[i,:,:3]
    a=r@down
    b=r@right
    offset=(C[i]-C[5])@right
    ground=(.29-(C[i]-C[5])@down)/np.maximum(a,.001)
    lateral=np.where(b>0,1.85-offset,.95+offset)/np.maximum(abs(b),.001)
    z=np.minimum(ground,np.minimum(lateral,25))
    z[(labels[i]==2)&~mask[i]]=80
    return r,z,ground<=lateral

def repair(i):
    r,z,road=geometry(i)
    use=mask[i]
    pts=C[i]+r[use]*z[use,None]
    stack=[]
    donors=[]
    for j in sorted(range(45),key=lambda j:abs(i-j)):
        if j==i:continue
        q=(pts-C[j])@M[j,:,:3].T@K.T
        uv=(q[:,:2]/np.maximum(q[:,2:],.01)).astype('f')
        u,v=np.rint(uv).astype(int).T
        inside=(u>=1)&(u<w-1)&(v>=1)&(v<h-1)&(q[:,2]>.08)
        k=np.flatnonzero(inside)
        k=k[~mask[j,v[k],u[k]]]
        if len(k)<20:continue
        sample=np.full((len(q),3),np.nan,'f')
        sample[k]=im[j,v[k],u[k]]
        stack.append(sample)
        donors.append(j)
    import warnings
    A=np.stack(stack)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        median=np.nanmedian(A,axis=0)
    distance=np.max(abs(A-median),axis=2)
    agreement=(distance<35).sum(0)
    best=np.argmin(np.nan_to_num(distance,nan=1000)+np.arange(len(A))[:,None]*.65,axis=0)
    color=A[best,np.arange(len(best))]
    got=np.isfinite(color[:,0])
    # Use a patch from the visible pavement for unsupported pixels.
    image=im[i].copy()
    available=np.zeros_like(use)
    available[use]=got
    image[available]=color[got].astype('u1')
    residual=use&~available
    base=im[14,136:166,247:309]
    # A reflected tile in ground coordinates preserves texture along the route.
    local=pts-C[5]
    U=np.mod((local@right)*110,122)
    V=np.mod((local@forward)*100,58)
    samples=base[np.minimum(V,58-V).astype(int),np.minimum(U,122-U).astype(int)]
    image[residual]=samples[~got]
    provenance=np.zeros_like(x,'u1')
    provenance[use]=np.where(agreement>=2,1,np.where(got,2,3))
    # Retain detail while softening transitions at the replacement boundary.
    smooth=cv2.bilateralFilter(image,5,28,3)
    image[use]=smooth[use]
    cv2.imwrite(str(out/f'{i:03}.png'),image)
    np.savez_compressed(out/f'{i:03}.npz',source=provenance,donor=np.where(got,np.array(donors)[best],-1))
    return image,provenance
if __name__=='__main__':
    images=[];stats=[]
    for i in range(45):
        img,flags=repair(i)
        images.append(img)
        stats.append(np.bincount(flags.ravel(),minlength=4))
    print(np.sum(stats,axis=0))
    cv2.imwrite(str(out/'sheet.jpg'),np.vstack([np.hstack([im[i],images[i]]) for i in [0,5,13,28,38,43]]))
