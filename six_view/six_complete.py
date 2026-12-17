"""Appearance completion only. Never write synthetic points to the road map."""
import json
import cv2
import numpy as np
import trimesh
from .six_faces import faces, out

p=out.parent/'six_refined'
dest=p/'completion'
dest.mkdir(exist_ok=True)
views=json.loads((p/'poses.json').read_text())['views']
K=np.array(views[0]['K'])
M=np.array([v['world_to_camera'] for v in views])
data=np.load(p/'sequence.npz')
Z=(data['depth'][...,0]*np.load(p/'registration.npz')['scale']).astype('f')
conf=data['depth_conf']
Y,X=np.indices(Z.shape[1:])
rays=np.stack([X,Y,np.ones_like(X)],2)@np.linalg.inv(K).T
labels=np.concatenate([np.load(out/f/'full_labels.npy') for f in faces])
rgb=np.stack([cv2.resize(cv2.imread(str(out/v['face']/('%02d.png'%v['time']))),(308,308),interpolation=cv2.INTER_AREA) for v in views])
assert rgb.shape[1:3]==Z.shape[1:]
original=np.stack([cv2.imread(str(p/v['mask']),0)>0 for v in views])
dynamic=np.isin(labels,[12,20,76,80,83,102,103,116,126,127])
holes=np.stack([cv2.morphologyEx(a.astype('u1'),cv2.MORPH_CLOSE,np.ones((7,7),'u1')) for a in dynamic])
holes=np.stack([cv2.dilate(a,np.ones((11,11),'u1'))>0 for a in holes])
# Exclude the sky. Treat known rig footprints as occlusions.
holes|=original&(labels!=2)
holes&=labels!=2
holes[70:] |= ((abs(X-151)<24)&(Y>38)) | ((X<55)&(Y>28)&(Y<205))
holes[70:] |= ((X>195)&(X<270)&(Y<110))
valid=~(holes|original)&(labels!=2)&np.isfinite(Z)&(Z>.1)
clean=valid.copy()
for i,z in enumerate(Z):
    med=cv2.medianBlur(z,5)
    clean[i]&=(abs(z-med)<.08*med)&(conf[i]>np.percentile(conf[i],25))&(z<np.percentile(z,95))
    rgb[i]=cv2.addWeighted(rgb[i],1.22,cv2.GaussianBlur(rgb[i],(5,5),1),-.22,0)

def world(i,mask,z):
    return (rays[mask]*z[mask,None]-M[i,:,3])@M[i,:,:3]

def recover(i):
    # One nearest visible sample per time, then require agreement across times.
    depths=np.full((7,308*308),np.inf,'f')
    colors=np.zeros((7,308*308,3),'u1')
    for j in range(len(views)):
        dt=j%14-i%14
        if abs(dt)>3 or j==i:continue
        a=clean[j]
        q=(world(j,a,Z[j])@M[i,:,:3].T+M[i,:,3])@K.T
        u,v=np.rint(q[:,:2]/np.maximum(q[:,2:],.1)).astype(int).T
        k=np.flatnonzero((q[:,2]>.1)&(u>=0)&(v>=0)&(u<308)&(v<308))
        k=k[holes[i,v[k],u[k]]]
        if not len(k):continue
        ix=v[k]*308+u[k]
        d=depths[dt+3]
        np.minimum.at(d,ix,q[k,2].astype('f'))
        use=d[ix]==q[k,2].astype('f')
        colors[dt+3,ix[use]]=rgb[j][a][k[use]]
    votes=np.zeros_like(depths,dtype='u1')
    for d in depths:
        votes+=np.isfinite(d)&(np.abs(depths-np.where(np.isfinite(d),d,0))<np.maximum(.15,.06*d))
    best=votes.argmax(0),np.arange(308*308)
    ok=(votes[best]>=2).reshape(308,308)
    return ok,depths[best].reshape(308,308),colors[best].reshape(308,308,3)

def pavement(i,im,z,state):
    # Inverse camera depth is affine on a plane. Reject unstable plane fits.
    down=i>=70
    road=clean[i] & ((labels[i]==6) if not down else (Y<85))
    if road.sum()<120:return 0
    A=rays[road]
    b=1/Z[i][road]
    keep=np.ones(len(b),bool)
    for _ in range(4):
        if keep.sum()<100:return 0
        coeff=np.linalg.lstsq(A[keep],b[keep],rcond=None)[0]
        residual=abs(A@coeff-b)/b
        keep=residual<max(.08,2*np.median(residual))
    if np.median(residual)>.18:return 0
    estimate=rays@coeff
    use=(state==3)&(estimate>np.percentile(b,2)*.8)&(estimate<np.percentile(b,98)*1.6)
    if not down:
        use&=(Y>=np.percentile(Y[road],25))&(cv2.distanceTransform((~road).astype('u1'),2,5)<90)
    z[use]=1/estimate[use]
    # Mirror nearby measured texture only for display; retain synthetic tag.
    from scipy.ndimage import distance_transform_edt
    _,(y,x)=distance_transform_edt(~road,return_indices=True)
    u=np.clip(2*x-X,0,307)
    v=np.clip(2*y-Y,0,307)
    if down:
        # Reflect a clean pavement patch instead of stretching one edge.
        size=40
        density=cv2.boxFilter(road.astype('f'),-1,(size,size),borderType=cv2.BORDER_CONSTANT)
        cy,cx=np.unravel_index(density.argmax(),density.shape)
        if density[cy,cx]>.94:
            u=np.clip(cx-size//2+np.minimum(X%80,79-X%80),0,307)
            v=np.clip(cy-size//2+np.minimum(Y%80,79-Y%80),0,307)
    sample=im[y,x].copy()
    good=road[v,u]
    sample[good]=im[v[good],u[good]]
    im[use]=cv2.GaussianBlur(sample,(3,3),.65)[use]
    return int(use.sum())

def complete(dest=dest, project=recover):
    dest.mkdir(exist_ok=True)
    planar=0
    counts=np.zeros(4,int)
    points=[];colors=[];sources=[];origins=[]
    for i,v in enumerate(views):
        ok,d,c=project(i)
        state=np.zeros_like(labels[i])
        state[valid[i]]=1
        state[ok]=2
        im=rgb[i].copy()
        z=Z[i].copy()
        im[ok]=c[ok];z[ok]=d[ok]
        known=state>0
        if known.any():
            inv=np.zeros_like(z)
            inv[known]=1/z[known]
            missing=(~known).astype('u1')
            im[~known]=0
            im=cv2.inpaint(im,missing,4,cv2.INPAINT_NS)
            filled=cv2.inpaint(inv,missing,5,cv2.INPAINT_NS)
            state[holes[i]&~ok]=3
            z[state==3]=1/np.clip(filled[state==3],inv[known].min(),inv.max())
        planar+=pavement(i,im,z,state)
        im[state==0]=0;z[state==0]=0
        assert np.isfinite(z).all() and (z[state>0]>0).all()
        assert not np.any((state==1)&original[i])
        counts+=np.bincount(state.ravel(),minlength=4)
        np.savez(dest/f'{i:02}.npz',depth=z,source=state)
        cv2.imwrite(str(dest/v['name']),im)
        if i%14==8:
            cv2.imwrite(str(dest/f'compare_{i}.jpg'),np.hstack([rgb[i]*(~original[i])[...,None],im,np.array([[0,0,0],[90,90,90],[50,200,40],[0,155,255]],'u1')[state]]))
        # Sparse visual cloud, with each point traceable to its source pixel.
        take=(clean[i]|(state>=2))&(X%2==0)&(Y%2==0)
        points.append(world(i,take,z));colors.append(im[take][:,::-1])
        sources.append(state[take]);origins.append(np.column_stack((np.full(take.sum(),i),Y[take],X[take])))
    trimesh.PointCloud(np.vstack(points),colors=np.vstack(colors)).export(dest/'appearance.ply')
    np.savez(dest/'provenance.npz',source=np.concatenate(sources),view_y_x=np.vstack(origins))
    stats=dict(zip(['unknown','observed','reprojected','synthetic'],counts.tolist()))
    stats.update(planar=planar,filtered=int((valid&~clean).sum()),expanded_mask=int((holes&~original).sum()))
    print(stats)
    (dest/'stats.json').write_text(json.dumps(stats,indent=2))

if __name__=='__main__':complete()
