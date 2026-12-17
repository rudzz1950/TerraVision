from fusion.rgb import *
import trimesh,splat
import sys
extended='--extended' in sys.argv
local="--continuous" in sys.argv
p=Path("runs/india/continuous") if local else Path("runs/india")/("street" if extended else "pilot")
ride='--ride360' in sys.argv
if ride:p=Path('runs/india/ride360')
d=np.load(p/'sequence.npz')
ims=(255*d['images'].transpose(0,2,3,1)).clip(0,255).astype('u1')
P=d['extrinsic'];K=d['intrinsic']
C=np.array([-m[:,:3].T@m[:,3] for m in P])
if local:
 # No GPS, no metric scale. Keep the original camera coordinate system.
 basis=np.eye(3)
 scale=1.
 origin=C.mean(0)
 np.savez(p/'local.npz',centers=C)
else:
    if ride:
        records=json.load(open(p/'meta.json','rb'))
        meta=[records[int(Path(path).stem)] for path in d['paths']]
    elif extended:
     meta=[json.load(open(p.parent/'extended/meta.json','rb'))[int(Path(path).stem)] for path in d['paths']]
    else:meta=json.load(open(p.parent/'51572/meta.json','rb'))[:len(C)]
    ll=np.array([a['bbox'][:2] for a in meta])
    xy=(ll-ll[0])*[108500,110640]
    # Camera y points down. Fit horizontal scale and rotation.
    up=-P[:,1,:3].mean(0);up/=np.linalg.norm(up)
    east=np.cross(P[0,2,:3],up);east/=np.linalg.norm(east)
    basis=np.stack([east,np.cross(up,east),up],1)
    X=(C-C.mean(0))@basis[:,:2]
    u,s,v=np.linalg.svd(X.T@(xy-xy.mean(0)))
    # Constrain the similarity to a proper rotation on near-linear tracks.
    if np.linalg.det(u@v)<0:
        u[:,-1]*=-1
        s[-1]*=-1
    R=u@v
    assert np.linalg.det(R)>0
    scale=s.sum()/(X*X).sum()
    assert scale>0 and np.isfinite(scale)
    basis[:,:2]=basis[:,:2]@R
    origin=np.r_[xy.mean(0),0]
    fit=scale*X@R+origin[:2]
    print('gps fit',np.linalg.norm(fit-xy,axis=1),scale,flush=True)
    np.savez(p/'registration.npz',gps=ll,fit=fit,xy=xy,basis=basis,scale=scale,center=C.mean(0),origin=origin)
folder=p/'scene/images';folder.mkdir(exist_ok=True,parents=True)
views=[];points=[];colors=[];sheet=[]
labels=[];sources=[]
for i,im in enumerate(ims):
 h,w=im.shape[:2]
 with torch.inference_mode():
    logits=model(**processor(images=im,return_tensors='pt').to(device)).logits
    a=torch.nn.functional.interpolate(logits,(h,w),mode='bilinear',align_corners=False)[0].argmax(0).cpu().numpy()
 mask=cv2.dilate(np.isin(a,[2,12,20,76,80,83,102,103,116,126,127]).astype('u1'),np.ones((5,5),'u1'))
 mask[int(.89*h):]=1
 if ride:mask[int(.76*h):,int(.52*w):]=1
 # Covered vehicle missed in the fifth image of this particular sequence.
 if not ride and not local and not extended and i==4:cv2.fillPoly(mask,[np.array([[0,28],[64,94],[80,155],[0,222]])],1)
 if local:
    mask[int(.76*h):,int(.34*w):int(.74*w)]=1
    if i>=31:mask[:h//2,:w//2]=1
 z=d['depth'][i,:,:,0];conf=d['depth_conf'][i]
 y,x=np.where((mask==0)&(z>0)&(z<np.percentile(z,90))&(conf>np.percentile(conf,25)))
 xyz=(np.c_[x,y,np.ones(len(x))]@np.linalg.inv(K[i]).T*z[y,x,None])@P[i,:,:3]+C[i]
 points.append((xyz-C.mean(0))@basis*scale+origin)
 labels.append(a[y,x]);sources.append(np.full(len(x),i))
 colors.append(im[y,x])
 m=P[i,:,:3]@basis
 name=f'{i:02}.png'
 cv2.imwrite(str(folder/name),im[:,:,::-1]*(1-mask[:,:,None]))
 cv2.imwrite(str(p/name),mask*255)
 views.append(dict(name=name,K=K[i].tolist(),world_to_camera=np.c_[m,-m@((C[i]-C.mean(0))@basis*scale+origin)].tolist(),mask=name))
 sheet.append(np.vstack([im[:,:,::-1],cv2.applyColorMap((255*np.clip(z/np.percentile(z,95),0,1)).astype('u1'),cv2.COLORMAP_TURBO),im[:,:,::-1]*(1-mask[:,:,None])]))
cv2.imwrite(str(p/'review.jpg'),np.hstack(sheet[::2]))
(p/'poses.json').write_text(json.dumps(dict(views=views)))
trimesh.PointCloud(np.vstack(points),colors=np.vstack(colors)).export(p/'dense.ply')
print('points',sum(map(len,points)),flush=True)
np.savez_compressed(p/'classes.npz',ade=np.concatenate(labels),frame=np.concatenate(sources))
if local or ride:splat.train(p,190,limit=100000)
else:splat.train(p,190 if extended else 80)
