"""Refine poses with static feature correspondences, hold out every third match."""
from ling_report import *
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
src=root/'entry.npz'
im,D,C,E,K,paths=read(src)
h,w=D.shape[1:]
assert (h,w)==(392,518)
# Fixed asset-specific conservative masks above crowd line and below sky.
masks=[]
for i,end in enumerate([267,310,251,274]):
    hsv=cv2.cvtColor(im[i],cv2.COLOR_RGB2HSV)
    mask=(im[i,:,:,0].astype(float)>im[i,:,:,2].astype(float)+1)&(im[i,:,:,0]>60)
    mask=cv2.morphologyEx(mask.astype('uint8'),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    mask[end:]=0
    mask[:[47,78,75,69][i]]=0
    if i==1:mask[249:,:135]=0;mask[270:,490:]=0
    if i==2:mask[195:,:106]=0;mask[210:,461:]=0
    masks.append(mask>0)
def xyz(i,u):
    x,y=np.floor(u+.5).astype(int).T
    return (np.c_[u,np.ones(len(u))]@np.linalg.inv(K[i]).T*D[i,y,x,None]-E[i,:,3])@E[i,:,:3]
def projection(param,x,j):
    q=(x@Rotation.from_rotvec(param[:3]).as_matrix().T+param[3:])@K[j].T
    return q[:,:2]/q[:,2:]
cv2.setRNGSeed(99)
sift=cv2.SIFT_create(contrastThreshold=.015)
features=[sift.detectAndCompute(cv2.cvtColor(a,cv2.COLOR_RGB2GRAY),mask.astype('uint8')*255) for a,mask in zip(im,masks)]
def ratio(a,b):
    return {(v.queryIdx,v.trainIdx) for v,w in cv2.BFMatcher().knnMatch(a,b,k=2) if v.distance<.76*w.distance}
results=[]
usable={0}
E2=E.copy()
for j in range(1,len(E)):
    a,b=features[0];c,d=features[j]
    pairs=sorted(ratio(b,d)&{(y,x) for x,y in ratio(d,b)})
    used=set();chosen=[]
    for k,l in pairs:
        pt=tuple(round(v/3) for v in a[k].pt)
        if pt not in used:chosen.append((a[k].pt,c[l].pt));used.add(pt)
    if len(chosen)<10:continue
    u,v=np.array(chosen).transpose(1,0,2)
    test=np.arange(len(u))%3==0
    x=xyz(0,u)
    x0=np.r_[Rotation.from_matrix(E[j,:,:3]).as_rotvec(),E[j,:,3]]
    def residual(p):return projection(p,x,j)-v
    opt=least_squares(lambda p:np.r_[residual(p)[~test].ravel(),(p-x0)*18],x0,loss='soft_l1',f_scale=2)
    before,after=[np.median(np.linalg.norm(residual(p)[test],axis=1)) for p in [x0,opt.x]]
    accepted=bool(after<before and after<5 and test.sum()>=6)
    if accepted:E2[j]=np.c_[Rotation.from_rotvec(opt.x[:3]).as_matrix(),opt.x[3:]]
    if accepted or (before<5 and test.sum()>=6):usable.add(j)
    results.append(dict(target=Path(paths[j]).stem,held=int(test.sum()),before=before,after=after,accepted=accepted))
print(results)
(root/'validation.json').write_text(json.dumps(results,indent=2))
np.savez(root/'cameras.npz',original=E,refined=E2,K=K,paths=paths)
# Keep geometry only where another predicted view agrees in depth.
cloud=[]
for i in range(len(E)):
    if i not in usable:continue
    y,x=np.where(masks[i])
    pts=(np.c_[x,y,np.ones(len(x))]@np.linalg.inv(K[i]).T*D[i,y,x,None]-E2[i,:,3])@E2[i,:,:3]
    keep=np.zeros(len(pts),bool)
    for j in range(len(E)):
        if j==i or j not in usable:continue
        q=(pts@E2[j,:,:3].T+E2[j,:,3])@K[j].T
        u,v=np.round(q[:,:2]/q[:,2:]).astype(int).T
        m=np.where((u>=0)&(u<w)&(v>=0)&(v<h)&(q[:,2]>0))[0]
        keep[m]|=(abs(D[j,v[m],u[m]]-q[m,2])<.035*q[m,2])&masks[j][v[m],u[m]]
    selected=keep&(C[i,y,x]>1.05)
    print(i,selected.sum())
    cloud.append(np.c_[pts[selected],im[i,y[selected],x[selected]],D[i,y[selected],x[selected]]/K[i,0,0]])
a=np.vstack(cloud)
if not len(a):raise ValueError('No consistent geometry')
rec=np.zeros((len(a),17),'<f4')
rec[:,:3]=a[:,:3];rec[:,6:9]=(a[:,3:6]/255-.5)/.28209479;rec[:,9]=1.8
rec[:,10:13]=np.log(a[:,6:]*.72);rec[:,13]=1.
fields='x y z nx ny nz f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3'
with (root/'Exterior.ply').open('wb') as f:
    f.write(('ply\nformat binary_little_endian 1.0\nelement vertex '+str(len(a))+'\n'+''.join('property float '+k+'\n' for k in fields.split())+'end_header\n').encode())
    rec.tofile(f)
np.save(root/'points.npy',a)
