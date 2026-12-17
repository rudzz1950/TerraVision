"""Constrained 3D Gaussian reconstruction in a local, Z-up frame."""
import numpy as np,cv2,json
from pathlib import Path
from scipy.spatial.transform import Rotation
from collections import defaultdict
import csv
src=Path('runs/paired')
out=src/'map3d'
out.mkdir(exist_ok=True)
# Local scale from dataset's world XY correspondences.
rows=[r for r in csv.DictReader(open(src/'drone_annotations.csv')) if int(r['frame_id'])==0]
A=np.array([[float(r[k]) for k in ('pixel_x','pixel_y','world_x','world_y')] for r in rows])
B=np.c_[A[:,:2]*.3,np.ones(len(A))]
fit=np.linalg.lstsq(B,A[:,2:],rcond=None)[0]
scale=float(np.sqrt(abs(np.linalg.det(fit[:2]))))
def pos(x,y,h=0):return np.array([(x-576)*scale,(324-y)*scale,h])
def read(name,idx):
    cap=cv2.VideoCapture(str(src/(name+'_300.mp4')))
    cap.set(1,idx)
    frame=cap.read()[1]
    return cv2.resize(frame,(1152,648),interpolation=cv2.INTER_AREA)[:,:,::-1].copy()
def warp(im,q,w,h):
    H=cv2.getPerspectiveTransform(np.array(q,'f'),np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]],'f'))
    return cv2.warpPerspective(im,H,(w,h))
ground=cv2.imread(str(src/'static.png'),-1)
base=ground[:,:,:3][:,:,::-1].copy()
raw=read('street',0)
first=cv2.imread(str(src/'west.png'))[:,:,::-1]
last=cv2.imread(str(src/'east.png'))[:,:,::-1]
arrays=[]
groups=[]
def plane(label,texture,origin,U,V,valid=None):
    h,w=texture.shape[:2]
    dx,dy=U/w,V/h
    sx,sy=np.linalg.norm(dx),np.linalg.norm(dy)
    x,y=dx/sx,dy/sy
    z=np.cross(x,y);z/=np.linalg.norm(z)
    R=np.stack([x,np.cross(z,x),z],axis=1)
    q=Rotation.from_matrix(R).as_quat()[[3,0,1,2]]
    # Optimize DC appearance in the rectified surface chart using a separable
    # Gaussian forward model and its transpose. Geometry stays constrained.
    if valid is not None:
        # Extend neighboring colors only for the optimizer boundary; emit no hidden splats.
        texture=cv2.inpaint(texture,(valid==0).astype('uint8'),2,cv2.INPAINT_NS)
    target=texture.astype('f')/255
    color=target.copy()
    def blur(v):return cv2.GaussianBlur(v,(5,5),.69,borderType=cv2.BORDER_REFLECT)
    for _ in range(6):color=np.clip(color+.85*blur(target-blur(color)),0,1)
    t,s=np.nonzero(np.ones((h,w),bool) if valid is None else valid)
    xyz=origin+(s[:,None]+.5)*dx+(t[:,None]+.5)*dy
    rec=np.zeros((len(t),17),'f')
    rec[:,:3]=xyz
    rec[:,6:9]=(color[t,s]-.5)/.28209479177
    rec[:,9]=3.2
    rec[:,10:13]=np.log([sx*.71,sy*.71,min(sx,sy)*.19])
    rec[:,13:]=q
    groups.append(dict(label=label,count=len(t),origin=origin.tolist(),U=U.tolist(),V=V.tolist()))
    arrays.append(rec)
# Remove roof and facade footprints from the horizontal support.
mask=ground[:,:,3].copy()
for poly in [[(0,0),(269,0),(269,165),(0,187)],[(786,0),(1152,0),(1152,10),(786,53)],[(0,528),(246,528),(291,571),(291,648),(0,648)],[(1102,469),(1152,462),(1152,648),(1102,648)]]:
    cv2.fillPoly(mask,[np.int32(poly)],0)
plane('Aerial road and pavement',base,pos(0,0),pos(1152,0)-pos(0,0),pos(0,648)-pos(0,0),mask)
def facade(label,im,quad,a,b,H):
    u=pos(*b)-pos(*a)
    if im is first: first[:148,51:126]=raw[:148,51:126]
    tex=warp(im,quad,round(np.linalg.norm(u)/.055),round(H/.055))
    visibility=cv2.imread(str(src/('west.png' if im is first else 'east.png')),-1)[:,:,3].copy()
    if im is first:
        visibility[:148,51:126]=255
        visibility[114:148,157:190]=0
    valid=warp(visibility,quad,tex.shape[1],tex.shape[0])>250
    plane(label,tex,pos(*a,H),u,np.array([0,0,-H]),valid)
facade('West street face',first,[(52,9),(164,0),(165,139),(52,143)],(0,187),(269,165),11.2)
facade('West return',first,[(165,0),(271,10),(273,138),(165,139)],(269,165),(269,0),11.2)
facade('East street face',last,[(569,2),(916,4),(882,223),(551,191)],(786,53),(1152,10),13.0)
# Partial roofs use the aerial texture only where present in the source.
for name,quad,z,a,b,d in [
 ('West roof',[(0,14),(181,5),(184,99),(1,106)],11.2,(0,187),(269,165),165),
 ('East roof',[(805,3),(1060,0),(1060,6),(801,43)],13.,(786,53),(1152,10),48)]:
    u=pos(*b)-pos(*a)
    plane(name,warp(base,quad,360,d),pos(*a,z),u,np.array([0,d*scale,0]))
# Three signal supports. Extract the front signal and post from the street image.
for i,(x,y,h) in enumerate([(883,503,3.15)]):
    def panel(label,q,w,H,top):
        plane(label,warp(raw,q,round(w/.022),round(H/.022)),pos(x,y,top)-[w/2,0,0],np.array([w,0,0]),np.array([0,0,-H]))
    panel('Post '+str(i),[(816,170),(824,170),(804,294),(797,294)],.105,h-.8,h-.8)
    panel('Signal '+str(i),[(823,99),(845,99),(837,160),(814,160)],.34,.82,h)
rec=np.vstack(arrays)
with (out/'Intersection.ply').open('wb') as f:
    fields='x y z nx ny nz f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3'
    f.write(('ply\nformat binary_little_endian 1.0\nelement vertex '+str(len(rec))+'\n'+''.join('property float '+k+'\n' for k in fields.split())+'end_header\n').encode())
    rec.tofile(f)
(out/'model.json').write_text(json.dumps(dict(scale=scale,world_fit=fit.tolist(),groups=groups),indent=2))
print(scale,len(rec))
