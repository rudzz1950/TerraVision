from outdoor import *
import mujoco as mj
import numba as nb
import cv2,json,subprocess
from pxr import Usd,UsdGeom
from scipy.spatial.transform import Rotation
from rover_model import m
record=root/'ride'
record.mkdir(exist_ok=True)
W,H,F=512,320,275.
@nb.njit
def project(x,y,z,R):
    return (R[0,0]*x+R[0,1]*y+R[0,2]*z,R[1,0]*x+R[1,1]*y+R[1,2]*z,R[2,0]*x+R[2,1]*y+R[2,2]*z)

@nb.njit
def depthmap(v,faces):
    out=np.full((H,W),np.inf,np.float32)
    for i,j,k in faces:
        a,b,c=v[i,2],v[j,2],v[k,2]
        if min(a,b,c)<.035:continue
        x,y=v[i,0]*F/a+W/2,v[i,1]*F/a+H/2
        l,n=v[j,0]*F/b+W/2,v[j,1]*F/b+H/2
        r,t=v[k,0]*F/c+W/2,v[k,1]*F/c+H/2
        if max(x,l,r)<0 or min(x,l,r)>=W or max(y,n,t)<0 or min(y,n,t)>=H:continue
        l-=x;n-=y;r-=x;t-=y
        det=l*t-n*r
        if abs(det)<1e-8:continue
        for row in range(max(0,int(y+min(0.,n,t))),min(H,int(y+max(0.,n,t))+1)):
            for col in range(max(0,int(x+min(0.,l,r))),min(W,int(x+max(0.,l,r))+1)):
                u=((col-x)*t-(row-y)*r)/det
                w=((row-y)*l-(col-x)*n)/det
                if u>=0 and w>=0 and u+w<=1:
                    out[row,col]=min(out[row,col],1/((1-u-w)/a+u/b+w/c))
    return out

@nb.njit
def render(data,o,R):
    # Front-to-back compositing, with fine depth bins.
    color=np.zeros((H,W,3),np.float32)
    trans=np.ones((H,W),np.float32)
    head=np.full(100000,-1,np.int32)
    nxt=np.empty(len(data),np.int32)
    for i in range(len(data)):
        d=data[i]
        x,y,z=project(d[0]-o[0],d[1]-o[1],d[2]-o[2],R)
        if z<.10 or abs(x)>1.1*z or abs(y)>.74*z:continue
        b=min(99999,int(z*1000))
        nxt[i]=head[b];head[b]=i
    for first in head:
        i=first
        while i>=0:
            d=data[i];i=nxt[i]
            x,y,z=project(d[0]-o[0],d[1]-o[1],d[2]-o[2],R)
            x/=z;y/=z
            cx=x*F+W/2;cy=y*F+H/2
            ix=max(0,min(W-1,int(cx)));iy=max(0,min(H-1,int(cy)))
            if trans[iy,ix]<.002 and z>6:continue
            # Jacobian of perspective projection applied to the 3D covariance.
            a,b,c=0.28,0.,0.28
            for j in range(3):
                u,v,w=project(d[7+j*3],d[8+j*3],d[9+j*3],R)
                u=(u-x*w)*F/z;v=(v-y*w)*F/z
                a+=u*u;b+=u*v;c+=v*v
            inv=.5/(a*c-b*b)
            rx=min(100.,2.9*np.sqrt(a));ry=min(100.,2.9*np.sqrt(c))
            for row in range(max(0,int(cy-ry)),min(H,int(cy+ry)+1)):
                for col in range(max(0,int(cx-rx)),min(W,int(cx+rx)+1)):
                    if trans[row,col]<.002:continue
                    dx=col-cx;dy=row-cy
                    e=(c*dx*dx-2*b*dx*dy+a*dy*dy)*inv
                    if e>4.2:continue
                    alpha=d[6]*np.exp(-e)
                    weight=trans[row,col]*alpha
                    for ch in range(3):
                        color[row,col,ch]+=weight*d[3+ch]
                    trans[row,col]*=1-alpha
    return color,trans

s=Usd.Stage.Open(str(file))
mesh=s.GetPrimAtPath('/World/Terrain')
verts=np.array(mesh.GetAttribute('points').Get())
faces=np.array(mesh.GetAttribute('faceVertexIndices').Get()).reshape(-1,3)
g=s.GetPrimAtPath('/World/office_gaussian/gaussians')
M=np.array(UsdGeom.Xformable(g).ComputeLocalToWorldTransform(0))[:3,:3]
# Original PLY retains detail indices missing from the USD schema.
src='../outdoor_test_1_3dgs.ply'
with open(src,'rb') as stream:
    while stream.readline().strip()!=b'end_header':pass
    raw=np.memmap(src,mode='r',offset=stream.tell(),dtype='<f4',shape=(14438901,15))
assert np.allclose(np.asarray(g.GetAttribute('positions').Get())[::1000],raw[::1000,:3])
# Narrow the working set to the forward-facing corridor.
chunks=[]
for k in range(0,len(raw),150000):
    a=raw[k:k+150000]
    x=a[:,0]-start[0]
    a=a[(a[:,14]==0)&(x>-.3)&(abs(a[:,2]-start[1])<1.8*x+3)]
    if len(a)==0:continue
    rot=Rotation.from_quat(a[:,[11,12,13,10]]).as_matrix()
    axes=rot.transpose(0,2,1)*np.exp(a[:,3:6,None])
    chunks.append(np.column_stack((a[:,:3],np.clip(.5+.28209479*a[:,6:9],0,1),1/(1+np.exp(-a[:,9])),axes.reshape(-1,9))).astype('f'))
data=np.vstack(chunks);del chunks
print('Visible candidates',len(data),flush=True)
d=mj.MjData(m)
frames=[]
for i in range(3000):
    d.ctrl[:]=np.pi+np.array([-1,1,-1,1])*.42*np.sin(2*np.pi*d.time/3)
    mj.mj_step(m,d)
    if i%50==49:
        mj.mj_forward(m,d)
        frames.append((d.time,d.cam_xpos[0].copy(),d.cam_xmat[0].reshape(3,3).copy()*[1,-1,-1],d.qpos[:7].copy(),d.ncon))
print('end',frames[-1],flush=True)
np.savez(record/'poses.npz',time=[p[0] for p in frames],centers=[p[1] for p in frames],camera_to_world=[p[2] for p in frames],rover=[p[3] for p in frames],contacts=[p[4] for p in frames],K=[[F,0,W/2],[0,F,H/2],[0,0,1]])
for i,(time,o,A,pos,contacts) in enumerate(frames):
    if (record/f'rgb{i:03}.png').exists():continue
    depth=depthmap(((verts-o)@A).astype('f'),faces)
    rgb,tr=render(data,o@M.T,A.T@M.T)
    rgb=np.clip(rgb[:,:,::-1]*255,0,255).astype('uint8')
    depth[~np.isfinite(depth)]=0
    cv2.imwrite(str(record/f'depth{i:03}.png'),np.clip(np.rint(depth*1000),0,65535).astype('uint16'))
    cv2.imwrite(str(record/f'rgb{i:03}.png'),rgb)
    if i%10==0:print(i,np.mean(tr),np.mean(depth>0),flush=True)
