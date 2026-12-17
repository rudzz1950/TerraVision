from pathlib import Path
import cv2,numpy as np,numba as nb,sys,subprocess
out=Path('runs/taj')
with open(out/'Taj.ply','rb') as file:
    while file.readline().strip()!=b'end_header':pass
    a=np.fromfile(file,'f').reshape(-1,17)
p=np.column_stack([a[:,:3],np.exp(a[:,10]),a[:,6:9]*.28209479+.5]).astype('f')
@nb.njit(cache=True)
def render(P,O,R,W,H,F):
    head=np.full(240000,-1,np.int32)
    nxt=np.empty(len(P),np.int32)
    view=np.empty((len(P),3),np.float32)
    for i in range(len(P)):
        x=P[i,0]-O[0];y=P[i,1]-O[1];z=P[i,2]-O[2]
        d=x*R[2,0]+y*R[2,1]+z*R[2,2]
        if d<.14:continue
        u=W/2+F*(x*R[0,0]+y*R[0,1]+z*R[0,2])/d
        v=H/2+F*(x*R[1,0]+y*R[1,1]+z*R[1,2])/d
        if u< -50 or u>W+50 or v< -50 or v>H+50:continue
        b=min(int(d*700),239999)
        nxt[i]=head[b];head[b]=i
        view[i,0]=u;view[i,1]=v;view[i,2]=min(38.,np.sqrt(.16+(F*P[i,3]/d)**2))
    T=np.ones((H,W),np.float32)
    C=np.zeros((H,W,3),np.float32)
    for i in head:
        while i>=0:
            k=i;i=nxt[k]
            u,v,r=view[k]
            if T[max(0,min(H-1,int(v))),max(0,min(W-1,int(u)))]<.001 and r<3:continue
            for y in range(max(0,int(v-2.7*r)),min(H,int(v+2.7*r)+1)):
                for x in range(max(0,int(u-2.7*r)),min(W,int(u+2.7*r)+1)):
                    if T[y,x]<.001:continue
                    e=((x-u)**2+(y-v)**2)/(2*r*r)
                    if e>3.8:continue
                    weight=T[y,x]*.968*np.exp(-e)
                    for c in range(3):C[y,x,c]+=weight*P[k,6-c]
                    T[y,x]-=weight
    return C,T
def frame(eye,focus,f=.94,w=960):
    eye=np.array(eye,dtype=float);forward=focus-eye
    forward/=np.linalg.norm(forward)
    right=np.cross(forward,[0,0,1]);right/=np.linalg.norm(right)
    im,t=render(p,eye,np.stack([right,np.cross(forward,right),forward]),w,int(w*9/16),w*f)
    return np.clip(im*255+t[:,:,None]*[45,31,19],0,255).astype('uint8')
views=[([78,-157,79],[0,-7,16],.98),([0,-153,18],[0,0,20],1.06),([0,-7.6,2.1],[0,0,1.65],.55),([0,-3.65,1.85],[0,0,1.25],.56),([0,-36,3],[0,-10,3],.53),([0,-.01,150],[0,0,0],.65)]
if __name__=='__main__':
 for i,v in enumerate(views):
    im=frame(*v,w=1280)
    cv2.imwrite(str(out/f'view{i}.jpg'),im,[1,96]);cv2.imwrite(str(out/f'small{i}.jpg'),cv2.resize(im,(560,315),interpolation=3))
