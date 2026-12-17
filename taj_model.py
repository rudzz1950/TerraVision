"""Photo-constrained Gaussian study. Local coordinates in approximate metres."""
from pathlib import Path
import cv2, numpy as np,json,csv
from scipy.spatial.transform import Rotation
from functools import lru_cache
src=Path('Taj');out=Path('runs/taj');out.mkdir(parents=True,exist_ok=True)
metadata={p.stem:json.loads(p.read_text()) for p in src.glob('*.json')}
used=set()
@lru_cache(None)
def photo(key,width=800):
    used.add(key)
    a=cv2.imread(str(src/metadata[key]['file']))
    return cv2.resize(a,(width,round(a.shape[0]*width/a.shape[1])),interpolation=cv2.INTER_AREA)[:,:,::-1].astype('f')/255
S=photo('South107138776');E=photo('East76558828');W=photo('West24488068',480)
N=photo('North27728081');N=np.clip((N-[.16,.10,.18])*1.38,0,1).astype('f')
air=photo('air83025471')
inside=photo('inside82650686',480);tomb=photo('inside29326243',480);screen=photo('inside91189721',480)
def crop(img,x,y,r,b):return img[y:b,x:r]
def tex(img,w,h):
    a=cv2.resize(img,(w,h),interpolation=cv2.INTER_LINEAR)
    x=a.copy()
    def blur(q):return cv2.GaussianBlur(q,(5,5),.67,borderType=cv2.BORDER_REFLECT)
    for _ in range(5):x=np.clip(x+.85*blur(a-blur(x)),0,1)
    return x
chunks=[];layers=[]
def splat(P,C,size,label,mask=None):
    if mask is not None:P=P[mask];C=C[mask]
    P=P.reshape(-1,3);C=C.reshape(-1,3)
    a=np.zeros((len(P),17),'f');a[:,:3]=P;a[:,6:9]=(np.clip(C,0,1)-.5)/.28209479
    a[:,9]=3.4;a[:,10:13]=np.log(size*.69);a[:,13]=1
    chunks.append(a);layers.append([label,len(a)])
def plane(o,u,v,img,d=.18,name='wall',cut=None,shade=1):
    o,u,v=map(np.array,(o,u,v))
    w=max(2,round(np.linalg.norm(u)/d));h=max(2,round(np.linalg.norm(v)/d))
    y,x=np.mgrid[:h,:w];X=(x+.5)/w;Y=(y+.5)/h
    P=o+X[:,:,None]*u+Y[:,:,None]*v
    splat(P,tex(img,w,h)*shade,d,name,None if cut is None else cut(X,Y,P))
def lathe(x,y,profile,img,d=.18,label='dome',shade=1):
    z,r=np.array(profile).T
    for i in range(len(z)-1):
        n=max(1,round(np.hypot(z[i+1]-z[i],r[i+1]-r[i])/d))
        count=max(10,int(2*np.pi*(r[i]+r[i+1])*.5/d))
        a,t=np.meshgrid(np.arange(count)*2*np.pi/count,(np.arange(n)+.5)/n)
        R=r[i]+(r[i+1]-r[i])*t;Z=z[i]+(z[i+1]-z[i])*t
        U=np.sin(a*2)*.425+.5
        V=1-(Z-z[0])/(z[-1]-z[0])
        P=np.stack([x+R*np.cos(a),y+R*np.sin(a),Z],2)
        col=cv2.remap(img,(U*(img.shape[1]-1)).astype('f'),(V*(img.shape[0]-1)).astype('f'),cv2.INTER_LINEAR)
        light=(.89+.15*np.cos(a+2.2))[:,:,None]
        splat(P,col*light*shade,d,label)
# Upper platform level is zero. Scale set by 313 ft terrace.
L=313*.3048/2;D=22*.3048
marble=S[238:248,362:433]
deck=S[391:405,150:204]
def quad(a,b,z,h,img,d=.18,name='wall',cut=None,shade=1):
    plane([*a,z+h],[*(np.array(b)-a),0],[0,0,-h],img,d,name,cut,shade)
def rot(a):return np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
# Crop out visitor areas. Use the helicopter image for the garden backdrop.
garden=cv2.getPerspectiveTransform(np.float32([[259,327],[564,327],[612,449],[206,449]]),np.float32([[0,0],[719,0],[719,399],[0,399]]))
g=cv2.warpPerspective(air,garden,(720,400))
# Exclude paths occupied by visitors; retain lawn, trees and axial water.
plane([-73,-L,-D],[146,0,0],[0,-79,0],g,.28,'garden',lambda x,y,p:(abs(p[:,:,0])>15)|(abs(p[:,:,0])<3.2))
for sign in [-1,1]:
    plane([3.2*sign,-L,-D],[11.8*sign,0,0],[0,-79,0],air[365:370,387:393],.3,'path proxy')
plane([-L,L,0],[2*L,0,0],[0,-2*L,0],deck,.22,'terrace',lambda x,y,p:np.max(abs(p[:,:,:2]),axis=2)>18.8,shade=1.12)
wallsets=[(S,(338,224,466,368),(277,256,336,368)),(E,(331,193,462,334),(272,220,330,334)),(N,(315,289,480,470),(245,327,314,470)),(W,(198,101,277,192),(163,119,197,191))]
for k,(img,center,wing) in enumerate(wallsets):
    R=rot(k*np.pi/2)
    def edge(a,b,h,texture,**kw):quad(R@a,R@b,0,h,texture,**kw)
    quad(R@[-L,-L],R@[L,-L],-D,D,S[385:408,142:319],.2,'plinth')
    T=crop(img,*center);wingtex=crop(img,*wing)
    # Recessed central portal, open at ground level.
    def arch(x,y,p):return ~((abs(x-.5)<.297)&(y>.275+.148*(abs(x-.5)/.297)**1.8))
    edge([-10,-29],[10,-29],25,T,d=.105,cut=arch)
    for sign in [-1,1]:
        edge([sign*5.94,-29],[sign*5.94,-20],15,T[:,1:8],shade=.76)
        edge([sign*10,-29],[sign*10,-28],25,T[:,1:8])
    edge([-6,-20],[6,-20],18,T[int(len(T)*.28):,int(T.shape[1]*.2):int(T.shape[1]*.8)],d=.115,cut=lambda x,y,p:~((abs(x-.5)<.185)&(y>.37)),shade=.88)
    edge([-20,-28],[-10,-28],20.5,wingtex,d=.14)
    edge([10,-28],[20,-28],20.5,wingtex[:,::-1],d=.14)
    edge([20,-28],[28,-20],20.5,wingtex,d=.14,shade=.91)
    for j in [-20,-10,10,20]:
        x,y=R@[j,-28]
        lathe(x,y,[(0,.29),(21,.28),(22,.38),(23,.02)],marble,.13)
    x,y=R@[43.4,-43.4]
    lathe(x,y,[(0,2.9),(1,2.9),(1.2,2.65),(12.1,2.5),(12.4,3.05),(13,3.05),(13.3,2.4),(24.5,2.19),(24.9,2.8),(25.5,2.8),(25.8,2.18),(35.1,1.97),(35.4,2.56),(36,2.56)],S[157:376,92:105],.16,'minaret')
    lathe(x,y,[(36,1.98),(38.6,1.98),(38.7,2.58),(39,2.58),(39.4,1.95),(40.4,1.35),(41,.32),(41.75,.04)],S[112:154,93:104],.12,'minaret cap')
    x,y=R@[15,-15]
    lathe(x,y,[(20,4.2),(21,4.2),(24,4.15),(24.2,4.85),(24.5,4.85),(25,4.1),(26.4,3.45),(27.4,2.2),(28.3,.5),(29.4,.06)],S[191:252,299:320],.135,'pavilion')
plane([-28,28,20.45],[56,0,0],[0,-56,0],marble,.2,'roof',lambda x,y,p:(abs(p[:,:,0])+abs(p[:,:,1])<48)&(np.hypot(p[:,:,0],p[:,:,1])>11))
lathe(0,0,[(20,12.6),(25,12.6),(26,13),(27,13),(28,12.8)],S[191:226,367:445],.16)
lathe(0,0,[(28,12.8),(30,13.45),(33,13.8),(36,13.6),(39,12.7),(42,10.5),(44,8.2),(46,5.2),(47.8,2.4),(48.5,1.6)],S[113:190,382:419],.145)
lathe(0,0,[(48.5,1.7),(49,.6),(50,.35),(51,.64),(51.6,.23),(53,.33),(54.5,.06)],S[70:105,399:402],.102,'finial',.65)
# Public plan: extract solid walls and extrude the boundary to link the entry to the central octagon.
used.add('plan9562814')
plan=cv2.imread(str(src/'plan9562814.png'),-1)
occ=cv2.resize(plan[:,:,3],(480,480))>128
border=occ & (cv2.erode(occ.astype('uint8'),np.ones((3,3),np.uint8))==0)
y,x=np.where(border)
X=(x-240)*56/480;Y=(240-y)*56/480
valid=(abs(X)<8.7)&(Y< -8.85)&(Y> -19.98)&(abs(X)>1.32)
for x,y in zip(X[valid],Y[valid]):
    plane([x,y,8],[.12,0,0],[0,0,-8],inside[136:230,150:158],.13,'plan passage')
plane([-8,-8.5,8],[16,0,0],[0,-12,0],inside[110:140,150:246],.13,'passage vault proxy')
plane([-9,-8.5,.02],[18,0,0],[0,-12,0],tomb[324:355,152:191],.09,'passage floor')
plane([-9,9,.02],[18,0,0],[0,-18,0],tomb[324:355,152:191],.082,'chamber floor')
for k in range(8):
    R=rot(k*np.pi/4)
    def wallcut(x,y,p):return ~((abs(x-.5)<.28)&(y>.62)) if k==0 else np.ones_like(x,dtype=bool)
    quad(R@[3.74,-9],R@[-3.74,-9],0,14,inside[0:279,147:341],.055,'chamber',wallcut,1.4)
    quad(R@[1.9,-4.6],R@[-1.9,-4.6],0,2.4,screen[102:224,225:339],.036,'screen',lambda x,y,p:~((abs(x-.5)<.28)&(y>.13)) if k==0 else np.ones_like(x,dtype=bool))
lathe(0,0,[(14,9),(16,8.8),(19,8),(21,6.5),(23,4.5),(24.6,.05)],inside[50:142,15:122],.11,'inner dome',1.3)
for cx in [0,-2.6]:
    for width,length,z,h,patch in [(2.2,3.6,0,.55,tomb[250:298,100:372]),(.85,2.4,.55,.24,tomb[203:225,206:270]),(.67,2,.79,.43,tomb[162:189,211:254])]:
        pts=np.array([[-width,-length],[width,-length],[width,length],[-width,length]])/2+[cx,0]
        for a,b in zip(pts,np.roll(pts,-1,axis=0)):quad(a,b,z,h,patch,.024,'cenotaph')
        plane([cx-width/2,length/2,z+h],[width,0,0],[0,-length,0],tomb[227:240,159:329],.025,'cenotaph')
a=np.vstack(chunks)
with open(out/'Taj.ply','wb') as f:
    fields='x y z nx ny nz f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3'
    f.write(('ply\nformat binary_little_endian 1.0\nelement vertex '+str(len(a))+'\n'+''.join('property float '+k+'\n' for k in fields.split())+'end_header\n').encode());a.tofile(f)
(out/'layers.json').write_text(json.dumps(layers))
with open(out/'sources.csv','w',encoding='utf-8-sig',newline='') as f:
    writer=csv.writer(f);writer.writerow(['Used','File','Title','Author','License','Rights','Source'])
    for k,d in metadata.items():writer.writerow([k in used]+[d.get(i,'') for i in ('file','title','author','license','rights','url')])
print(len(a),len(metadata),sorted(used))
