"""Local Z-up mapping. Grid index [row,col] maps to origin + cell*[col,row]."""
from .audit import root,source
from pathlib import Path
import json,numpy as np,cv2
from scipy.ndimage import maximum_filter,minimum_filter,distance_transform_edt
from scipy.spatial import cKDTree
taxonomy=np.array([4,4,1,2,3,3,5,4,6,6,5,5,1,2,2])
# 0 no data, 1 drive candidate, 2 obstructed, 3 unknown
def observations(name):
    if name=='outdoor':
        r=Path('runs/outdoor/ride')
        p=np.load(r/'poses.npz')
        for i in range(0,60,5):
            yield f'rgb{i:03}.png',cv2.imread(str(r/f'depth{i:03}.png'),-1)*.001,p['K'],p['camera_to_world'][i],p['centers'][i]
    else:
        r=Path('runs/vines')
        for v in json.loads((r/'poses.json').read_text())['views']:
            e=np.array(v['world_to_camera'])
            yield v['name'],np.load(r/'depth'/(v['name']+'.npy')),np.array(v['K']),e[:,:3].T,-e[:,:3].T@e[:,3]

def image_votes(name,h,origin,cell,full=False):
    sums=np.zeros((*h.shape,7),'f')
    views=np.zeros_like(h,'uint8')
    for f,d,K,A,o in observations(name):
        seg=np.load(root/'predictions'/(f+'.npy'),mmap_mode='r')
        v,u=np.where(d>0)
        q=(np.c_[u,v,np.ones(len(v))]@np.linalg.inv(K).T*d[v,u,None])@A.T+o
        x,y=np.rint((q[:,:2]-origin)/cell).astype(int).T
        m=np.where((x>=0)&(x<h.shape[1])&(y>=0)&(y<h.shape[0]))[0]
        m=m[np.abs(h[y[m],x[m]]-q[m,2])<(.09 if name=='outdoor' else .2)]
        keys,inv,n=np.unique(y[m]*h.shape[1]+x[m],return_inverse=True,return_counts=True)
        prob=seg[v[m],u[m]].astype('f')
        for k in range(7):
            sums[:,:,k].flat[keys]+=np.bincount(inv,weights=prob[:,k])/n
        views.flat[keys]+=1
    sums/=np.maximum(views[:,:,None],1)
    if full:return sums,views
    return sums.argmax(2).astype('uint8'),sums.max(2),views

def ground(name):
    pts,color,label,score=source(name)
    if name=='outdoor':
        origin=np.array([-105.,-56.]);cell=.10
        h=np.load('street.npy')[::2,::2].astype('f')
        h[~np.isfinite(h)]=np.nan
        y,x=np.where(np.isfinite(h))
        dist,idx=cKDTree(pts).query(np.c_[origin+np.c_[x,y]*cell,h[y,x]],workers=3)
        rgb_quality=np.clip(1-np.load('runs/semantics/outdoor/rgb_distance.npy')[idx]/.35,0,1)
        quality=np.exp(-np.square(dist/.43))
    else:
        cell=.15;origin=pts[:,:2].min(0).astype(float)
        col,row=np.rint((pts[:,:2]-origin)/cell).astype(int).T
        h=np.full((row.max()+1,col.max()+1),np.nan,'f')
        ids=row*h.shape[1]+col
        order=np.lexsort((pts[:,2],ids))
        key,start,count=np.unique(ids[order],return_index=True,return_counts=True)
        idx=order[start+count//2];y,x=row[idx],col[idx]
        h[y,x]=pts[idx,2]
        spread=pts[order[start+count*3//4],2]-pts[order[start+count//4],2]
        quality=np.minimum(1,count/3)*np.exp(-spread/.2)
        rgb_quality=np.ones(len(idx))
    lite=np.zeros(h.shape,'uint8');lite[y,x]=taxonomy[label[idx]]
    s=np.zeros_like(h);s[y,x]=score[idx]*rgb_quality
    q=np.zeros_like(h);q[y,x]=quality
    rgb=np.zeros((*h.shape,3),'uint8');rgb[y,x]=color[idx]
    return h,origin,cell,lite,s,q,rgb

def terrain(h,cell):
    valid=np.isfinite(h)
    fill=h[tuple(distance_transform_edt(~valid,return_indices=True,return_distances=False))]
    size=2*int(round(.3/cell))+1
    def mean(x):return cv2.blur(x,(size,size))
    smooth=cv2.GaussianBlur(fill,(5,5),.9)
    dy,dx=np.gradient(smooth,cell)
    normal=np.stack([-dx,-dy,np.ones_like(dx)],2)
    normal/=np.linalg.norm(normal,axis=2,keepdims=True)
    slope=np.degrees(np.arccos(normal[:,:,2]))
    rough=np.sqrt(np.maximum(0,mean((fill-smooth)**2)))
    step=maximum_filter(fill,3)-minimum_filter(fill,3)
    relative=fill-minimum_filter(fill,2*int(1/cell)+1)
    for a in (normal,slope,rough,step,relative):a[~valid]=np.nan
    return normal,slope,rough,step,relative,mean(valid.astype('f'))

def classify(lite,s,vis,p,n,q):
    # SegFormer is a weak cue on aerial farmland, with no vineyard label.
    corroborated=(n>=2)&(p>=.55)&(vis!=0)
    strong=(s>=.52)&(lite!=0)
    conflict=strong&corroborated&(lite!=vis)
    fused=np.where(strong,lite,0)
    fused[corroborated&~strong]=vis[corroborated&~strong]
    fused[conflict]=0
    risk=((lite==6)&(s>.28))|((vis==6)&(n>=1)&(p>.38))
    fused[(q<.22)|conflict]=0
    return fused.astype('uint8'),conflict,risk

def inflate(local,cell):
    # Robot circumscribed radius plus 5cm. Conservative at all yaw angles.
    radius=np.hypot(.21+.125,.265+.045)+.05
    def near(mask):
        if not mask.any():return np.zeros_like(mask)
        return distance_transform_edt(~mask)*cell<=radius
    blocked=near(local==2)
    unknown=near((local==0)|(local==3))
    border=np.ones_like(unknown)
    r=int(np.ceil(radius/cell));border[r:-r,r:-r]=False
    return np.where(local==0,0,np.where(blocked,2,np.where(unknown|border,3,1))).astype('uint8')

def build(name):
    out=root/name;out.mkdir(exist_ok=True)
    h,origin,cell,lite,s,q,rgb=ground(name)
    vis,p,n=image_votes(name,h,origin,cell)
    fused,conflict,risk=classify(lite,s,vis,p,n,q)
    normal,slope,rough,step,relative,support=terrain(h,cell)
    q*=support
    # Limits are simulation hypotheses, not rated vehicle limits.
    hazard=(slope>15)|(step>.115)|(rough>.045)|(relative>.35)
    enough=(q>=.38)&(support>=.91)
    known=np.isfinite(h)
    local=np.zeros_like(fused)
    local[known]=3
    local[known&enough&np.isin(fused,[1,2])&~risk&~conflict]=1
    local[known&((hazard&(support>.75))|np.isin(fused,[4,5,6]))]=2
    geometric=inflate(np.where(~known,0,np.where(hazard,2,np.where(enough,1,3))),cell)
    route=inflate(local,cell)
    np.savez_compressed(out/'map.npz',origin=origin,cell=cell,height=h,normal=normal,slope=slope,roughness=rough,step=step,
        relative=relative,quality=q,source_rgb=rgb,lite=lite,lite_weight=s,seg=vis,score=p,views=n,fused=fused,
        conflict=conflict,risk=risk,geometric=geometric,local=local,route=route)
    summary=dict(observed=int(known.sum()),multi_view=int((n>=2).sum()),conflicts=int(conflict.sum()),
        lite_water=int((lite==6).sum()),water_vs_surface=int(((lite==6)&(vis==1)&(n>=2)&(p>=.55)).sum()),
        local=np.bincount(local.ravel(),minlength=4).tolist(),route=np.bincount(route.ravel(),minlength=4).tolist())
    if name=='outdoor':
        window=np.s_[331:363,640:711]
        summary['rover_strip']={k:np.bincount(a[window].ravel()).tolist() for k,a in [('lite',lite),('seg',vis),('route',route),('conflict',conflict.astype(int))]}
    print(name,summary)
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':
    for scene in ('outdoor','vineyard'):build(scene)
