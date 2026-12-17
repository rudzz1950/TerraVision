from .six_faces import *
import json,trimesh,shutil
N=14
K=np.array([[154/np.tan(np.deg2rad(50)),0,153.5],[0,154/np.tan(np.deg2rad(50)),153.5],[0,0,1]])
y,x=np.indices((308,308))
rays=np.stack([x,y,np.ones_like(x)],2)@np.linalg.inv(K).T
def load():
    data=[]
    for j,name in enumerate(faces):
        p=out/name if j else src
        z=np.load(p/'sequence.npz')
        masks=[]
        for i in range(N):
            if j:
                a=np.load(p/'labels.npy',mmap_mode='r')[i]
                m=cv2.dilate(np.isin(a,[2,12,20,76,80,83,102,103,116,126,127]).astype('u1'),np.ones((9,9),'u1'))
                # Conservative exclusion of rider and handlebars
                if j==2:m[(abs(x-154)<80)|(y>165)]=1
                if j==5:m[(y>85)&(abs(x-154)<108)]=1
                if j==4:m[(y<95)&(abs(x-154)<75)]=1
                if j in [1,3]:m[y>230]=1
            else:m=cv2.imread(str(p/f'{i:02}.png'),0)>0
            masks.append(m>0)
        data.append(dict(z=z['depth'][...,0],conf=z['depth_conf'],mask=np.array(masks),im=(255*z['images'].transpose(0,2,3,1)).clip(0,255).astype('u1')))
    return data

def scales(data):
    # Fit one scale per directional reconstruction from static overlapping rays.
    A=[];b=[];edges=[]
    for j in range(6):
        for k in range(j+1,6):
            q=rays@rot[j].T@rot[k]@K.T
            u,v=np.rint(q[:,:,:2]/np.maximum(q[:,:,2:],.01)).astype(int).transpose(2,0,1)
            Y,X=np.where((u>=0)&(u<308)&(v>=0)&(v<308)&(q[:,:,2]>.1))
            if not len(Y):continue
            U,V=u[Y,X],v[Y,X]
            a,c=data[j],data[k]
            ratios=[]
            for i in range(N):
                ok=~(a['mask'][i,Y,X]|c['mask'][i,V,U])
                if ok.sum()<80:continue
                ratio=(a['z'][i,Y,X]*q[Y,X,2]/c['z'][i,V,U])[ok]
                ratios.append(np.median(np.log(ratio)))
            if not ratios:continue
            edges.append([faces[j],faces[k],len(ratios),float(np.median(ratios))])
            A.append((np.eye(6)[k]-np.eye(6)[j])*np.sqrt(len(ratios)))
            b.append(np.median(ratios)*np.sqrt(len(ratios)))
    assert np.linalg.matrix_rank(A)==5
    s=np.exp(np.r_[0,np.linalg.lstsq(np.array(A)[:,1:],b,rcond=None)[0]])*float(np.load(src/'registration.npz')['scale'])
    (out/'scales.json').write_text(json.dumps(dict(scales=s.tolist(),edges=edges),indent=2))
    return s

def build():
    data=load();s=scales(data);print('scales',s,flush=True)
    front=json.loads((src/'poses.json').read_text())['views']
    folder=out/'scene/images';folder.mkdir(exist_ok=True,parents=True)
    cloud=trimesh.load(src/'dense.ply',process=False)
    xyz=[np.asarray(cloud.vertices)];color=[cloud.colors[:,:3]]
    labels=[np.load(src/'classes.npz')['ade']]
    frame=[np.load(src/'classes.npz')['frame']]
    source=[frame[0].copy()];views=[]
    for j,a in enumerate(data):
        for i,view in enumerate(front):
            idx=j*N+i
            M=rot[j].T@np.array(view['world_to_camera'])
            mat=K if j else np.array(view['K'])
            name=f'{idx:02}.png'
            mask=a['mask'][i]
            im=a['im'][i]
            if j:
                z=a['z'][i]*s[j];conf=a['conf'][i]
                ok=~mask&(z>0)&(z<np.percentile(z,90))&(conf>np.percentile(conf,25))
                # Keep just one face for each ray in overlapping borders.
                ok&=(np.max(abs(rays[:,:,:2]),axis=2)<1)
                front_ray=rays@rot[j].T
                ok&=np.max(abs(front_ray[:,:,:2]),axis=2)>front_ray[:,:,2]*np.tan(np.deg2rad(50))
                pts=(rays[ok]*z[ok,None]-M[:,3])@M[:,:3]
                xyz.append(pts);color.append(im[ok])
                labels.append(np.load(out/faces[j]/'labels.npy',mmap_mode='r')[i][ok])
                frame.append(np.full(len(pts),i));source.append(np.full(len(pts),idx))
            cv2.imwrite(str(folder/name),im[:,:,::-1]*(~mask[:,:,None]))
            cv2.imwrite(str(out/name),mask.astype('u1')*255)
            views.append(dict(name=name,mask=name,K=mat.tolist(),world_to_camera=M.tolist(),time=i,face=faces[j]))
    (out/'poses.json').write_text(json.dumps(dict(views=views)))
    shutil.copyfile(src/'registration.npz',out/'registration.npz')
    np.savez(out/'classes.npz',frame=np.concatenate(frame),ade=np.concatenate(labels),source=np.concatenate(source))
    np.savez(out/'sequence.npz',depth=np.concatenate([a['z']*scale/s[0] for a,scale in zip(data,s)])[...,None],depth_conf=np.concatenate([a['conf'] for a in data]))
    trimesh.PointCloud(np.vstack(xyz),colors=np.vstack(color)).export(out/'dense.ply')
    print('by face',np.bincount(np.concatenate(source)//N))
if __name__=='__main__':build()
