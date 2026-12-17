from .six_ba import *
import shutil,trimesh,sys
rig=np.load(base/('six_refined' if '--refine' in sys.argv else 'six_ba')/'rig.npz')
idx=np.arange(84)
center=rig['C'][idx%14]
mat=rot[idx//14].transpose(0,2,1)@rig['R'][idx%14]
Y,X=np.indices(D.shape[1:])
rays=np.stack([X,Y,np.ones_like(X)],2)@np.linalg.inv(K).T
def export(stage,z):
    p=base/stage;p.mkdir(exist_ok=True)
    reg=dict(np.load(root/'registration.npz'));reg['fit']=center[:14,:2]
    np.savez(p/'registration.npz',**reg)
    shutil.copyfile(root/'classes.npz',p/'classes.npz')
    ids=np.load(p/'classes.npz')['source']
    cloud=trimesh.load(root/'dense.ply',process=False)
    pts=np.empty_like(cloud.vertices)
    for i,v in enumerate(views):
        j=np.where(ids==i)[0]
        q=(cloud.vertices[j]@M[i,:,:3].T+M[i,:,3])@np.array(v['K']).T
        x,y=np.rint(q[:,:2]/q[:,2:]).astype(int).T
        pts[j]=center[i]+(rays[y,x]*z[i,y,x,None])@mat[i]
        v['K']=K.tolist()
        v['world_to_camera']=np.c_[mat[i],-mat[i]@center[i]].tolist()
        shutil.copyfile(root/v['mask'],p/v['mask'])
    assert np.isfinite(pts).all()
    trimesh.PointCloud(pts,colors=cloud.colors).export(p/'dense.ply')
    (p/'poses.json').write_text(json.dumps(dict(views=views)))
    np.savez(p/'sequence.npz',depth=(z[...,None]/reg['scale']).astype('f'),depth_conf=np.load(root/'sequence.npz')['depth_conf'])
if __name__=='__main__':export('six_refined' if '--refine' in sys.argv else 'six_ba',D)
