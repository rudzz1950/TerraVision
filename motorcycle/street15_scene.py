from .street15 import *
import trimesh
p=root/'model'
def camera_views(folder):
    manifest=folder/'poses.json'
    if manifest.is_file():
        return sorted(json.loads(manifest.read_text())['views'],key=lambda v:v['name'])
    # Recover pinhole intrinsics from the retained COLMAP model without recreating deleted reports.
    import pycolmap
    model=pycolmap.Reconstruction(folder/'aligned')
    options=pycolmap.UndistortCameraOptions(max_image_size=384)
    result=[]
    for view in sorted(model.images.values(),key=lambda v:v.name):
        cam=pycolmap.undistort_camera(options,view.camera)
        intrinsic=cam.calibration_matrix()
        intrinsic[:2,2]-=.5
        result.append(dict(name=view.name,K=intrinsic,world_to_camera=view.cam_from_world().matrix()))
    return result

views=camera_views(p)
M=np.array([i['world_to_camera'] for i in views])
K=np.array(views[0]['K'])
C=-np.einsum('nji,nj->ni',M[:,:,:3],M[:,:,3])
im=np.stack([cv2.imread(str(p/'scene/images'/v['name'])) for v in views])
mask=np.stack([np.load(root/(v['name']+'.npz'))['source']!=1 for v in views])
h,w=im.shape[1:3]
y,x=np.indices((h,w))
rays=np.stack([x,y,np.ones_like(x)],2)@np.linalg.inv(K).T
if __name__=='__main__':
    pts=np.asarray(trimesh.load(p/'sparse.ply',process=False).vertices)
    for i in [0,6,12,24,36,44]:
        q=(pts-C[i])@M[i,:,:3].T@K.T
        uv=q[:,:2]/q[:,2:]
        a=(uv[:,1]>105)&(uv[:,1]<190)&(uv[:,0]>0)&(uv[:,0]<384)&(q[:,2]>0)
        print(i, M[i,1,:3],np.percentile((pts-C[i])[a,1],[10,25,50,75,90]),np.percentile(q[a,2],[10,50,90]))
    print('cam',C[12],M[12])
