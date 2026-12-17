import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pycolmap as pc
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
import trimesh


def reconstruct(folder, out, baseline, size):
    names = sorted(f.name for f in folder.iterdir() if f.suffix.lower() in {'.jpg','.jpeg','.png'})
    if len(names) < 3:
        raise ValueError('Provide at least three overlapping RGB photos from one camera.')
    out.mkdir(parents=True, exist_ok=False)
    db = out/'features.db'
    options = pc.FeatureExtractionOptions(max_image_size=1550,num_threads=3)
    options.sift.max_num_features=3500
    pc.extract_features(db, folder, image_names=names, camera_mode=pc.CameraMode.SINGLE, extraction_options=options,
                        device=pc.Device.cpu)
    pc.match_exhaustive(db, device=pc.Device.cpu)
    (out/'models').mkdir()
    models = pc.incremental_mapping(db, folder, out/'models')
    if not models:
        raise ValueError('No reconstruction. Check overlap, texture and parallax.')
    m = max(models.values(), key=lambda x: x.num_reg_images())
    # Approximate up from downward-looking survey cameras.
    up = -np.mean([i.cam_from_world().matrix()[2,:3] for i in m.images.values()], axis=0)
    rot = Rotation.align_vectors([0,0,1], up)[0].as_matrix()
    scale = 1.
    if baseline:
        a,b,d = baseline
        centers = [m.find_image_with_name(n).projection_center() for n in (a,b)]
        scale = float(d)/np.linalg.norm(centers[0]-centers[1])
        if not 0 < scale < np.inf:
            raise ValueError('Invalid measured camera baseline')
    m.transform(pc.Sim3d(scale, pc.Rotation3d(rot), -scale*rot@m.compute_centroid()))
    (out/'aligned').mkdir()
    m.write(out/'aligned')
    opts = pc.UndistortCameraOptions(max_image_size=size)
    pc.undistort_images(out/'scene',out/'aligned',folder,undistort_options=opts)
    m = pc.Reconstruction(out/'scene/sparse')
    m.export_PLY(out/'sparse.ply')
    views = []
    for i in m.images.values():
        pose = i.cam_from_world().matrix()
        K = i.camera.calibration_matrix()
        K[:2,2] -= .5  # pixel centers at integer coordinates in OpenCV
        views.append(dict(name=i.name,K=K.tolist(),world_to_camera=pose.tolist()))
    info = dict(units='metres' if baseline else 'relative', baseline=baseline,
                up='estimated from mean camera direction', input_count=len(names),
                reprojection_error=m.compute_mean_reprojection_error(), views=views)
    (out/'poses.json').write_text(json.dumps(info,indent=2))
    print('Registered',len(views),'of',len(names),flush=True)
    dense(views,np.array([p.xyz for p in m.points3D.values()]),out)


def dense(views, points, out):
    # Sweep fronto-parallel planes in inverse depth. Compare local grayscale patches.
    imgs = [cv2.imread(str(out/'scene/images'/v['name'])) for v in views]
    gray = [cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for im in imgs]
    K = np.array([v['K'] for v in views])
    P = np.array([v['world_to_camera'] for v in views])
    R,t = P[:,:,:3],P[:,:,3]
    C = -(R.transpose(0,2,1)@t[:,:,None])[:,:,0]
    (out/'depth').mkdir()
    def project(j,x):
        q = (x-C[j])@R[j].T@K[j].T
        return q[:,:2]/q[:,2:], q[:,2]
    def inside(j,uv):
        return ((uv>=0)&(uv<np.array(gray[j].shape[::-1])-1)).all(axis=1)
    neighbors = []
    for i,g in enumerate(gray):
        uv,z = project(i,points)
        visible = points[inside(i,uv)&(z>0)]
        if len(visible)<10:
            raise ValueError('Too few visible sparse points')
        def overlap(j):
            xy,d = project(j,visible)
            return np.sum(inside(j,xy)&(d>0))
        near = sorted((j for j in range(len(views)) if j!=i),key=overlap,reverse=True)[:3]
        neighbors.append(near)
        lo,hi = np.percentile((visible-C[i])@R[i,2],[1,99])
        best = np.full(g.shape,np.inf,np.float32)
        depth = np.zeros_like(best)
        for d in np.linspace(1/(hi*1.1),1/(lo*.9),96):
            costs = []
            for j in near:
                A = R[i].T.copy()
                A[:,2] += (C[i]-C[j])*d
                H = K[j]@R[j]@A@np.linalg.inv(K[i])
                warp = cv2.warpPerspective(gray[j],H,g.shape[::-1],flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
                err = cv2.absdiff(warp,g)
                err[warp==0] = 255
                costs.append(cv2.blur(err,(7,7)))
            cost = np.sort(np.stack(costs),axis=0)[:2].mean(axis=0)
            mask = cost<best
            depth[mask],best[mask] = 1/d,cost[mask]
        f = g.astype('f')
        depth[(best>28)|(cv2.blur(f*f,(7,7))-cv2.blur(f,(7,7))**2<16)] = 0
        np.save(out/'depth'/(views[i]['name']+'.npy'),depth)
    depths = [np.load(out/'depth'/(v['name']+'.npy')) for v in views]
    cloud = []
    for i,D in enumerate(depths):
        y,x = np.nonzero(D)
        xyz = (np.column_stack((x,y,np.ones(len(x))))@np.linalg.inv(K[i]).T)*D[y,x,None]@R[i]+C[i]
        keep = np.zeros(len(x),bool)
        for j in neighbors[i]:
            uv,z = project(j,xyz)
            u,v = np.rint(uv).astype(int).T
            valid = inside(j,uv)&(z>0)
            keep[valid] |= abs(depths[j][v[valid],u[valid]]-z[valid])<.015*z[valid]
        D[y[~keep],x[~keep]]=0
        np.save(out/'depth'/(views[i]['name']+'.npy'),D)
        cloud.append(np.column_stack((xyz[keep],imgs[i][y[keep],x[keep],::-1])))
    data = np.vstack(cloud)
    if len(data)<100:
        raise ValueError('Insufficient consistent depth. Inspect poses and image overlap.')
    trimesh.PointCloud(data[:,:3],colors=data[:,3:].astype('uint8')).export(str(out/'dense.ply'))
    print('Consistent samples:',len(data))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['all','reconstruct','splat','geometry'])
    p.add_argument('--images',type=Path,default=Path('data/images'))
    p.add_argument('--out',type=Path,default=Path('runs/field'))
    p.add_argument('--baseline',nargs=3,metavar=('FIRST','SECOND','METRES'))
    p.add_argument('--size',type=int,default=800)
    p.add_argument('--steps',type=int,default=500)
    p.add_argument('--cell',type=float)
    args=p.parse_args()
    if args.stage in ('all','reconstruct'):
        reconstruct(args.images,args.out,args.baseline,args.size)
    if args.stage in ('all','geometry'):
        from geometry import build
        build(args.out,args.cell)
    if args.stage in ('all','splat'):
        from splat import train
        train(args.out,args.steps)
