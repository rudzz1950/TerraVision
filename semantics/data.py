from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import trimesh
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/semantics'
NAMES=['Building','Greenhouse','Impervious surface','Other soil','Herbaceous','Vineyard','Brushwood','Infrastructure','Swimming pool','Water','Deciduous','Coniferous','Bridge','Agricultural soil','Soil under vegetation']
COLORS=np.array([[232,102,78],[228,168,245],[150,169,195],[173,123,99],[173,220,87],[184,109,222],[66,188,128],[255,186,61],[121,231,248],[39,124,229],[14,138,88],[30,92,88],[229,87,151],[229,183,114],[120,93,67]],dtype='uint8')

def prepare(name):
    out=OUT/name
    out.mkdir(parents=True,exist_ok=True)
    if name=='outdoor':
        mesh=trimesh.load(str(ROOT.parent/'outdoor_test_1.ply'),process=False)
        xyz=np.array(mesh.vertices,dtype='f')
        with open(ROOT.parent/'outdoor_test_1_3dgs.ply','rb') as f:
            while f.readline().strip()!=b'end_header':
                if f.tell()>2048:raise ValueError('Unexpected PLY format')
            spl=np.memmap(f,mode='r',dtype='<f4',offset=f.tell(),shape=(14438901,15))
        # Finest Gaussian level, transformed from splat camera convention into mesh coordinates.
        ids=np.flatnonzero((spl[:,14]==0)&(spl[:,9]>-2))
        tree=cKDTree(spl[ids,:3]*[1,-1,1])
        dist,nn=tree.query(xyz[:,[0,2,1]],workers=3)
        rgb=np.clip(255*(.5+.28209479177*spl[ids[nn],6:9]),0,255).round().astype('uint8')
        print('transfer distance',np.percentile(dist,[50,90,99]),flush=True)
        np.save(out/'rgb_distance.npy',dist.astype('f'))
    else:
        cloud=trimesh.load(str(ROOT/'runs/vines/dense.ply'),process=False)
        xyz=np.array(cloud.vertices,dtype='f')
        rgb=np.ascontiguousarray(cloud.colors[:,:3])
    assert np.isfinite(xyz).all()
    print(name,xyz.shape,np.percentile(xyz,[0,1,99,100],axis=0))
    np.save(out/'xyz.npy',xyz)
    np.save(out/'rgb.npy',rgb)

if __name__=='__main__':
    for name in ['vineyard','outdoor']:prepare(name)
