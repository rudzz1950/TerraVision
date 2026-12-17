from outdoor import *
from pxr import Usd,UsdGeom,UsdPhysics
from scipy.spatial import cKDTree
import trimesh
s=Usd.Stage.Open(str(file))
g=s.GetPrimAtPath('/World/office_gaussian/gaussians')
a=g.GetAttribute('positions').Get()
M=np.array(UsdGeom.Xformable(g).ComputeLocalToWorldTransform(0))
q=np.asarray(a)[::400].copy()@M[:3,:3]+M[3,:3]
mesh=s.GetPrimAtPath('/World/Terrain')
v=np.array(mesh.GetAttribute('points').Get())
f=np.array(mesh.GetAttribute('faceVertexIndices').Get()).reshape(-1,3)
assert len(a)==14438901 and 670000<len(f)<680067 and mesh.HasAPI(UsdPhysics.CollisionAPI)
assert len([p for p in s.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)])==4
assert not s.GetRootLayer().GetExternalReferences()
tri=v[f].astype(float);tri=tri[trimesh.triangles.area(tri)>1e-8]
tree=cKDTree(tri.mean(1))
dist=[]
for chunk in np.array_split(q,40):
    candidates=tree.query(chunk,k=12)[1]
    p=np.repeat(chunk,12,axis=0)
    closest=trimesh.triangles.closest_point(tri[candidates.flatten()],p)
    dist.extend(np.linalg.norm(closest-p,axis=1).reshape(-1,12).min(1))
print(len(q),np.percentile(dist,[50,90,95]),len(f),len(a),M)
assert np.median(dist)<.12
