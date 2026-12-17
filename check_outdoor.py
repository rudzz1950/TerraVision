import sys
sys.path.insert(0,'.deps')
from pxr import Usd
import numpy as np,trimesh
from scipy.spatial import cKDTree
m=trimesh.load('../outdoor_test_1.ply',process=False)
s=Usd.Stage.Open('../outdoor_test_1_3dgs.usdc')
p=s.GetPrimAtPath('/World/office_gaussian/gaussians')
a=p.GetAttribute('positions').Get()
print(len(a),m.bounds)
b=np.asarray(a)[::300].copy()
t=cKDTree(m.vertices)
for y in [1,-1]:
 for z in [1,-1]:
  q=b[:,[0,2,1]]*[1,y,z]
  print(y,z,np.percentile(t.query(q)[0],[10,50,90]))
print(np.percentile(m.vertices[:,2],[1,10,20,30,40,50,60,70,80,90]))
print(m.faces.shape,m.area)
