import numpy as np,trimesh
from scipy.ndimage import maximum_filter,minimum_filter
m=trimesh.load('../outdoor_test_1.ply',process=False)
m.update_faces(m.unique_faces() & (m.area_faces>1e-8))
v=np.asarray(m.vertices)
# Rasterize triangles at 5 cm, retaining highest surface per XY.
a,b,c=v[m.faces[np.max(v[m.faces,2],axis=1)<1.4]].transpose(1,0,2)
u=b-a
w=c-a
det=u[:,0]*w[:,1]-u[:,1]*w[:,0]
h=np.full((1800,2700),-np.inf)
origin=np.array([-105,-56])
lo=np.ceil((np.minimum(np.minimum(a,b),c)[:,:2]-origin)*20).astype(int)
hi=np.floor((np.maximum(np.maximum(a,b),c)[:,:2]-origin)*20).astype(int)
for start in range(0,len(a),20000):
 ids=np.arange(start,min(start+20000,len(a)))
 ids=ids[abs(det[ids])>1e-7]
 dx,dy=(hi[ids]-lo[ids]+1).T
 n=dx*dy
 j=np.repeat(ids,n)
 k=np.arange(len(j))-np.repeat(n.cumsum()-n,n)
 x=lo[j,0]+k%np.repeat(dx,n)
 y=lo[j,1]+k//np.repeat(dx,n)
 X,Y=(np.column_stack((x,y))*.05+origin-a[j,:2]).T
 r=(X*w[j,1]-Y*w[j,0])/det[j]
 s=(Y*u[j,0]-X*u[j,1])/det[j]
 ok=(r>=0)&(s>=0)&(r+s<=1)
 z=a[j,2]+r*u[j,2]+s*w[j,2]
 np.maximum.at(h,(y[ok],x[ok]),z[ok])
for size in [(81,161),(61,141),(51,121)]:
 with np.errstate(invalid='ignore'):
  d=maximum_filter(h,size)-minimum_filter(h,size)
 y,x=np.unravel_index(np.nanargmin(d),d.shape)
 print(size,x,y,origin+[x*.05,y*.05],h[y,x],d[y,x])
print(np.nanpercentile(h[np.isfinite(h)],[1,10,50,90,99]))
np.save('street.npy',h)
