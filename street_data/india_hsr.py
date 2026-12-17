"""Build the Bengaluru geographic prior from cached public data."""
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np, networkx as nx, cv2, json,trimesh
from PIL import Image
p=Path('runs/india')
root=ET.parse(p/'hsr.osm')
ll={n.get('id'):[float(n.get('lon')),float(n.get('lat'))] for n in root.findall('node')}
center=np.array([77.64,12.914])
scale=np.array([108520.,110630.])
xy={k:(v-center)*scale for k,v in ll.items()}
G=nx.DiGraph()
img=np.zeros((1101,1101,3),np.uint8)
img[:]=[42,32,23]
def pixel(a):return np.rint(a*[1,-1]+550).astype('i')
for w in root.findall('way'):
    t={e.get('k'):e.get('v') for e in w.findall('tag')}
    road=t.get('highway')
    if road not in 'primary secondary tertiary residential unclassified living_street service'.split():continue
    if t.get('access') in ['private','no'] or t.get('motor_vehicle') in ['private','no']:continue
    ids=[n.get('ref') for n in w.findall('nd')]
    one=t.get('oneway','yes' if t.get('junction')=='roundabout' else 'no')
    if one=='-1':ids.reverse()
    for i,j in zip(ids,ids[1:]):
        if any(np.any(abs(xy[k])>[542,550]) for k in [i,j]):continue
        d=np.linalg.norm(xy[i]-xy[j])
        G.add_edge(i,j,weight=d)
        if one not in ['yes','true','1','-1']:G.add_edge(j,i,weight=d)
        major=road in ('primary','secondary','tertiary')
        cv2.line(img,pixel(xy[i]),pixel(xy[j]),(178,167,136) if major else (104,83,63),6 if major else 2,cv2.LINE_AA)
C=max(nx.strongly_connected_components(G),key=len)
a,b=[min(sorted(C),key=lambda k:np.linalg.norm(xy[k]-pos)) for pos in ([-420,-395],[390,375])]
route=nx.shortest_path(G,a,b,weight='weight')
length=nx.path_weight(G,route,'weight')
pts=np.array([xy[k] for k in route])
cv2.polylines(img,[pixel(pts)],False,(70,217,251),7,cv2.LINE_AA)
for i,c in [(0,(132,233,84)),(-1,(100,101,255))]:
    cv2.circle(img,pixel(pts[i]),13,c,-1)
tile=cv2.imread(str(p/'elevation.png')).astype(float)
height=tile[:,:,2]*256+tile[:,:,1]+tile[:,:,0]/256-32768
def elevation(q):
    lon,lat=(q/scale+center).T
    u=((lon+180)/360*4096-2931)*256-.5
    v=((1-np.arcsinh(np.tan(np.radians(lat)))/np.pi)*2048-1899)*256-.5
    return cv2.remap(height,u.astype('f'),v.astype('f'),cv2.INTER_LINEAR).ravel()
y,x=np.mgrid[-550:551:10,-550:551:10]
q=np.c_[x.ravel(),y.ravel()]
z=elevation(q)
idx=np.arange(len(q)).reshape(x.shape)[:-1,:-1].ravel()
faces=np.vstack([np.c_[idx,idx+1,idx+112],np.c_[idx,idx+112,idx+111]])
texture=trimesh.visual.texture.TextureVisuals(uv=q/1100+.5,image=Image.fromarray(img[:,:,::-1]))
mesh=trimesh.Trimesh(np.c_[q,z-z.min()],faces,visual=texture,process=False)
mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi/2,[1,0,0]))
mesh.export(p/'HSR.glb')
assert len(trimesh.load(p/'HSR.glb',force='mesh').faces)==len(faces)
attrib='(c) OpenStreetMap contributors, ODbL | Terrain via AWS Terrain Tiles / Mapzen'
meta=dict(origin_lonlat=center.tolist(),elevation_origin_m=float(z.min()),distance_m=round(length,1),nodes=len(G),edges=G.size(),attribution=attrib)
(p/'route.geojson').write_text(json.dumps(dict(type='Feature',properties=meta,geometry=dict(type='LineString',coordinates=[ll[k] for k in route]))))
np.savez(p/'reference.npz',xy=q,z=z,route_xy=pts,route_z=elevation(pts),origin=center,scale=scale)
print(meta,z.max())
img=cv2.copyMakeBorder(img,90,60,0,0,cv2.BORDER_CONSTANT,value=(30,23,16))
for y,s,size in [(58,'HSR Layout   /   Bengaluru     %.2f km route'%(length/1000),1),(1228,attrib,.65)]:
    cv2.putText(img,s,(30,y),0,size,(245,244,230),2,cv2.LINE_AA)
cv2.imwrite(str(p/'overview.png'),cv2.resize(img,(660,750),interpolation=cv2.INTER_AREA))
