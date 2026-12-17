from rover_model import *
from pathlib import Path
import trimesh
from scipy.ndimage import maximum_filter,minimum_filter
from street_camera import depthmap,W,H,F
root=Path('runs/bridge');root.mkdir(exist_ok=True)
src=Path('data/bridge/simplified_mesh.obj')
if src.exists():
    mesh=trimesh.load(src,process=False)
    v,f=np.asarray(mesh.vertices),np.asarray(mesh.faces)
else:
    geo=np.load('bridge_geo.npz')
    v,f=geo['v'],geo['f']
# Orthographic projection of a 120 m square. 10cm per pixel.
import cv2
origin=np.array([-192,26])
h=np.full((1201,1201),-np.inf)
for tri in v[f]:
    pt=10*(tri[:,:2]-origin)
    lo=np.maximum(np.ceil(pt.min(0)).astype(int),0)
    hi=np.minimum(np.floor(pt.max(0)).astype(int),1200)
    if (lo>hi).any():continue
    a,b,c=pt
    B=np.array([b-a,c-a])
    if abs(np.linalg.det(B))<1e-5:continue
    y,x=np.mgrid[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
    u,r=((np.column_stack((x.ravel(),y.ravel()))-a)@np.linalg.inv(B)).T
    mask=(u>=0)&(r>=0)&(u+r<=1)
    height=(1-u-r)*tri[0,2]+u*tri[1,2]+r*tri[2,2]
    np.maximum.at(h,(y.ravel()[mask],x.ravel()[mask]),height[mask])
h[~np.isfinite(h)]=100
diff=maximum_filter(h,(35,75))-minimum_filter(h,(35,75))
diff[(h> -72)|(np.indices(h.shape)[0]<40)|(np.indices(h.shape)[1]<40)]=999
diff[-40:]=999;diff[:,-40:]=999
y,x=np.unravel_index(diff.argmin(),h.shape)
road=h[y-16:y+17,x-35:x+36]
X,Y=origin+[x*.1,y*.1]
print('Bridge',X,Y,road.min(),road.max())
assert np.ptp(road)<.5
from xml.etree import ElementTree as ET
tree=ET.fromstring(xml)
tree.find('asset/hfield').attrib.update(nrow='33',ncol='71',size=f'3.5 1.6 {max(np.ptp(road),.001)} .1')
tree.find('worldbody/geom').set('pos',f'{X} {Y} {road.min()}')
tree.find('worldbody/body').set('pos',f'{X-2} {Y} {road[16,15]+.19}')
model=mj.MjModel.from_xml_string(ET.tostring(tree,encoding='unicode'))
model.hfield_data[:]=((road-road.min())/max(np.ptp(road),.001)).ravel()
state=mj.MjData(model)
state.ctrl[:]=3.14
traj=[]
for i in range(2000):
    mj.mj_step(model,state)
    if i%50==49:traj.append([state.time,*state.qpos[:7],state.ncon])
print('displacement',state.qpos[0]-X+2,state.ncon)
np.savetxt(root/'drive.csv',traj,delimiter=',')
A=state.cam_xmat[0].reshape(3,3)*[1,-1,-1]
o=state.cam_xpos[0]
Z=depthmap(((v-o)@A).astype('f'),f)
Z[~np.isfinite(Z)]=0
np.savez(root/'camera.npz',A=A,o=o,Z=Z)
cv2.imwrite(str(root/'depth.png'),cv2.applyColorMap((255*np.exp(-Z/9)*(Z>0)).astype('uint8'),cv2.COLORMAP_INFERNO))
assert state.qpos[0]-X+2>1 and state.ncon
