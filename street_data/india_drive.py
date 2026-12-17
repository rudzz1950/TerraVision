from rover_model import mj,xml
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np,cv2,json
p=Path('runs/india/street')
g=np.load(p/'grid.npz')
row,l,r=g['route']
import sys
if '--single-view-demo' not in sys.argv:
    support=np.load(p/'consistency/support.npz')['safe']
    if not support[row,l:r+1].all():
        raise SystemExit('No multi-view support for full footprint on this route. Simulation withheld.')
s=.2
assert r-l>=12
h=g['height'][row-5:row+6,l-5:r+6]
base=h.min()
tree=ET.fromstring(xml)
tree.find('asset/hfield').attrib.update(nrow=str(len(h)),ncol=str(h.shape[1]),size=f'{(h.shape[1]-1)*s/2} 1 {np.ptp(h)} .1')
tree.find('worldbody/geom').set('pos',f'{(r-l)*s/2} 0 {base}')
tree.find('worldbody/body').set('pos',f'0 0 {h[5,5]+.19}')
ET.ElementTree(tree).write(p/'world.xml')
np.save(p/'heightfield.npy',h)
m=mj.MjModel.from_xml_path(str(p/'world.xml'))
m.hfield_data[:]=((h-base)/np.ptp(h)).ravel()
d=mj.MjData(m)
for _ in range(200):mj.mj_step(m,d)
log=[];status='timeout'
for i in range(400):
    x,y,z=d.qpos[:3];q=d.qpos[3:7]
    yaw=np.arctan2(2*(q[0]*q[3]+q[1]*q[2]),1-2*(q[2]**2+q[3]**2))
    log.append([i*.05,x,y,z,yaw,d.ncon])
    if d.xmat[1,8]<.8:status='tilt';break
    if not g['safe'][row+round(y/s),l+round(x/s)]:status='map stop';break
    if x>=(r-l)*s-.18:status='goal';break
    turn=np.clip(5*(-1.3*y-yaw),-2,2)
    d.ctrl[:]=3.7+turn*np.array([1,-1,1,-1])
    for _ in range(25):mj.mj_step(m,d)
np.savetxt(p/'drive.csv',log,delimiter=',',header='time,x,y,z,yaw,contacts')
print(status,log[-1],max(abs(a[2]) for a in log))
im=np.array([[36,26,20],[84,155,42],[66,76,207]],'u1')[g['state'][row-12:row+13,l-8:r+9]]
im=cv2.resize(im,None,fx=15,fy=15,interpolation=0)
pts=np.rint((np.array(log)[:,1:3]/s+[8,12])*15+7).astype('i')
cv2.polylines(im,[pts],False,(20,235,255),4)
for pt in pts[::20]:cv2.circle(im,pt,5,(255,255,255),-1)
cv2.imwrite(str(p/'drive.png'),im[::-1])
(p/'result.json').write_text(json.dumps(dict(status=status,x=x,elapsed=log[-1][0],max_cross_track=max(abs(a[2]) for a in log))))
