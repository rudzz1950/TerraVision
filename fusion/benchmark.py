"""Paired MuJoCo trials with exact pose keyed reuse of static camera renders."""
from rover_model import mj
from fusion.pilot import Pilot
from fusion.audit import root,np,cv2
from street_camera import load,depthmap,render,W,H
import xml.etree.ElementTree as ET
from pathlib import Path
import csv,trimesh
from functools import lru_cache
from scipy.spatial.transform import Rotation
from .policy import veto

def main(adapt=False):
    dest=Path("runs/adapt") if adapt else root
    run=Path('runs/outdoor/autonomy')
    road=np.load(run/'ground.npy')
    a=dict(np.load(root/'outdoor/map.npz'))
    if adapt:a=dict(np.load(dest/"outdoor_map.npz"))
    verts,faces,data,M=load()
    @lru_cache(maxsize=120)
    def background(origin,axes):
        o=np.frombuffer(origin,'d')
        A=np.frombuffer(axes,'d').reshape(3,3)
        z=depthmap(((verts-o)@A).astype('f'),faces)
        color,_=render(data,o@M.T,A.T@M.T)
        return z,np.clip(color[:,:,::-1]*255,0,255).astype('uint8')
    cases=[('right',-21.47),('left',-21.23)]
    stats=[]
    for case,y in cases:
        tree=ET.parse(run/'world.xml')
        obstacle=tree.find('worldbody/geom')
        box=np.fromstring(obstacle.get('pos'),sep=' ')
        box[1]=y
        obstacle.set('pos',' '.join(map(str,box)))
        obj=trimesh.creation.box(2*np.fromstring(obstacle.get('size'),sep=' '))
        bv=obj.vertices+box
        m=mj.MjModel.from_xml_string(ET.tostring(tree.getroot(),encoding='unicode'))
        m.hfield_data[:]=((road-road.min())/np.ptp(road)).ravel()
        spawn=m.qpos0[:3]
        for policy in ['adapted'] if adapt else ['rgbd','geometric','route']:
            pilot=Pilot(spawn,a if adapt else None)
            d=mj.MjData(m)
            for _ in range(200):mj.mj_step(m,d)
            log=[];hits=0;reason='timeout'
            for i in range(115):
                mj.mj_forward(m,d)
                o=d.cam_xpos[0].copy()
                A=d.cam_xmat[0].reshape(3,3).copy()*[1,-1,-1]
                base,im=background(o.tobytes(),A.tobytes())
                z=base.copy();rgb=im.copy()
                dz=depthmap(((bv-o)@A).astype('f'),np.array(obj.faces,dtype='i'))
                mask=dz<z;z[mask]=dz[mask];z[~np.isfinite(z)]=0
                rgb[mask]=[8,84,248]
                rgb[mask&(abs(np.arange(H)[:,None]-H/2)<5)]=[225,235,249]
                ctrl,mode,count=pilot.step(rgb,z,o,A,d.qpos.copy())
                if not i:cv2.imwrite(str(dest/(case+'_start.jpg')),rgb)
                stop=policy!='rgbd' and veto(a,"geometric" if adapt else policy,d.qpos[:2],A[:2,2])
                log.append([i*.1,*d.qpos[:3],mode,count,int(stop),hits])
                if d.qpos[0]>-35.05:reason='goal';break
                if stop:reason='map veto';break
                d.ctrl[:]=ctrl
                for _ in range(50):
                    mj.mj_step(m,d)
                    hits+=int(np.any(d.contact.geom==m.geom('barrier').id))
                if abs(d.qpos[1]-spawn[1])>1.32:reason='boundary';break
            with (dest/f'{case}_{policy}.csv').open('w',newline='') as f:
                w=csv.writer(f);w.writerow('time x y z command marker_pixels veto contact_steps'.split());w.writerows(log)
            row=[case,policy,reason,round(float(d.qpos[0]-spawn[0]),3),round(float(d.time-.4),2),hits]
            stats.append(row);print(row,flush=True)
            with (dest/'benchmark.csv').open('w',newline='') as f:
                w=csv.writer(f);w.writerow('case policy result forward_m seconds barrier_contact_steps'.split());w.writerows(stats)
if __name__=='__main__':
    import sys
    main('--adapt' in sys.argv)
