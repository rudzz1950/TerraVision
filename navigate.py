from rover_model import xml,mj,np
from pathlib import Path
import sys,cv2,trimesh
from street_camera import depthmap,render,load,W,H,F
from scipy.spatial.transform import Rotation
from outdoor import start
# World model. Obstacle coordinates are used only by simulation and evaluation.
road=np.load('street.npy')[660:727,1280:1421]
assert np.isfinite(road).all()
spawn=(-40.,-21.35,.32)
box=np.array([-37.5,float(sys.argv[1]),.49])
extent=np.array([.245,.21,.41])
def fmt(a):return ' '.join(map(str,a))
world=xml.replace(fmt(start),fmt(spawn)).replace('nrow="31" ncol="101"','nrow="67" ncol="141"')
world=world.replace('2.5 .75 '+str(np.ptp(np.load('terrain.npy')[678:709,1297:1398])),'3.5 1.65 '+str(np.ptp(road)))
world=world.replace('-37.65 -21.35 '+str(np.load('terrain.npy')[678:709,1297:1398].min()),'-37.5 -21.35 '+str(road.min()))
world=world.replace('<worldbody>',f'<worldbody><geom name="barrier" type="box" pos="{fmt(box)}" size="{fmt(extent)}" rgba="1 .32 .03 1"/>')
world=world.replace('kv="3"','kv="8"').replace('forcerange="-4 4"','forcerange="-12 12"').replace('type="cylinder"','type="cylinder" friction=".65 .005 .0001" priority="2"')
m=mj.MjModel.from_xml_string(world)
m.hfield_data[:]=((road-road.min())/np.ptp(road)).ravel()
d=mj.MjData(m)
obj=trimesh.creation.box(2*extent)
bv=obj.vertices+box
quick='--quick' in sys.argv
from fusion.policy import veto
policy='route' if '--fused-map' in sys.argv else ('geometric' if '--geometry-map' in sys.argv else None)
if policy and '--straight' in sys.argv: raise ValueError('Choose either a map policy or the straight control')
if policy:
    with np.load('runs/fusion/outdoor/map.npz') as maps:
        mapped={k:maps[k] for k in [policy,'origin','cell']}
stopped=False
if not quick:
    verts,faces,data,M=load()
    folder=Path('runs/outdoor/autonomy')
    if policy:folder=Path('runs/fusion')/('drive_'+policy)
    folder.mkdir(exist_ok=True)
    (folder/'world.xml').write_text(world)
    np.save(folder/'ground.npy',road)
# Detect elevated pixels corroborated by warm marker color.
# Track their approximate bounds with simulated odometry after leaving camera FOV.
from fusion.pilot import Pilot
pilot=Pilot(spawn)
log=[]
hits=0
for k in range(200):mj.mj_step(m,d)
for i in range(115):
    mj.mj_forward(m,d)
    o=d.cam_xpos[0].copy()
    A=d.cam_xmat[0].reshape(3,3).copy()*[1,-1,-1]
    dz=depthmap(((bv-o)@A).astype('f'),np.array(obj.faces,dtype='i'))
    if quick:
        z=np.full_like(dz,np.inf)
        rgb=np.zeros((H,W,3),np.uint8)
    else:
        z=depthmap(((verts-o)@A).astype('f'),faces)
        image,_=render(data,o@M.T,A.T@M.T)
        rgb=np.clip(image[:,:,::-1]*255,0,255).astype('uint8')
    mask=dz<z
    z[mask]=dz[mask]
    rgb[mask]=[8,84,248]
    stripe=mask & (np.abs((np.indices(z.shape)[0]-H/2))<5)
    rgb[stripe]=[225,235,249]
    z[~np.isfinite(z)]=0
    ctrl,mode,count=pilot.step(rgb,z,o,A,d.qpos.copy())
    if policy and veto(mapped,policy,d.qpos[:2],A[:2,2]):
        ctrl[:]=0
        mode='MAP VETO'
        stopped=True
    if '--straight' in sys.argv and quick:ctrl[:]=4.2;mode='STRAIGHT'
    if not quick:
        cv2.imwrite(str(folder/f'rgb{i:03}.png'),rgb)
        cv2.imwrite(str(folder/f'depth{i:03}.png'),np.clip(np.rint(z*1000),0,65535).astype('uint16'))
    log.append([i/10,*d.qpos[:7],*o,*A.ravel(),*ctrl,count,mode,hits])
    if i%10==0:print(i,d.qpos[:3],mode,count,hits,flush=True)
    if stopped or d.qpos[0]>-35.05:break
    d.ctrl[:]=ctrl
    for _ in range(50):
        mj.mj_step(m,d)
        hits+=int(np.any(d.contact.geom==m.geom('barrier').id))
    if abs(d.qpos[1]-spawn[1])>1.32:break
print('Result',d.qpos[:3],hits,pilot.obstacle)
if not quick:
    import csv
    with open(folder/'dash.csv','w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('time x y z qw qx qy qz cx cy cz r00 r01 r02 r10 r11 r12 r20 r21 r22 rear_right rear_left front_right front_left pixels state collision_steps'.split())
        writer.writerows(log)
if stopped:print('Map veto. Route not completed.')
elif '--straight' in sys.argv:assert hits>0
else:assert hits==0 and d.qpos[0]>-36 and pilot.obstacle is not None
