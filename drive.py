from outdoor import *
import mujoco as mj
import json
wheels=''
motors=''
for i,(x,y,z) in enumerate(offsets):
    wheels+=f'<body pos="{x} {y} 0"><joint name="w{i}" axis="0 1 0"/><geom type="cylinder" size=".125 .045" euler="90 0 0" mass="1"/></body>'
    motors+=f'<velocity joint="w{i}" kv="3" ctrlrange="-5 5" forcerange="-4 4"/>'
xml=f"""<mujoco>
<option timestep=".002" cone="elliptic"/>
<asset><hfield name="road" nrow="31" ncol="101" size="2.5 .75 {np.ptp(patch)} .1"/></asset>
<worldbody><geom type="hfield" hfield="road" pos="-37.65 -21.35 {patch.min()}"/>
<body pos="{' '.join(map(str,start))}"><freejoint/><geom type="box" size=".30 .21 .07" mass="12"/>{wheels}</body>
</worldbody><actuator>{motors}</actuator></mujoco>"""
m=mj.MjModel.from_xml_string(xml)
m.hfield_data[:]=((patch-patch.min())/np.ptp(patch)).ravel()
d=mj.MjData(m)
d.ctrl[:]=np.pi
rows=[]
for i in range(2000):
    mj.mj_step(m,d)
    if i%10==9: rows.append([d.time,*d.qpos[:7],d.ncon])
np.savetxt(root/'trajectory.csv',rows,delimiter=',',header='t,x,y,z,qw,qx,qy,qz,contacts')
print(start,rows[-1],d.qpos[:3]-start)
assert d.qpos[0]-start[0]>1 and abs(d.qpos[1]-start[1])<.35 and d.ncon and min(abs(r[4]) for r in rows)>.95
