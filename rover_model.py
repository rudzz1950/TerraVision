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
<body pos="{' '.join(map(str,start))}"><freejoint/><camera name="front" pos=".25 0 .45" xyaxes="0 -1 0 .173648 0 .984808" fovy="60.383"/><geom type="box" size=".30 .21 .07" mass="12"/>{wheels}</body>
</worldbody><actuator>{motors}</actuator></mujoco>"""
m=mj.MjModel.from_xml_string(xml)
m.hfield_data[:]=((patch-patch.min())/np.ptp(patch)).ravel()
