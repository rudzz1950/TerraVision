import numpy as np,cv2,json,subprocess,sys
from pathlib import Path
from scipy.spatial.transform import Rotation
import street_camera as cam
cam.W=1280;cam.H=800;cam.F=1100.
out=Path('runs/paired/map3d')
with open(out/'Intersection.ply','rb') as f:
    while f.readline().strip()!=b'end_header':pass
    d=np.fromfile(f,'<f4').reshape(-1,17)
axes=Rotation.from_quat(d[:,[14,15,16,13]]).as_matrix().transpose(0,2,1)*np.exp(d[:,10:13,None])
data=np.column_stack([d[:,:3],d[:,6:9]*.28209479+.5,1/(1+np.exp(-d[:,9])),axes.reshape(-1,9)]).astype('f')
def view(yaw,pitch,distance,target=(0,3,2)):
    a,b=np.deg2rad([yaw,pitch])
    o=distance*np.array([np.sin(a)*np.cos(b),-np.cos(a)*np.cos(b),np.sin(b)])
    f=-o/distance
    x=np.array([np.cos(a),np.sin(a),0])
    mat=np.stack([x,np.cross(f,x),f])
    rgb,tr=cam.render(data,o+target,mat)
    return np.clip(rgb[:,:,::-1]*255+tr[:,:,None]*[34,25,18],0,255).astype('uint8')
for i,v in enumerate([(15,42,86),(-17,32,72),(0,89,76),(21,15,45,(0,10,4))]):
    frame=view(*v)
    cv2.imwrite(str(out/f'map{i}.jpg'),frame,[1,95])
    cv2.imwrite(str(out/f'thumb{i}.jpg'),cv2.resize(frame,(640,400),interpolation=3))
if '--video' in sys.argv:
    proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1280x800','-r','18','-i','-','-c:v','libx264','-preset','veryfast','-crf','16','-threads','4','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'StaticFlight.mp4')],stdin=subprocess.PIPE)
    for t in np.linspace(0,1,108):
        s=(1-np.cos(t*np.pi))/2
        frame=view(25*np.sin(t*1.6*np.pi),84-62*s,80-24*s,(0,2+6*s,2+2*s))
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    assert proc.wait()==0
