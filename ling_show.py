from pathlib import Path
import numpy as np,cv2,subprocess
import street_camera as cam
out=Path('runs/ling_hd')
a=np.load(out/'points.npy')
cam.W=960;cam.H=540;cam.F=1100
axes=a[:,6,None,None]*np.eye(3)*.72
data=np.column_stack((a[:,:3]*30,a[:,3:6]/255,np.full(len(a),.85815),axes.reshape(-1,9)*30)).astype('f')
def view(angle):
    target=np.array([0.,-.045,1.25])*30
    v=np.array([np.sin(angle),0.,np.cos(angle)])
    eye=target-34*v
    R=np.stack([np.cross([0.,1.,0.],v),[0.,1.,0.],v])
    rgb,t=cam.render(data,eye,R)
    return np.clip(rgb[:,:,::-1]*255+t[:,:,None]*[39,28,17],0,255).astype('uint8')
proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','960x540','-r','15','-i','-','-an','-c:v','libx264','-crf','16','-threads','3','-pix_fmt','yuv420p',str(out/'Exterior.mp4')],stdin=subprocess.PIPE)
for i,t in enumerate(np.linspace(0,2*np.pi,90)):
    im=view(.16*np.sin(t))
    if i==0:
        cv2.imwrite(str(out/'Exterior.png'),im)
        cv2.imwrite(str(out/'small.jpg'),cv2.resize(im,(480,270)))
    proc.stdin.write(im.tobytes())
proc.stdin.close()
assert proc.wait()==0
