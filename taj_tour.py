import taj_render as r
from taj_render import np,cv2,subprocess,out
p=r.p
proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','960x540','-r','15','-i','-','-an','-c:v','libx264','-crf','17','-threads','3','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'Tour.mp4')],stdin=subprocess.PIPE)
def emit(eye,target,f,label):
    im=r.frame(eye,target,f)
    cv2.rectangle(im,(0,495),(960,539),(39,28,17),-1)
    cv2.putText(im,label,(18,523),0,.56,(194,235,230),1,cv2.LINE_AA)
    cv2.putText(im,'TAJ MAHAL   /   APPROXIMATE MODEL',(617,523),0,.5,(209,201,188),1,cv2.LINE_AA)
    proc.stdin.write(im.tobytes())
for t in np.linspace(0,1,60):
    u=(1-np.cos(t*np.pi))/2
    emit([100*(1-u),-145,96-82*u],[0,0,16+4*u],.93,'01   /   Aerial to south facade')
print('exterior complete',flush=True)
r.p=p[(abs(p[:,0])<29)&(p[:,1]>-35)&(p[:,2]<26)]
for i,y in enumerate(np.linspace(-40,-7.5,83)):
    emit([0,y,1.8],[0,1,1.8],.54,'02   /   South passage  -  inferred from plan')
    if i in [22,45,69]:
        cv2.imwrite(str(out/f'check{i}.jpg'),r.frame([0,y,1.8],[0,1,1.8],.54,480))
print('passage complete',flush=True)
r.p=p[(abs(p[:,0])<11)&(abs(p[:,1])<11)&(p[:,2]<25)]
for t in np.linspace(0,1,47):
    u=(1-np.cos(t*np.pi))/2
    emit([0,-7.5+4.2*u,1.8+.7*u],[-.85*u,0,1.8-.62*u],.54,'03   /   Central chamber  -  estimated placement')
proc.stdin.close()
assert proc.wait()==0
