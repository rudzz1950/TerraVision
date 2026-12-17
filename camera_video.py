import cv2, numpy as np, subprocess
from pathlib import Path
r=Path('runs/outdoor/ride')
p=np.load(r/'poses.npz')
def label(im,x,y,text,size=.52,color=(225,231,233)):
    cv2.putText(im,text,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
def palette(z):
    return cv2.applyColorMap(np.clip(255-215*np.log(np.maximum(z,1))/np.log(30),40,255).astype('uint8'),cv2.COLORMAP_INFERNO)
def encoder(name,w,h):
    return subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{w}x{h}','-r','10','-i','-','-c:v','libx264','-preset','fast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(r/name)],stdin=subprocess.PIPE)
vid=encoder('Rover.mp4',1088,456)
rgb=encoder('RGB.mp4',512,320)
depth=encoder('Depth.mp4',512,320)
coverage=[]
for i,t in enumerate(p['time']):
    im=np.full((456,1088,3),[28,22,17],np.uint8)
    a=cv2.imread(str(r/f'rgb{i:03}.png'))
    z=cv2.imread(str(r/f'depth{i:03}.png'),-1)*.001
    b=palette(z)
    b[z==0]=0
    coverage.append((z>0).mean())
    im[62:382,24:536]=a
    im[62:382,552:1064]=b
    label(im,24,38,'01   RGB   /   Gaussian splats',.64)
    label(im,552,38,'02   Depth   /   Mesh',.64)
    label(im,965,38,f'{t:04.1f} s',.6,(187,233,106))
    delta=p['rover'][i,0]+39.15
    label(im,24,423,'MUJOCO    /    FRONT CAMERA',.52,(187,233,106))
    label(im,340,423,f'{delta:.2f} m forward')
    im[403:414,556:910]=palette(np.geomspace(1,30,354)[None,:])
    for m in [1,2,5,10,20,30]:
        label(im,550+round(353*np.log(m)/np.log(30)),435,str(m)+(' m+' if m==30 else ''),.43)
    label(im,955,413,'Black',.43)
    label(im,955,434,'No return',.43)
    if i in [0,29,59]:cv2.imwrite(str(r/f'view{i}.png'),im)
    for stream,frame in [(vid,im),(rgb,a),(depth,b)]:stream.stdin.write(frame.tobytes())
for stream in [vid,rgb,depth]:
    stream.stdin.close()
    assert stream.wait()==0
print('coverage',min(coverage),max(coverage),'contacts',min(p['contacts']))
for name in ['Rover','RGB','Depth']:
    v=cv2.VideoCapture(str(r/(name+'.mp4')))
    count=0
    while v.read()[0]:count+=1
    assert count==60
    print(name,count)
