from pathlib import Path
import cv2,json,numpy as np,subprocess
import street_camera as cam

def read(path):
    with path.open('rb') as f:
        while True:
            row=f.readline()
            if not row:raise ValueError('Missing PLY header')
            if row.strip()==b'end_header':break
        a=np.fromfile(f,'<f4').reshape(-1,17)
    axes=np.exp(a[:,10:13,None])*np.eye(3)
    return np.column_stack((a[:,:3]*30,a[:,6:9]*.28209479+.5,1/(1+np.exp(-a[:,9])),axes.reshape(-1,9)*30)).astype('f')


def view(data,angle):
    target=np.array([0.,-.045,1.25])*30
    v=np.array([np.sin(angle),0.,np.cos(angle)])
    eye=target-34*v
    R=np.stack([np.cross([0.,1.,0.],v),[0.,1.,0.],v])
    rgb,t=cam.render(data,eye,R)
    return np.clip(rgb[:,:,::-1]*255+t[:,:,None]*[39,28,17],0,255).astype('uint8'),t


def build(out):
    stats=json.loads((out/'metrics.json').read_text())
    before,after=[read(out/f'{n}.ply') for n in ('Baseline','Clean')]
    assert len(before)==stats['baseline']['points'] and len(after)==stats['final']['points']
    cam.W=720;cam.H=420;cam.F=824
    def movie(n,w,h):
        return subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{w}x{h}','-r','15','-i','-','-c:v','libx264','-preset','fast','-crf','16','-threads','3','-pix_fmt','yuv420p','-movflags','+faststart',str(out/n)],stdin=subprocess.PIPE)
    compare=movie('Compare.mp4',1440,524)
    clean=movie('Clean.mp4',720,420)
    area=[]
    for i,t in enumerate(np.linspace(0,2*np.pi,90)):
        canvas=np.full((524,1440,3),(33,24,16),np.uint8)
        row=[]
        for j,(data,heading) in enumerate([(before,'Original'),(after,'Denoised')]):
            x=j*720
            frame,tr=view(data,.16*np.sin(t))
            canvas[59:479,x:x+720]=frame
            row.append(int(np.sum(tr<.5)))
            cv2.putText(canvas,heading,(x+26,38),0,.79,(230,234,232) if not j else (180,239,126),2,cv2.LINE_AA)
            cv2.putText(canvas,f'{len(data):,} splats',(x+480,38),0,.61,(194,194,189),1,cv2.LINE_AA)
            cv2.putText(canvas,'Taj Mahal   /   South facade     +     Same camera and scale',(x+26,509),0,.55,(186,176,157),1,cv2.LINE_AA)
        area.append(row)
        if i in (0,22,67):cv2.imwrite(str(out/f'frame{i}.png'),canvas)
        if i==0:cv2.imwrite(str(out/'small.jpg'),cv2.resize(canvas,(960,350),interpolation=cv2.INTER_AREA))
        compare.stdin.write(canvas.tobytes());clean.stdin.write(frame.tobytes())
    for p in [compare,clean]:
        p.stdin.close()
        assert p.wait()==0
    area=np.array(area)
    print('Silhouette ratio',area[:,1].sum()/area[:,0].sum())
    np.savetxt(out/'coverage.csv',area,delimiter=',',fmt='%d',header='before,after')


if __name__=='__main__':
    import sys
    build(Path(sys.argv[1] if len(sys.argv)>1 else 'runs/denoised'))
