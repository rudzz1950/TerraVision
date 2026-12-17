from pathlib import Path
import numpy as np,cv2
from scipy.spatial.transform import Rotation
src=Path('runs/india/ride360')
out=src.parent/'six'
faces=['front','right','back','left','up','down']
rot=Rotation.from_euler('xyz',[[0,0,0],[0,90,0],[0,180,0],[0,-90,0],[90,0,0],[-90,0,0]],degrees=True).as_matrix()
def extract():
    y,x=(np.mgrid[:518,:518]-258.5)*np.tan(np.deg2rad(50))/259
    for j,name in enumerate(faces):
        p=out/name;p.mkdir(exist_ok=True,parents=True)
        a,b,c=(np.stack([x,y,np.ones_like(x)],2)@rot[j].T).transpose(2,0,1)
        u=((np.arctan2(a,c)/(2*np.pi)+.25)%1*2048-.5).astype('f')
        v=np.clip((np.arctan2(b,np.hypot(a,c))/np.pi+.5)*1024-.5,0,1023).astype('f')
        for i in range(14):
            im=cv2.imread(str(src/f'{i+2:02}.jpg'))
            assert im.shape[:2]==(1024,2048)
            img=cv2.remap(im,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
            path=p/f'{i:02}.png'
            if not j:
                original=cv2.imread(str(src/'frames'/f'{i+2:02}.png'))
                assert np.mean(cv2.absdiff(img,original))<.05
                img=original
            assert cv2.imwrite(str(path),img)
if __name__=='__main__':
    extract()
    from ling import load,infer,torch
    model=load()
    for name in faces[1:]:
        p=out/name
        if not (p/'sequence.npz').exists():
            print(name,flush=True)
            infer(model,sorted(p.glob('*.png')),p/'sequence.npz',308)
            model.clean_kv_cache();torch.cuda.empty_cache()
