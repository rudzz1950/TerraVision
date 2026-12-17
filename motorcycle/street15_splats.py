from .street15 import root
import cv2,numpy as np,shutil,json,splat
from pathlib import Path
import sys
def fit(display=False):
    d=root/('display_splats' if display else 'static_splats')
    images=d/'scene/images'
    images.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(root/('visual.ply' if display else 'static.ply'),d/'dense.ply')
    data=json.loads((root/'model/poses.json').read_text())
    views=sorted(data['views'],key=lambda v:v['name'])
    data['views']=views
    for i,v in enumerate(views):
        name=v['name']
        if display:
            shutil.copyfile(root/'blended'/f'{i:03}.png',images/name.replace('jpg','png'))
            v['name']=name.replace('jpg','png')
        else:
            shutil.copyfile(root/'model/scene/images'/name,images/name)
            v['mask']=f'{i:03}.png'
            cv2.imwrite(str(d/v['mask']),(np.load(root/(name+'.npz'))['source']!=1).astype('u1')*255)
    (d/'poses.json').write_text(json.dumps(data))
    splat.train(d,450,limit=120000,previews=range(45),enhanced=True,unmasked_previews=True)
    if display:np.save(d/'synthetic.npy',np.load(root/'visual_flags.npy')[np.load(d/'indices.npy')])
    frames=[cv2.imread(str(d/f'view_{i:02}.png')) for i in range(45)]
    h,w=frames[0].shape[:2]
    writer=cv2.VideoWriter(str(d/'render.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),3,(w,h))
    for frame in frames:writer.write(frame)
    writer.release()
    with open(d/'splats.ply','rb') as f:
        a=np.frombuffer(f.read().split(b'end_header\n')[1],'<f4').reshape(-1,17)
    assert np.isfinite(a).all() and len(a)==len(np.load(d/'indices.npy'))
    print(a.shape)
if __name__=='__main__':fit('--display' in sys.argv)
