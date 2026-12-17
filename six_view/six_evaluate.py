from pathlib import Path
import cv2,numpy as np,json
base=Path('runs/india')
dest=base/'six_joint'
from .six_metrics import compare
def card(im,name):
    a=cv2.copyMakeBorder(im,34,0,0,0,cv2.BORDER_CONSTANT,value=(37,27,18))
    cv2.putText(a,name,(9,23),0,.55,(245,245,245),1,cv2.LINE_AA)
    return a
ref=np.load(base/'ride360/grid.npz')
results={};maps=[]
for name,title in zip(['six','six_cal','six_ba','six_joint'],['Previous six directions','Corrected intrinsics','GPS bundle adjustment','Joint depth optimisation']):
    p=base/name
    g=np.load(p/'grid.npz');s=np.load(p/'consistency/support.npz')
    dx,dy=np.rint((ref['origin']-g['origin'])/.2).astype(int)
    h,w=ref['state'].shape
    q=np.zeros((h,w,3),'u1');q[:]=[40,30,23]
    def crop(a):return a[dy:dy+h,dx:dx+w]
    q[crop(g['state'])==1]=[99,83,67]
    q[crop(s['valid'])]=[50,179,247]
    q[crop(s['safe'])]=[107,248,71]
    im=cv2.resize(q[::-1],None,fx=3,fy=3,interpolation=0)
    row,l,r=ref['route']
    cv2.rectangle(im,(3*l,(h-row-2)*3),(3*r+2,(h-row+1)*3),(255,255,255),1)
    a=json.loads((p/'consistency/metrics.json').read_text())
    a['longer_pairs']=compare(p)
    a['common_cells']=[int(crop(s[k]).sum()) for k in ['valid','safe']]
    if name!='six_cal':maps.append(card(im,title))
    if name in ['six','six_joint']:
        rgb=cv2.imread(str(base/'six/scene/images/00.png'))
        pred=cv2.imread(str(p/'preview.png'))
        a['front_mae']=np.mean(abs(rgb.astype(float)-pred)[cv2.imread(str(p/'00.png'),0)==0])
    print(name,a['longer_pairs'],a['common_cells'],a.get('front_mae'))
    results[name]=a
(dest/'comparison.json').write_text(json.dumps(results,indent=2))
cv2.imwrite(str(dest/'maps.png'),np.vstack(maps))
read=lambda p:cv2.imread(str(p))
cv2.imwrite(str(dest/'comparison.png'),np.hstack([card(rgb,'Masked RGB'),card(read(base/'six/preview.png'),'Previous six directions'),card(pred,'Optimised')]))
items=[card(read(dest/f'view_{14*j+8:02}.png'),name) for j,name in enumerate(['Forward','Right','Rear','Left','Up','Down'])]
cv2.imwrite(str(dest/'directions.png'),np.vstack([np.hstack(items[:3]),np.hstack(items[3:])]))
a=np.frombuffer((dest/'splats.ply').read_bytes().split(b'end_header\n')[1],'<f4').reshape(-1,17)
assert a.shape==(100000,17) and np.isfinite(a).all()
