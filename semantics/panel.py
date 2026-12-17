import cv2,numpy as np
from .data import NAMES,COLORS,OUT
import trimesh

def text(x,y,s,scale=.57,color=(216,227,236),bold=1):
    cv2.putText(im,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,bold,cv2.LINE_AA)
im=np.full((1040,1440,3),(12,21,30),np.uint8)
for i,(folder,title) in enumerate([('outdoor','Outdoor Test 1'),('vineyard','Vineyard')]):
    p=OUT/folder
    lab=np.load(p/'labels.npy')
    conf=np.load(p/'confidence.npy')
    counts=np.bincount(lab,minlength=15)
    y=i*520
    text(26,y+47,title,.94,(232,238,242),2)
    text(355,y+44,f'{len(lab):,} points   /   {100*(conf<.5).mean():.1f}% below 0.5 score',.59)
    for j in range(3):
        a=np.fromfile(p/f'view{j}.raw',np.uint8).reshape(735,1120,4)
        a[a[:,:,3]==0,:3]=[17,30,42]
        cv2.imwrite(str(p/['RGB.png','Semantic.png','Scores.png'][j]),a[:,:,:3][:,:,::-1])
        if j<2:
            x=26+j*700
            im[y+73:y+429,x:x+686]=cv2.resize(a[77:658,:,:3],(686,356),interpolation=cv2.INTER_AREA)
            cv2.rectangle(im,(x,y+73),(x+170,y+104),(22,41,54),-1)
            text(x+12,y+95,['RGB','LITEPT-B'][j],.51,(200,239,226))
    for j,k in enumerate(np.argsort(-counts)[:5]):
        x=25+278*j
        cv2.rectangle(im,(x,y+453),(x+14,y+467),COLORS[k].tolist(),-1)
        text(x+24,y+466,NAMES[k],.56)
        text(x+24,y+491,f'{100*counts[k]/len(lab):.2f}%',.51,(165,187,202))
    loaded=trimesh.load(str(p/'Semantic.ply'),process=False)
    assert len(loaded.vertices)==len(lab)
    assert np.array_equal(loaded.colors[:,:3],COLORS[lab])
    assert np.allclose(loaded.vertices,np.load(p/'xyz.npy'))
cv2.imwrite(str(OUT/'Comparison.png'),im[:,:,::-1])
cv2.imwrite(str(OUT/'Preview.jpg'),cv2.resize(im[:,:,::-1],(900,650),interpolation=3),[1,96])
