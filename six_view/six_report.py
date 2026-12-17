from .six_faces import *
import json
def show():
    a=np.frombuffer((out/'splats.ply').read_bytes().split(b'end_header\n')[1],'<f4').reshape(-1,17)
    assert a.shape==(100000,17) and np.isfinite(a).all()
    def card(im,text):
        im=cv2.copyMakeBorder(im,34,0,0,0,cv2.BORDER_CONSTANT,value=(43,31,20))
        cv2.putText(im,text,(10,23),0,.57,(245,245,245),1,cv2.LINE_AA)
        return im
    def read(p):return cv2.imread(str(p))
    panels=[card(read(out/f'view_{j*14+8:02}.png'),name.capitalize()) for j,name in enumerate(faces)]
    cv2.imwrite(str(out/'directions.png'),np.vstack([np.hstack(panels[:3]),np.hstack(panels[3:])]))
    ref=read(src/'scene/images/00.png')
    old=read(src/'preview.png');new=read(out/'preview.png')
    mask=read(src/'00.png')[:,:,0]==0
    print('Training frame MAE',[np.mean(abs(im.astype(float)-ref)[mask]) for im in (old,new)])
    cv2.imwrite(str(out/'compare.png'),np.hstack([card(ref,'Masked RGB'),card(old,'Forward only'),card(new,'Six directions')]))
def maps():
    ref=np.load(src/'grid.npz')
    current=np.load(out/'grid.npz')
    dx,dy=np.rint((ref['origin']-current['origin'])/.2).astype(int)
    cards=[]
    for p,title,x,y in [(src,'Forward only',0,0),(out,'Six directions',dx,dy)]:
        g=np.load(p/'grid.npz')
        s=np.load(p/'consistency/support.npz')
        im=np.full((*g['state'].shape,3),[36,26,19],'u1')
        im[g['state']==1]=[105,87,70]
        im[s['valid']]=[65,191,246]
        im[s['safe']]=[96,235,76]
        h,w=ref['state'].shape
        q=im[y:y+h,x:x+w]
        assert q.shape[:2]==(h,w)
        print(title,'common area',s['valid'][y:y+h,x:x+w].sum(),s['safe'][y:y+h,x:x+w].sum())
        q=cv2.resize(q[::-1],None,fx=3,fy=3,interpolation=0)
        row,l,r=ref['route']
        cv2.rectangle(q,(3*l,(h-row-2)*3),(3*r+2,(h-row+1)*3),(243,238,239),1)
        cv2.putText(q,title,(14,26),0,.62,(255,255,255),1,cv2.LINE_AA)
        cards.append(q)
    cv2.imwrite(str(out/'road.png'),np.vstack(cards))
if __name__=='__main__':show();maps()
