import numpy as np,cv2
from .prepare import out
im=np.full((730,1100,3),[34,26,20],np.uint8)
def title(x,y,s,c=(246,242,235),size=.61):
    cv2.putText(im,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,c,1,cv2.LINE_AA)
title(28,40,'Outdoor rover    /    MuJoCo trajectories',size=.86)
for x,c,s in [(620,(251,180,72),'RGB-D'),(810,(138,228,80),'Adapted planner')]:
    cv2.line(im,(x,32),(x+40,32),c,4)
    title(x+50,39,s,c)
for i,(case,b) in enumerate([('right',-21.47),('left',-21.23)]):
    left=30+i*540
    title(left,87,'Barrier on '+case)
    def px(x,y):return int(left+40+(x+40)*85),int(224-(y+21.35)*85)
    cv2.rectangle(im,(left,101),(left+497,351),(54,45,38),-1)
    cv2.line(im,px(-40,-21.35),px(-35,-21.35),(118,105,90),1)
    cv2.rectangle(im,px(-37.745,b-.21),px(-37.255,b+.21),(36,107,247),-1)
    for path,c,w in [(out.parent/'fusion'/(case+'_rgbd.csv'),(251,180,72),7),(out/(case+'_adapted.csv'),(138,228,80),3)]:
        xy=np.loadtxt(path,delimiter=',',skiprows=1,usecols=(1,2))
        print(case,path.stem,'min center to box m',np.linalg.norm(np.maximum(abs(xy-[-37.5,b])-[.245,.21],0),axis=1).min())
        cv2.polylines(im,[np.array([px(*p) for p in xy])],False,c,w,cv2.LINE_AA)
    title(left,378,'Start                                          Finish',size=.55)
title(30,424,'Vineyard    /    Review regions                     LitePT-B                             Local output')
im[441:712,30:1070]=cv2.resize(cv2.imread(str(out/'vineyard.png')),(1040,271),interpolation=cv2.INTER_AREA)
cv2.imwrite(str(out/'comparison.png'),im)
