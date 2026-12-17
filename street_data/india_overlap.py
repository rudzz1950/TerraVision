import cv2,numpy as np,json
from pathlib import Path
p=Path('runs/india/extended')
f=json.load(open(p/'meta.json','rb'))
s=cv2.SIFT_create(2000)
m=cv2.BFMatcher()
scores=[]
for i in range(len(f)):
 im=cv2.imread(str(p/f'{i:02}.jpg'),0)
 if im is None:break
 im=cv2.resize(im,(640,400))[:350]
 k,d=s.detectAndCompute(im,None)
 if i:
    pairs=[(a.queryIdx,a.trainIdx) for a,b in m.knnMatch(prev,d,k=2) if a.distance<.78*b.distance]
    n=0
    if len(pairs)>=8:
        _,ok=cv2.findFundamentalMat(np.float32([old[j].pt for j,l in pairs]),np.float32([k[l].pt for j,l in pairs]),cv2.FM_RANSAC,1.5,.995)
        if ok is not None:n=int(ok.sum())
    scores.append(n)
 old,prev=k,d
print(i,scores)
np.savetxt(p/'matches.csv',scores,fmt='%d')
