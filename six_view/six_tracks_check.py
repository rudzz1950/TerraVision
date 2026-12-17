"""Independent check for temporal matches on full-resolution sparse faces."""
from .six_complete import valid,p,M,K,views,out
import numpy as np,cv2,json
cv2.setNumThreads(2)
sift=cv2.SIFT_create(2500,contrastThreshold=.006)
features=[]
for i,v in enumerate(views):
    im=cv2.imread(str(out/v['face']/('%02d.png'%v['time'])),0)
    mask=cv2.resize(valid[i].astype('u1')*255,im.shape[::-1],interpolation=cv2.INTER_NEAREST)
    kp,d=sift.detectAndCompute(cv2.createCLAHE(2).apply(im),cv2.erode(mask,np.ones((11,11),'u1')))
    features.append(((np.array([k.pt for k in kp])+.5)*308/im.shape[0]-.5,d))
matcher=cv2.BFMatcher()
counts={}
for face in (2,5):
    accepted=[]
    for i in range(face*14,face*14+14):
        u,d=features[i]
        if d is None:continue
        for j,(w,e) in enumerate(features):
            if abs(i%14-j%14)!=1 or e is None or len(e)<2:continue
            if i//14==j//14 and i>j:continue
            matches=[m for m,n in matcher.knnMatch(d,e,k=2) if m.distance<.75*n.distance]
            if len(matches)<4:continue
            xy=np.array([u[m.queryIdx] for m in matches])
            uv=np.array([w[m.trainIdx] for m in matches])
            h,keep=cv2.findHomography(xy,uv,cv2.RANSAC,2.)
            if h is None:continue
            a=cv2.triangulatePoints(K@M[i],K@M[j],xy.T,uv.T)
            a/=np.where(abs(a[3])>1e-8,a[3],1e-8)
            good=keep.ravel()>0
            for idx,target in [(i,xy),(j,uv)]:
                q=(K@M[idx]@a).T
                good&=(q[:,2]>.4)&(q[:,2]<40)&(np.linalg.norm(q[:,:2]/np.maximum(q[:,2:],.01)-target,axis=1)<2)
            if good.sum()>=4 and np.ptp(xy[good],axis=0).min()>10:
                accepted.append([i,j,int(good.sum())])
    counts[views[face*14]['face']]=accepted
print(counts)
(p/'tracking_audit.json').write_text(json.dumps(counts,indent=2))
