import cv2,numpy as np
from pathlib import Path
src=Path('runs/paired')
cap=cv2.VideoCapture(str(src/'street_300.mp4'))
from static_filter import masks,ids
reject=masks("street")
frames=[]
for i in range(300):
    cap.grab()
    if i%12==0 or i==299:
        frames.append(cv2.resize(cap.retrieve()[1],(1152,648),interpolation=3))
sift=cv2.SIFT_create(contrastThreshold=.015)
features=[sift.detectAndCompute(f[:270],None) for f in frames]
for side,idx,box in [('west',0,(0,0,295,148)),('east',-1,(551,0,1020,230))]:
    ref=frames[idx]
    x,y,r,b=box
    pool=[]
    kp,desc=features[idx]
    for fid,frame,(k,d) in zip(ids,frames,features):
        if frame is ref:continue
        pairs=[m for m,n in cv2.BFMatcher().knnMatch(desc,d,k=2) if m.distance<.72*n.distance and x<=kp[m.queryIdx].pt[0]<r and kp[m.queryIdx].pt[1]<b]
        if len(pairs)<10:continue
        H,ok=cv2.findHomography(np.float32([k[m.trainIdx].pt for m in pairs]),np.float32([kp[m.queryIdx].pt for m in pairs]),cv2.RANSAC,2)
        if H is None or ok.sum()<10:continue
        warped=cv2.warpPerspective(frame,H,(1152,b))[:,x:r].astype('f')
        bad=(warped.max(2)==0)|((warped[:,:,0]>180)&(warped[:,:,2]>150)&(warped[:,:,1]<100))
        bad |= cv2.warpPerspective(reject[fid],H,(1152,b))[:,x:r]>0
        warped[bad]=np.nan
        pool.append(warped)
    a=ref.copy()
    a[:b,x:r]=np.nan_to_num(np.nanmedian(pool,axis=0))
    valid=np.zeros(a.shape[:2],np.uint8)
    valid[:b,x:r]=(np.isfinite(np.stack(pool)[:,:,:,0]).sum(0)>=3)*255
    a=np.dstack([a,valid])
    print(side,len(pool))
    cv2.imwrite(str(src/(side+'.png')),a)
