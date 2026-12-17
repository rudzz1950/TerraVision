"""Robust image-to-depth pose fitting for a LingBot sequence."""
import numpy as np
import cv2
from pathlib import Path
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def taj_masks(im,D,paths):
    expected=['South87364361','South62372976','South169023791','South107138776']
    if [Path(p).stem for p in paths]!=expected or D.shape!=(4,392,518):
        raise ValueError('Taj masks require the original entry.npz at 518 px')
    h,w=D.shape[1:]

    # Fixed asset-specific conservative masks above crowd line and below sky.
    masks=[]
    for i,end in enumerate([267,310,251,274]):

        mask=(im[i,:,:,0].astype(float)>im[i,:,:,2].astype(float)+1)&(im[i,:,:,0]>60)
        mask=cv2.morphologyEx(mask.astype('uint8'),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        mask[end:]=0
        mask[:[47,78,75,69][i]]=0
        if i==1:mask[249:,:135]=0;mask[270:,490:]=0
        if i==2:mask[195:,:106]=0;mask[210:,461:]=0
        masks.append(mask>0)
    return np.stack(masks)


def refine(im,D,E,K,paths,masks):
    def xyz(i,u):
        x,y=np.floor(u+.5).astype(int).T
        return (np.c_[u,np.ones(len(u))]@np.linalg.inv(K[i]).T*D[i,y,x,None]-E[i,:,3])@E[i,:,:3]
    def projection(param,x,j):
        q=(x@Rotation.from_rotvec(param[:3]).as_matrix().T+param[3:])@K[j].T
        return q[:,:2]/q[:,2:]
    cv2.setRNGSeed(99)
    sift=cv2.SIFT_create(contrastThreshold=.015)
    features=[sift.detectAndCompute(cv2.cvtColor(a,cv2.COLOR_RGB2GRAY),mask.astype('uint8')*255) for a,mask in zip(im,masks)]
    def ratio(a,b):
        return {(v.queryIdx,v.trainIdx) for v,w in cv2.BFMatcher().knnMatch(a,b,k=2) if v.distance<.76*w.distance}
    results=[]
    usable={0}
    E2=E.copy()
    for j in range(1,len(E)):
        a,b=features[0];c,d=features[j]
        if b is None or d is None or min(len(b),len(d))<2:continue
        pairs=sorted(ratio(b,d)&{(y,x) for x,y in ratio(d,b)})
        used=set();chosen=[]
        for k,l in pairs:
            pt=tuple(round(v/3) for v in a[k].pt)
            if pt not in used:chosen.append((a[k].pt,c[l].pt));used.add(pt)
        if len(chosen)<10:continue
        u,v=np.array(chosen).transpose(1,0,2)
        test=np.arange(len(u))%3==0
        x=xyz(0,u)
        x0=np.r_[Rotation.from_matrix(E[j,:,:3]).as_rotvec(),E[j,:,3]]
        def residual(p):return projection(p,x,j)-v
        opt=least_squares(lambda p:np.r_[residual(p)[~test].ravel(),(p-x0)*18],x0,loss='soft_l1',f_scale=2)
        before,after=[np.median(np.linalg.norm(residual(p)[test],axis=1)) for p in [x0,opt.x]]
        accepted=bool(after<before and after<5 and test.sum()>=6)
        if accepted:E2[j]=np.c_[Rotation.from_rotvec(opt.x[:3]).as_matrix(),opt.x[3:]]
        if accepted or (before<5 and test.sum()>=6):usable.add(j)
        results.append(dict(target=Path(paths[j]).stem,held=int(test.sum()),before=before,after=after,accepted=accepted))
    return E2,sorted(usable),results
