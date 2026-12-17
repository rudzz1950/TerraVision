import numpy as np,cv2,csv,json,itertools,sys
from pathlib import Path
root=Path(sys.argv[1] if len(sys.argv)>1 else 'runs/ling_hd')
def read(f):
    a=np.load(f)
    return (a['images'].transpose(0,2,3,1)*255).clip(0,255).astype('uint8'),a['depth'][...,0],a['depth_conf'],a['extrinsic'],a['intrinsic'],a['paths']
def matches(im,D,C,E,K,names):
    sift=cv2.SIFT_create(contrastThreshold=.015)
    feats=[sift.detectAndCompute(cv2.cvtColor(m,cv2.COLOR_RGB2GRAY),None) for m in im]
    def ratios(d,e):
        return {(a.queryIdx,a.trainIdx) for a,b in cv2.BFMatcher().knnMatch(d,e,k=2) if a.distance<.76*b.distance}
    for i,j in itertools.combinations(range(len(im)),2):
        k1,d1=feats[i];k2,d2=feats[j]
        p=sorted(ratios(d1,d2)&{(b,a) for a,b in ratios(d2,d1)})
        if p:
            u=np.array([k1[a].pt for a,b in p]);v=np.array([k2[b].pt for a,b in p])
            xx,yy=np.rint(u).astype(int).T
            xyz=(np.column_stack((u,np.ones(len(u))))@np.linalg.inv(K[i]).T*D[i,yy,xx,None]-E[i,:,3])@E[i,:,:3]
            q=(xyz@E[j,:,:3].T+E[j,:,3])@K[j].T
            error=np.linalg.norm(q[:,:2]/q[:,2:]-v,axis=1)
            ok=(error<=5)&(q[:,2]>0)
            count=int(ok.sum())
            med=round(float(np.median(error)),2)
        else:count=0;med=None
        yield [Path(names[i]).stem,Path(names[j]).stem,len(p),count,med]
def display(images,z,c):
    valid=(z>0)&np.isfinite(z)&(images.max(2)>2)
    a,b=np.percentile(z[valid],[4,91])
    depth=cv2.applyColorMap(np.uint8(np.clip(255*(b-z)/(b-a),0,255)),cv2.COLORMAP_MAGMA)
    conf=cv2.applyColorMap(np.uint8(np.clip(255*np.log(np.maximum(c,1))/np.log(4),0,255)),cv2.COLORMAP_VIRIDIS)
    depth[~valid]=0;conf[~valid]=0
    return [images[:,:,::-1],depth,conf]
def tile(image):
    h,w=image.shape[:2];r=min(380/w,240/h)
    im=cv2.resize(image,(round(w*r),round(h*r)),interpolation=3)
    p=np.full((240,380,3),17,np.uint8)
    y=(240-im.shape[0])//2;x=(380-im.shape[1])//2
    p[y:y+im.shape[0],x:x+im.shape[1]]=im
    return p
if __name__=='__main__':
    reports=[]
    for f in sorted(root.glob('*.npz')):
        if f.stem=='cameras':continue
        inp=read(f)
        if not all(np.isfinite(x).all() for x in inp[:5]):raise ValueError(f)
        result=list(matches(*inp))
        reports.extend([[f.stem,*r] for r in result])
        print(f.stem,inp[0].shape,len(result),max(result,key=lambda r:r[3]))
    with open(root/'matches.csv','w',newline='') as h:
        w=csv.writer(h);w.writerow(['batch','source','target','mutual_sift','within_5_px','median_error_px']);w.writerows(reports)
    groups=[('aerial',0),('south',0),('interior',0),('screen',0)]
    panel=np.full((1220,1200,3),[28,22,16],np.uint8)
    def title(x,y,s,sz=.57):
        cv2.putText(panel,s,(x,y),0,sz,(213,231,225),1,cv2.LINE_AA)
    title(20,36,'TAJ MAHAL    /    LingBot-Map',.85)
    for x,name in zip([20,410,800],['Input','Relative depth  /  bright = near','Confidence  /  dark = low']):title(x,76,name)
    for idx,(name,i) in enumerate(groups):
        f=root/(name+'.npz')
        if not f.exists():continue
        im,d,c,e,k,files=read(f)
        y=113+idx*275
        title(20,y-8,Path(files[i]).stem,.47)
        for x,m in zip([20,410,800],display(im[i],d[i],c[i])):panel[y:y+240,x:x+380]=tile(m)
    title(20,1200,'Depth is normalized separately per image. These are independent predictions, not a registered site survey.',.53)
    cv2.imwrite(str(root/'results.jpg'),panel,[1,95])
