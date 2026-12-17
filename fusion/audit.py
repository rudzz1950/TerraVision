from pathlib import Path
import json,numpy as np, cv2
from scipy.spatial import cKDTree
root=Path('runs/fusion')
root.mkdir(exist_ok=True,parents=True)
def source(name):
    p=Path('runs/semantics')/name
    return [np.load(p/(k+'.npy'),mmap_mode='r') for k in ['xyz','rgb','labels','confidence']]
if __name__=='__main__':
    report={}
    for name in ['outdoor','vineyard']:
        p=Path('runs/semantics')/name
        x,r,l,c=source(name)
        a=np.load(p/'sparse_test.npz')
        report[name]=dict(n=len(x),agreement=float(np.mean(l[a['ids']]==a['labels'])),vineyard=int((l==5).sum()),coarse_vineyard=int((a['labels']==5).sum()))
        if name=='outdoor':
            d=np.load(p/'rgb_distance.npy')
            def describe(mask):
                return dict(count=int(mask.sum()),median_height=float(np.median(x[mask,2])),rgb_gap_p50_p90=np.percentile(d[mask],[50,90]).tolist(),fraction_over_25cm=float((d[mask]>.25).mean()),mean_score=float(c[mask].mean()))
            for key,mask in [('pool',l==8),('water',l==9),('all',l<15)]:
                report[name][key]=describe(mask)
            # Ground-level RGB and class review. Draw flagged points in cyan and magenta.
            g=x[:,2]<1.4
            view=np.zeros((2,620,980,3),np.uint8)
            for i in range(2):
                for mask,color in [(g,None),(l==8,[245,60,220]),(l==9,[35,195,255])]:
                    if i==0 and color:continue
                    u,v=np.rint((x[mask,:2]-[-105,-56])*7.2).astype(int).T
                    view[i,619-v,u]=color or r[mask]
            cv2.imwrite(str(root/'audit.jpg'),np.vstack(view)[:,:,::-1])
    (root/'audit.json').write_text(json.dumps(report,indent=2))
    print(report)
