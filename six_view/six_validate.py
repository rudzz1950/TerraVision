"""Compare novel RGB views with the same capture withheld from both splat fits."""
from .six_complete import p,clean,views,K,M,world,valid,rgb
import cv2,json,numpy as np,trimesh,shutil
import splat
from pathlib import Path

def evaluate():
    rows={}
    for stage in ['six_joint','six_refined']:
        folder=p.parent/stage
        improved=folder==p
        dest=p/('validation_'+stage)
        include=None
        if improved:
            folder=p/'static'
            folder.mkdir(exist_ok=True)
            images=folder/'scene/images'
            images.mkdir(parents=True,exist_ok=True)
            for name in ['poses.json','classes.npz','dense.ply']:
                shutil.copyfile(p/name,folder/name)
            source=np.load(p/'classes.npz')['source']
            xyz=np.asarray(trimesh.load(p/'dense.ply',process=False).vertices)
            include=np.zeros(len(source),bool)
            for i,v in enumerate(views):
                ids=np.flatnonzero(source==i)
                q=(xyz[ids]@M[i,:,:3].T+M[i,:,3])@K.T
                x,y=np.rint(q[:,:2]/q[:,2:]).astype(int).T
                include[ids]=clean[i,y,x]
                cv2.imwrite(str(images/v['name']),rgb[i])
                cv2.imwrite(str(folder/v['mask']),(~valid[i]).astype('u1')*255)
            np.save(folder/'eligible.npy',include)
        test=list(range(8,84,14))
        splat.train(folder,390,limit=160000 if improved else 100000,dest=dest,
                    previews=test,eligible=include,holdout=8,enhanced=improved)
        ids=np.load(dest/'indices.npy')
        assert not (np.load(folder/'classes.npz')['frame'][ids]==8).any()
        errors=[]
        for i in test:
            pred=cv2.imread(str(dest/f'view_{i:02}.png'))
            target=cv2.imread(str(p.parent/'six_joint/scene/images'/views[i]['name']))
            err=cv2.absdiff(pred,target)[valid[i]]
            errors.append(err)
        rows[stage]=dict(mae=float(np.concatenate(errors).mean()),by_face=[float(e.mean()) for e in errors])
        print(rows,flush=True)
        (p/'validation.json').write_text(json.dumps(rows,indent=2))

if __name__=='__main__':evaluate()
