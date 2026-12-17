"""Preserve the original two-time estimates and extend only unsupported areas."""
from . import six_complete as s
from .six_multiview import folder,H,W
import cv2,numpy as np,json,trimesh

out=s.p/'static_fusion'
out.mkdir(exist_ok=True)
counts=[]
examples=[]

def merge(i):
    name=f'{i:02}.png'
    a=np.load(s.dest/f'{i:02}.npz')
    b=np.load(folder/f'{i:02}.npz')
    old=a['source']==2
    extra=(b['source']==2)&~old
    assert np.all(s.holes[i][old|extra])
    z=np.where(old,a['depth'],b['depth'])
    im=cv2.imread(str(s.dest/name))
    donor=np.load(folder/f'donors_{i:02}.npz')
    ids=donor['primary'][extra]
    other=donor['support'][extra]
    assert ((ids>=0)&(other>=0)).all()
    assert ((ids//(W*H)%14!=i%14)&(other//(W*H)%14!=i%14)).all()
    im[extra]=s.rgb.reshape(-1,3)[ids]
    np.savez_compressed(out/f'extended_{i:02}.npz',target=np.flatnonzero(extra),primary=ids,support=other)
    counts.append([int(old.sum()),int(extra.sum()),int((ids//(14*W*H)!=i//14).sum())])
    observed=s.rgb[i]*s.valid[i,...,None]
    static=observed.copy()
    static[old|extra]=im[old|extra]
    cv2.imwrite(str(out/f'static_{name}'),static)
    if len(ids):
        j=int(np.bincount(ids//(H*W)).argmax())
        use=ids//(H*W)==j
        m=np.zeros((H,W),'u1')
        m.ravel()[ids[use]%(H*W)]=255
        src=s.rgb[j].copy()
        tgt=static.copy()
        target=np.zeros_like(m)
        target.ravel()[np.flatnonzero(extra)[use]]=255
        for image,mask in [(src,m),(tgt,target)]:
            boundary=cv2.dilate(mask,np.ones((5,5),'u1'))-cv2.dilate(mask,np.ones((3,3),'u1'))
            image[boundary>0]=(0,220,255)
        examples.append((int(use.sum()),i,j,np.hstack([observed,src,tgt])))
    return old|extra,z,im

if __name__=='__main__':
    s.complete(out,merge)
    cloud=trimesh.load(out/'appearance.ply',process=False)
    state=np.load(out/'provenance.npz')['source']
    use=state!=3
    trimesh.PointCloud(cloud.vertices[use],colors=cloud.colors[use]).export(out/'static.ply')
    best=[]
    for n,i,j,strip in sorted(examples,reverse=True):
        if i//14 in [a[0]//14 for a in best]:continue
        caption=np.full((32,strip.shape[1],3),28,'u1')
        for k,title in enumerate([f'Masked {i:02}',f'Source {j:02}',f'Static recovery {i:02}']):
            cv2.putText(caption,title,(k*W+8,22),0,.55,(245,245,245),1,cv2.LINE_AA)
        best.append((i,np.vstack([caption,strip])))
        if len(best)==3:break
    if best:cv2.imwrite(str(out/'examples.jpg'),np.vstack([row for i,row in best]))
    print(np.sum(counts,axis=0))
    (out/'coverage.json').write_text(json.dumps(counts))
