from .prepare import out,source
from fusion.maps import taxonomy
import numpy as np
from scipy.spatial import cKDTree

def export(name,path,width,n):
    with open(path,'rb') as f:
        header=b''
        while True:
            line=f.readline()
            if line.strip()==b'end_header':break
            assert line
            header+=line
        raw=np.memmap(path,'<f4','r',offset=f.tell(),shape=(n,width))
    a=dict(np.load(out/(name+'_map.npz')))
    h=a['height']
    outdoor=name=='outdoor'
    if outdoor:
        pts,_,label,conf=source(name)
        tree=cKDTree(pts)
    L=np.zeros(n,'u1');S=np.zeros(n,'f');P=np.zeros(n,'u1')
    crop=[]
    for i in range(0,n,250000):
        xyz=raw[i:i+250000,:3].copy()
        if outdoor:
            xyz=xyz[:,[0,2,1]]*[1,1,-1]
            d,j=tree.query(xyz,distance_upper_bound=.25,workers=4)
            ok=np.isfinite(d)
            k=i+np.where(ok)[0]
            L[k]=taxonomy[label[j[ok]]];S[k]=conf[j[ok]];P[k]=1
        x,y=np.rint((xyz[:,:2]-a['origin'])/a['cell']).astype(int).T
        k=np.where((x>=0)&(y>=0)&(x<h.shape[1])&(y<h.shape[0]))[0]
        k=k[abs(h[y[k],x[k]]-xyz[k,2])<.22]
        L[i+k]=a['label'][y[k],x[k]];S[i+k]=a['score'][y[k],x[k]];P[i+k]=2
        crop.append(i+np.where((abs(xyz[:,0]+37.5)<5)&(abs(xyz[:,1]+21.35)<4)&(abs(xyz[:,2])<4))[0] if outdoor else i+np.arange(len(xyz)))
    idx=np.concatenate(crop)
    assert len(idx) and np.isfinite(S).all() and L.max()<=6
    np.savez_compressed(out/(name+'_splats.npz'),label=L,score=S,source=P,crop=idx)
    data=np.column_stack([raw[idx],L[idx],S[idx],P[idx]]).astype('<f4')
    header=header.replace(f'element vertex {n}'.encode(),f'element vertex {len(idx)}'.encode())
    header+=b'property float semantic_id\nproperty float semantic_score\nproperty float semantic_source\nend_header\n'
    dest=out/(name+'_semantic.ply')
    with dest.open('wb') as f:
        f.write(header);data.tofile(f)
    assert np.array_equal(np.memmap(dest,'<f4','r',offset=len(header),shape=data.shape),data)
    print(name,len(idx),np.bincount(P),np.bincount(L[idx]),flush=True)
if __name__=='__main__':
    export('vineyard','runs/vines/splats.ply',17,40000)
    export('outdoor','../outdoor_test_1_3dgs.ply',15,14438901)
