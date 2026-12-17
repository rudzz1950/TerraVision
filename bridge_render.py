from street_camera import render
import numpy as np,cv2
from pathlib import Path
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
folder=Path('runs/bridge')
p=np.load(folder/'camera.npz')
o,A=p['o'],p['A']
src=Path('data/bridge/point_cloud_utm50.ply')
with open(src,'rb') as stream:
    while stream.readline().strip()!=b'end_header':
        if stream.tell()>5000:raise ValueError()
    raw=np.memmap(src,mode='r',offset=stream.tell(),dtype='<f4',shape=(13493677,18))
print('ranges',np.percentile(raw[::500,:3],[5,50,95],axis=0),o)
chunks=[]
for k in range(0,len(raw),180000):
    a=raw[k:k+180000]
    x,y,z=((a[:,:3]-o)@A).T
    a=a[(z>.08)&(z<150)&(abs(x)<1.1*z)&(abs(y)<.82*z)]
    if not len(a):continue
    rot=Rotation.from_quat(a[:,[14,15,16,13]]).as_matrix()
    axes=rot.transpose(0,2,1)*np.exp(a[:,10:13,None])
    chunks.append(np.column_stack((a[:,:3],np.clip(.5+.28209479*a[:,6:9],0,1),1/(1+np.exp(-a[:,9])),axes.reshape(-1,9))).astype('f'))
data=np.vstack(chunks)
print('candidates',len(data))
rgb,tr=render(data,o,A.T)
print('transmittance',tr.mean())
cv2.imwrite(str(folder/'rgb.png'),np.clip(rgb[:,:,::-1]*255,0,255).astype('uint8'))
cv2.imwrite(str(folder/'pair.png'),np.hstack((cv2.imread(str(folder/'rgb.png')),cv2.imread(str(folder/'depth.png')))))
