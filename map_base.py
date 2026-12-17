from street_camera import *
from pathlib import Path
dst=Path('runs/outdoor/autonomy')
v,f,data,M=load(True)
o=np.array([-37.5,-21.35,5.5])
A=np.diag([1.,-1.,-1.])
rgb,trans=render(data,o@M.T,A.T@M.T)
cv2.imwrite(str(dst/'overhead.png'),(np.clip(rgb[:,:,::-1],0,1)*255).astype('uint8'))
np.savez(dst/'overhead.npz',center=o,axes=A,focal=F)
