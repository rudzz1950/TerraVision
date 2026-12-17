import base64
import numpy as np
from pathlib import Path
import trimesh
root=Path('runs/vines')
def encode(data):
    return base64.b64encode(data).decode()
pc=trimesh.load(str(root/'dense.ply'),process=False)
xyz=np.asarray(pc.vertices)
center=np.median(xyz,axis=0)
span=np.ptp(np.percentile(xyz,[1,99],axis=0),axis=0).max()
idx=np.random.default_rng(0).choice(len(xyz),min(150000,len(xyz)),replace=False)
points=np.column_stack(((xyz[idx]-center)/span,pc.colors[idx,:3],np.zeros((len(idx),2))))
s=np.frombuffer((root/'splats.ply').read_bytes().split(b'end_header\n')[1],'<f4').reshape(-1,17)
splats=np.column_stack(((s[:,:3]-center)/span,255*(.5+.28209479*s[:,6:9]),np.exp(s[:,10])/span,1/(1+np.exp(-s[:,9]))))
html=Path('viewer.html').read_text()
for tag,data in [('CLOUD',points),('SPLATS',splats)]:
    html=html.replace('@'+tag,encode(data.astype('<f4').tobytes()))
(root/'explore.html').write_text(html.replace('@MAP',encode((root/'overhead.png').read_bytes())),encoding='utf8')
