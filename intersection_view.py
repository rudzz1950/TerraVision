import base64,json,numpy as np
from pathlib import Path
out=Path('runs/paired/map3d')
m=json.loads((out/'model.json').read_text())
with open(out/'Intersection.ply','rb') as f:
    while f.readline().strip()!=b'end_header':pass
    a=np.fromfile(f,'<f4').reshape(-1,17)
assert len(a)==sum(g['count'] for g in m['groups']) and np.isfinite(a).all()
packed=np.zeros((len(a),9),np.uint8)
packed[:,:6]=np.rint((a[:,:3]+42)*700).astype('<u2').view('u1')
packed[:,6:]=np.clip(255*(.5+.28209479*a[:,6:9]),0,255)
i=0
for g in m['groups']:
    g['sigma']=np.exp(a[i,10:12]).tolist()
    i+=g['count']
(out/'Explore.html').write_text(Path('intersection.html').read_text().replace('937,893',format(len(a),',')).replace('@@DATA@@',base64.b64encode(packed).decode()).replace('@@GROUPS@@',json.dumps(m['groups'])),encoding='utf8')
