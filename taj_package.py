import base64,html,csv,json
from pathlib import Path
import numpy as np
out=Path('runs/taj')
with open(out/'Taj.ply','rb') as file:
    while file.readline().strip()!=b'end_header':pass
    a=np.fromfile(file,'f').reshape(-1,17)
assert len(a)==sum(n for _,n in json.loads((out/'layers.json').read_text())) and np.isfinite(a).all()
buf=np.zeros((len(a),10),'uint8')
buf[:,:6]=np.rint((a[:,:3]+135)*240).astype('<u2').view('u1')
buf[:,6:9]=np.clip((a[:,6:9]*.28209479+.5)*255,0,255).astype('uint8')
buf[:,9]=np.rint(np.exp(a[:,10])*1000).astype('uint8')
credit=''
for row in csv.DictReader(open(out/'sources.csv',encoding='utf-8-sig')):
    if row['Used']=='True':
        title,author,url,lic=[html.escape(row[k]) for k in ('Title','Author','Source','License')]
        credit+=f'<p><a href="{url}">{title}</a> / {author} / {lic}</p>'
(out/'Explore.html').write_text(Path('taj_view.html').read_text().replace('@@DATA@@',base64.b64encode(buf).decode()).replace('@@CREDITS@@',credit),encoding='utf8')
print(len(a))
