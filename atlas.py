import base64,json,csv,cv2,numpy as np
from pathlib import Path
out=Path('runs/outdoor/autonomy')
def url(data,kind='png'):
    return 'data:image/'+kind+';base64,'+base64.b64encode(data).decode()
frames=[]
for i,row in enumerate(csv.DictReader(open(out/'dash.csv'))):
    f={key:float(val) if key!='state' else val for key,val in row.items()}
    f['rgb']=url(cv2.imencode('.jpg',cv2.imread(str(out/f'rgb{i:03}.png')),[cv2.IMWRITE_JPEG_QUALITY,91])[1],'jpeg')
    z=cv2.imread(str(out/f'depth{i:03}.png'),-1)
    # Store high and low bytes without color conversion.
    f['depth']=url(cv2.imencode('.png',np.stack([np.zeros_like(z),z%256,z//256],axis=2).astype('uint8'))[1])
    frames.append(f)
template=Path('atlas.html').read_text()
(out/'Atlas.html').write_text(template.replace('@@BASE@@',url((out/'overhead.png').read_bytes())).replace('@@DATA@@',json.dumps(frames,separators=(',',':'))),encoding='utf8')
