import re, math
from pathlib import Path
import numpy as np
from main import reconstruct
folder=Path('data/vineyard')
files=sorted(folder.glob('*.JPG'))
def center(f):
    with f.open('rb') as stream:
        tags=dict(re.findall(rb'drone-dji:(\w+)="([^"]+)"',stream.read(50000)))
    lat,lon,h=map(lambda k:float(tags[k]),[b'GpsLatitude',b'GpsLongitude',b'AbsoluteAltitude'])
    print(f.name,lat,lon,h,tags.get(b'CalibratedFocalLength'),tags.get(b'DewarpData'))
    return np.array([lat*111140,lon*111320*math.cos(math.radians(45.39)),h])
xyz=np.array([center(f) for f in files])
baseline=[files[0].name,files[-1].name,str(np.linalg.norm(xyz[0]-xyz[-1]))]
if __name__=='__main__':
    reconstruct(folder,Path('runs/vines'),baseline,720)
