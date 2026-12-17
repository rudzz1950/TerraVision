import cv2,numpy as np,json
from pathlib import Path
r=Path('Taj')
fs=sorted(r.glob('*.json'))
sheet=np.zeros((((len(fs)+5)//6)*104,960,3),np.uint8)
for i,f in enumerate(fs):
 im=cv2.imread(str(r/json.loads(f.read_text())['file']))
 x,y=i%6*160,i//6*104
 sheet[y:y+85,x:x+159]=cv2.resize(im,(159,85))
 cv2.putText(sheet[y:y+104,x:x+160],f.stem,(2,98),0,.45,(255,255,255),1)
cv2.imwrite('sheet.jpg',sheet)
