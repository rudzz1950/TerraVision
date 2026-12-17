from pathlib import Path
import csv,cv2,numpy as np
from collections import defaultdict
src=Path('runs/paired')
ids=list(range(0,300,12))+[299]
def masks(view):
    aerial=view=='drone'
    result={i:np.zeros((648,1152),np.uint8) for i in ids}
    with open(src/(view+'_annotations.csv')) as f:
        for r in csv.DictReader(f):
            i=int(r['frame_id' if aerial else 'frame'])
            if i not in result:continue
            if not aerial and r['class_name'] in ('traffic light','stop sign','fire hydrant','parking meter','bench','potted plant'):continue
            try:
                x,y,w,h=[float(r[k])*(.3 if aerial else .6) for k in (('pixel_x','pixel_y','width','height') if aerial else ('x_center','y_center','width','height'))]
                if aerial:
                    radius=int(.53*np.hypot(w,h)+4)
                    cv2.circle(result[i],(round(x),round(y)),radius,255,-1)
                else:
                    cv2.rectangle(result[i],(round(x-w*.53)-3,round(y-h*.53)-3),(round(x+w*.53)+3,round(y+h*.53)+3),255,-1)
            except (ValueError,OverflowError):continue
    return result
if __name__=='__main__':
    reject=masks('drone')
    c=cv2.VideoCapture(str(src/'drone_300.mp4'))
    frames=[]
    for i in range(300):
        c.grab()
        if i in reject:
            a=cv2.resize(c.retrieve()[1],(1152,648),interpolation=3).astype('f')
            a[reject[i]>0]=np.nan
            frames.append(a)
    a=np.stack(frames)
    valid=np.isfinite(a[:,:,:,0]).sum(0)>=3
    ground=np.nan_to_num(np.nanmedian(a,0)).astype('uint8')
    cv2.imwrite(str(src/'static.png'),np.dstack((ground,valid.astype('uint8')*255)))
    print('removed',np.sum(~valid))
