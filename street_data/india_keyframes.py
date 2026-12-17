"""Select RGB keyframes by distance along a time-synchronised GPS track."""
import argparse,cv2,csv,numpy as np
from pathlib import Path
def select(track,spacing=.8):
    t,lon,lat=track.T
    if len(t)<2 or not np.isfinite(track).all() or np.any(np.diff(t)<=0):raise ValueError('Invalid time series')
    if np.max(np.diff(t))>2:raise ValueError('Split the track at GPS gaps longer than 2 seconds')
    xy=np.c_[lon-lon[0],lat-lat[0]]*[111320*np.cos(np.radians(lat.mean())),110574]
    distance=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
    return np.interp(np.arange(0,distance[-1],spacing),distance,t)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('video');a.add_argument('gps');a.add_argument('output',type=Path)
    args=a.parse_args()
    data=np.loadtxt(args.gps,delimiter=',',skiprows=1,ndmin=2)
    times=select(data)
    cap=cv2.VideoCapture(args.video)
    fps=cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or fps<=0 or len(times)<3:raise ValueError('Need readable constant frame rate video and at least 3 samples')
    ids=np.unique(np.rint(times*fps).astype(int))
    if ids[0]<0 or ids[-1]>=cap.get(cv2.CAP_PROP_FRAME_COUNT):raise ValueError('Track must use seconds from video start')
    args.output.mkdir(parents=True,exist_ok=False)
    with (args.output/'gps.csv').open('w',newline='') as file:
        w=csv.writer(file);w.writerow(['frame','seconds','longitude','latitude'])
        for i in ids:
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(i))
            ok,im=cap.read()
            if not ok or not cv2.imwrite(str(args.output/f'{i:08}.jpg'),im):raise IOError(i)
            w.writerow([i,i/fps,*[np.interp(i/fps,data[:,0],col) for col in data.T[1:]]])
    cap.release()
