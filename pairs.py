import cv2,numpy as np,csv,json,base64,subprocess
from pathlib import Path
root=Path('runs/paired')
n=300
pairs=list(csv.DictReader(open(root/'gt_pairs.csv')))
def table(view):
    tracks={}
    valid={r[view+'_track_id'] for r in pairs}
    for row in csv.DictReader(open(root/(view+'_annotations.csv'))):
        key=row['track_id']
        if key not in valid: continue
        i=int(row['frame' if view=='street' else 'frame_id'])
        if i>=n:continue
        names=['x_center','y_center'] if view=='street' else ['pixel_x','pixel_y','world_x','world_y']
        tracks[i,key]=[round(float(row[a]),3) for a in names]
    return tracks
S,D=table('street'),table('drone')
data=[]
links=[]
for i in range(n):
    obs=[]
    for r in pairs:
        a,b=r['street_track_id'],r['drone_track_id']
        if (i,a) in S and (i,b) in D:
            obs.append([r['class_name'],a,b,*S[i,a],*D[i,b]])
            links.append([i,*obs[-1]])
    data.append(obs)
with open(root/'matches.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow('frame class street_id drone_id street_x street_y drone_x drone_y world_x world_y'.split())
    w.writerows(links)
print('links',len(links),'frames',sum(bool(v) for v in data),'pairs',set((l[1],l[2],l[3]) for l in links))
caps=[cv2.VideoCapture(str(root/(k+'_300.mp4'))) for k in ('drone','street')]
proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1920x610','-r','30','-i','-','-an','-c:v','libx264','-threads','4','-crf','17','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(root/'SameStreet.mp4')],stdin=subprocess.PIPE)
samples=[]
for i in range(n):
    frame=np.full((610,1920,3),(30,24,17),np.uint8)
    for j,cap in enumerate(caps):
        ok,img=cap.read()
        assert ok and img.std()>5,(i,j)
        frame[48:588,j*960:(j+1)*960]=cv2.resize(img,(960,540),interpolation=cv2.INTER_AREA)
    if i%3==0:
        encoded=cv2.imencode('.jpg',frame[48:588],[cv2.IMWRITE_JPEG_QUALITY,88])[1]
        samples.append([i,base64.b64encode(encoded).decode(),data[i]])
    for j,title in enumerate(['AERIAL   /   DRONE','STREET   /   BICYCLE']):
        cv2.putText(frame,title,(j*960+18,32),0,.73,(206,239,139),2,cv2.LINE_AA)
    cv2.putText(frame,f'FRAME {i:03}',(1710,32),0,.68,(240,240,240),1,cv2.LINE_AA)
    cv2.putText(frame,'Cross-View Urban Traffic Dataset   /   prakharbh   /   scene 03_04   /   CC BY-NC-ND 4.0   /   Local inspection',(16,605),0,.47,(205,205,205),1,cv2.LINE_AA)
    if i==0:cv2.imwrite(str(root/'FirstFrame.jpg'),frame)
    proc.stdin.write(frame.tobytes())
proc.stdin.close()
assert proc.wait()==0
(root/'SameStreet.html').write_text(Path('pairs.html').read_text().replace('@@SAMPLES@@',json.dumps(samples)),encoding='utf8')
cap=cv2.VideoCapture(str(root/'SameStreet.mp4'))
assert sum(cap.grab() for i in range(n))==n
print('validated',n)
