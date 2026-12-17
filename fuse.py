import cv2,numpy as np,subprocess,csv,trimesh,json
from pathlib import Path
out=Path('runs/outdoor/autonomy')
rows=list(csv.DictReader(open(out/'dash.csv')))
base=cv2.imread(str(out/'overhead.png'))
meta=np.load(out/'overhead.npz')
def xy(x,y):
    return tuple(np.rint(([x,y]-meta['center'][:2])*np.array([1,-1])*275/5.4+[256,160]).astype(int))
def encode(name,w,h):
    return subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{w}x{h}','-r','10','-i','-','-an','-c:v','libx264','-crf','17','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',str(out/name)],stdin=subprocess.PIPE)
movie=encode('Navigation.mp4',1280,800)
front=encode('Dashcam.mp4',512,320)
def text(p,x,y,s,c=(235,235,230)):
    cv2.putText(canvas,p,(x,y),cv2.FONT_HERSHEY_SIMPLEX,s,c,1,cv2.LINE_AA)
def pal(z):return cv2.applyColorMap(np.clip(255-215*np.log(np.maximum(z,.5)/.5)/np.log(60),40,255).astype('uint8'),cv2.COLORMAP_INFERNO)
path=[]
colors=[]
cloud=[]
flags=[]
teal=(190,235,94)
marker=(24,103,255)
for i,row in enumerate(rows):
    rgb=cv2.imread(str(out/f'rgb{i:03}.png'))
    depth=cv2.imread(str(out/f'depth{i:03}.png'),-1)*.001
    o=np.array([float(row['c'+c]) for c in 'xyz'])
    A=np.array([float(row[f'r{j}{k}']) for j in range(3) for k in range(3)]).reshape(3,3)
    # Convert depth to world coordinates using each saved pinhole pose.
    y,x=np.where((depth>.15)&(depth<7))
    y,x=y[::12],x[::12]
    points=o+(np.column_stack(((x-256)/275,(y-160)/275,np.ones(len(x))))*depth[y,x,None])@A.T
    keep=(abs(points[:,0]+37.5)<5)&(abs(points[:,1]+21.35)<3.1)
    cloud.append(points[keep]);colors.append(rgb[y[keep],x[keep],::-1])
    red=(rgb[y,x,2]>200)&(rgb[y,x,1]<120)&(rgb[y,x,0]<30)
    if red.sum()>10:flags.append(points[red,:2])
    dep=pal(depth);dep[depth==0]=0
    top=base.copy()
    if flags:
        observed=np.vstack(flags)
        uv=np.rint((observed-meta['center'][:2])*np.array([1,-1])*275/5.4+[256,160]).astype('i')
        cv2.polylines(top,[cv2.convexHull(uv)],True,marker,4)
    path.append(xy(float(row['x']),float(row['y'])))
    cur=path[-1]
    cv2.polylines(top,[np.array(path)],False,(15,22,20),6)
    cv2.polylines(top,[np.array(path)],False,teal,3)
    cv2.circle(top,cur,8,(14,26,30),-1)
    cv2.arrowedLine(top,cur,xy(*(np.array([float(row['x']),float(row['y'])])+.48*A[:2,2])),teal,4,tipLength=.45)
    canvas=np.full((800,1280,3),(26,21,15),np.uint8)
    text('DRONE3D   /   STREET TEST     01',28,41,.65,teal)
    text('RGB-D  /  MUJOCO',824,40,.54)
    text(f'{i/10:05.1f} s',1150,41,.65)
    canvas[91:571,28:796]=cv2.resize(rgb,(768,480))
    canvas[91:361,824:1256]=cv2.resize(top,(432,270))
    canvas[434:704,824:1256]=cv2.resize(dep,(432,270))
    text('Front camera',28,77,.56)
    text('Overhead   /   projected detections',824,77,.53)
    text('Depth   /   black = no return',824,417,.53)
    canvas[725:736,824:1256]=pal(np.geomspace(.5,30,432)[None,:])
    for x1,l in [(824,'0.5 m'),(965,'2 m'),(1130,'10 m'),(1204,'30 m+')]:text(l,x1,760,.44)
    text(row['state'],28,632,1.08,teal)
    text('ROVER TRACK',28,688,.5,teal)
    text('OBSERVED BARRIER',226,688,.5,marker)
    text('Travel',28,731,.5)
    text(f"{float(row['x'])+40:.2f} m forward",28,765,.68)
    text('Barrier contact steps',314,731,.5)
    text(row['collision_steps'],314,765,.68)
    text('Marker pixels',582,731,.5)
    text(row['pixels'],582,765,.68)
    for proc,frame in [(movie,canvas),(front,rgb)]:proc.stdin.write(frame.tobytes())
    if i in [0,16,50,len(rows)-1]:cv2.imwrite(str(out/f'preview{i}.jpg'),canvas)
for proc in [movie,front]:
    proc.stdin.close()
    assert proc.wait()==0
cv2.imwrite(str(out/'route.png'),top)
pts=np.vstack(cloud)
ids=np.unique(np.floor(pts/.035).astype(int),axis=0,return_index=True)[1]
trimesh.PointCloud(pts[ids],colors=np.vstack(colors)[ids]).export(str(out/'street.ply'))
print(len(rows),len(ids),np.median(observed,0),rows[-1]['collision_steps'])
for file in ['Navigation.mp4','Dashcam.mp4']:
    cap=cv2.VideoCapture(str(out/file))
    assert sum(cap.read()[0] for _ in rows)==len(rows)
