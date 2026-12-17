from panorama import project,cv2,np,Path,json
p=Path('runs/india/ride360')
(p/'frames').mkdir(exist_ok=True)
frames=[]
for i,a in enumerate(json.load(open(p/'meta.json'))):
 im=project(cv2.imread(str(p/f'{i:02}.jpg')),-90,518,100)
 if i>=2:cv2.imwrite(str(p/'frames'/f'{i:02}.png'),im)
 frames.append(cv2.resize(im,(140,140)))
cv2.imwrite(str(p/'sheet.jpg'),np.vstack([np.hstack(frames[i:i+4]) for i in range(0,16,4)]))
