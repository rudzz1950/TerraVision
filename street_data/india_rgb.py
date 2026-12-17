from fusion.rgb import *
p=Path('runs/india')
im=cv2.imread(str(p/'cross.jpg'))
im=cv2.resize(im,(800,round(800*im.shape[0]/im.shape[1])))
with torch.inference_mode():
    logits=model(**processor(images=im[:,:,::-1].copy(),return_tensors='pt').to(device)).logits
    a=torch.nn.functional.interpolate(logits,im.shape[:2],mode='bilinear',align_corners=False)[0].argmax(0).cpu().numpy()
dynamic=[i for i,v in model.config.id2label.items() if v.split(',')[0] in ['car','person','bus','truck','bicycle','motorbike','van','animal','minibike']]
mask=cv2.dilate(np.isin(a,dynamic).astype('uint8'),np.ones((11,11),'u1'))
road=(a==6)&(mask==0)
print([(model.config.id2label[int(i)],int((a==i).sum())) for i in np.unique(a)],mask.mean(),road.mean())
vis=im.copy()
vis[road]=[80,210,30];vis[mask>0]=[45,60,245]
cv2.imwrite(str(p/'overlay.jpg'),cv2.addWeighted(vis,.52,im,.48,0))
cv2.imwrite(str(p/'static.png'),im*(1-mask[:,:,None]))
cv2.imwrite(str(p/'ignore.png'),mask*255)
np.savez(p/'semantic.npz',ade=a,road=road,ignore=mask)
