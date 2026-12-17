from .six_faces import *
def mask():
 from fusion.rgb import model,processor,torch,device
 with torch.inference_mode():
    for j,name in enumerate(faces):
        if not j:continue
        p=out/name
        if (p/'labels.npy').exists():continue
        labels=[]
        for i in range(14):
            a=cv2.imread(str(p/f'{i:02}.png'))[:,:,::-1].copy()
            z=model(**processor(images=a,return_tensors='pt').to(device)).logits
            label=torch.nn.functional.interpolate(z,(308,308),mode='bilinear',align_corners=False)[0].argmax(0).cpu().numpy()
            labels.append(label.astype('u1'))
        np.save(p/'labels.npy',labels)
        print(name,flush=True)
if __name__=='__main__':mask()
