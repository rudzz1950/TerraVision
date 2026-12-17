from .six_faces import *
from fusion.rgb import model,processor,torch,device
with torch.inference_mode():
    for face in faces:
        labels=[]
        for i in range(14):
            im=cv2.imread(str(out/face/f'{i:02}.png'))[:,:,::-1].copy()
            logits=model(**processor(images=im,return_tensors='pt').to(device)).logits
            labels.append(torch.nn.functional.interpolate(logits,(308,308),mode='bilinear',align_corners=False)[0].argmax(0).cpu().numpy().astype('u1'))
        np.save(out/face/'full_labels.npy',labels)
        if face != faces[0]:np.save(out/face/'labels.npy',labels)
        print(face,flush=True)
