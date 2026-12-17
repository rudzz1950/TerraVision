from .street15 import root
import numpy as np,cv2
from fusion.rgb import model,processor,torch,device
labels=[]
with torch.inference_mode():
    for f in sorted((root/'frames').glob('*.jpg')):
        im=cv2.imread(str(f))
        logits=model(**processor(images=im[:,:,::-1].copy(),return_tensors='pt').to(device)).logits
        labels.append(torch.nn.functional.interpolate(logits,im.shape[:2],mode='bilinear',align_corners=False)[0].argmax(0).cpu().numpy().astype('u1'))
np.save(root/'raw_labels.npy',labels)
