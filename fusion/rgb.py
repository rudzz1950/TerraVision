from .audit import *
import torch
from transformers import SegformerConfig,SegformerForSemanticSegmentation,SegformerImageProcessor

# 0 unclassified, 1 hard surface, 2 soil, 3 low vegetation, 4 structure, 5 woody vegetation, 6 water
groups=[[3,6,11,52,54,61],[13,46,91,94],[9,29],[0,1,20,25,32,34,38,42,48,53,59,80,83,87,93,102,121],[4,17,72],[21,26,60,109,128]]
device='cuda' if torch.cuda.is_available() else 'cpu'
checkpoint=next(Path.home().glob('.cache/huggingface/hub/models--nvidia--segformer-b2-finetuned-ade-512-512/snapshots/*/model.safetensors')).parent
cfg=next(checkpoint.parent.glob("*/preprocessor_config.json")).parent
processor=SegformerImageProcessor.from_pretrained(cfg,local_files_only=True)
model=SegformerForSemanticSegmentation.from_pretrained(checkpoint,config=SegformerConfig.from_pretrained(cfg,local_files_only=True),local_files_only=True,use_safetensors=True).eval().to(device)
@torch.inference_mode()
def segment(img):
    inputs=processor(images=img,return_tensors='pt').to(device)
    logits=model(**inputs).logits
    prob=logits.softmax(1)
    grouped=torch.cat([prob[:,g].sum(1,keepdim=True) for g in groups],1)
    grouped=torch.cat([(1-grouped.sum(1,keepdim=True)).clamp_min(0),grouped],1)
    return torch.nn.functional.interpolate(grouped,img.shape[:2],mode='bilinear',align_corners=False)[0].permute(1,2,0).cpu().numpy()
if __name__=='__main__':
    cache=root/'predictions'
    cache.mkdir(exist_ok=True)
    for scene,paths in [('vineyard',sorted(Path('runs/vines/scene/images').glob('*.JPG'))),('outdoor',sorted(Path('runs/outdoor/ride').glob('rgb*.png'))[::5])]:
        assert len(paths)==12
        for f in paths:
            a=segment(cv2.imread(str(f))[:,:,::-1].copy())
            print(f.name,np.bincount(a.argmax(2).ravel(),minlength=7),flush=True)
            np.save(cache/(f.name+'.npy'),a.astype('float16'))
