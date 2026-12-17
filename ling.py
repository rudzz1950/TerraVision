import sys,os
from pathlib import Path
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base/'vendor/lingbot-map'))
import torch
from lingbot_map.models.gct_stream import GCTStream
import demo
import numpy as np
import cv2
def load():
    ckpt=torch.load(base/'models/lingbot-map.pt',weights_only=True,map_location='cpu',mmap=True)
    sd=ckpt.get('model',ckpt)
    print('weights',len(sd),list(sd)[:3])
    import functools,unittest.mock
    with unittest.mock.patch.object(torch,'linspace',functools.partial(torch.linspace,device='cpu')),torch.device('meta'):
        model=GCTStream(img_size=518,patch_size=14,enable_3d_rope=True,max_frame_num=128,kv_cache_sliding_window=8,kv_cache_scale_frames=3,kv_cache_cross_frame_special=True,kv_cache_include_scale_frames=True,use_sdpa=True,camera_num_iterations=4)
    print(model.load_state_dict(sd,assign=True,strict=True))
    print([(n,b.shape) for n,b in model.named_buffers() if b.is_meta][:20])
    rope=model.aggregator.rope3d
    model.aggregator.rope3d=type(rope)(rope.attention_head_dim,rope.patch_size,rope.max_seq_len,fhw_dim=rope.fhw_dim)
    model.aggregator.to(device='cuda',dtype=torch.float16)
    return model.cuda().eval()
def infer(model,paths,out,size=252):
    images=demo.load_and_preprocess_images(list(map(str,paths)),mode='crop',image_size=size,patch_size=14)
    print('images',images.shape)
    model.clean_kv_cache()
    with torch.no_grad(),torch.amp.autocast('cuda',dtype=torch.float16):
        pred=model.inference_streaming(images.cuda(),num_scale_frames=min(3,len(paths)),keyframe_interval=1,output_device=torch.device('cpu'))
    pred,imgs=demo.postprocess(pred,images)
    data={k:v.float().numpy() for k,v in pred.items() if torch.is_tensor(v)}
    print({k:(v.shape,np.isfinite(v).mean()) for k,v in data.items()})
    out.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(out,images=imgs.numpy(),paths=list(map(str,paths)),**data)
if __name__=='__main__':
    model=load()
    infer(model,[base/'Taj'/(n+'.jpg') for n in ['South107138776','ref113235','South62372976']],base/'runs/ling/south.npz')

    for label,ids in {
        'interior':['inside82650686','inside73070896','inside81930318','inside8714780'],
        'screen':['inside29326243','inside91189721','inside49358669','inside72713158'],
        'entry':['South87364361','South62372976','South169023791','South107138776'],
        'bridge':['South107138776','South87364361','inside82650686','inside8714780','inside29326243'],
        'east':['East76558828','East76558833','East76558834'],
    }.items():
        infer(model,[base/'Taj'/(n+'.jpg') for n in ids],base/f'runs/ling/{label}.npz')
