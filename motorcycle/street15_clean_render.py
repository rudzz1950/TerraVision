"""Render PLY along the existing camera path. Apply motion-gated temporal filtering only to video."""
from .street15_clean import *
from scipy.spatial.transform import Rotation,Slerp
cv2.setNumThreads(3)
def frame(i):
    return (s.render(i).cpu().numpy()[:,:,::-1]*255).clip(0,255).astype('u1')
def movie():
    refs=list(references())
    report={}
    for stage in [src,out]:
        load(stage/'splats.ply')
        metrics=[stats(frame(i),*refs[i]) for i in s.test]
        report[stage.name]=np.mean(metrics,axis=0).tolist()
    print(report,flush=True)
    t=np.minimum(np.arange(450)/10,44)
    R=Slerp(np.arange(45),Rotation.from_matrix(s.M[:,:,:3]))(t).as_matrix()
    c=np.stack([np.interp(t,np.arange(45),x) for x in s.C.T],1)
    s.cam=s.tensor(np.concatenate([R,-R@c[:,:,None]],2))
    (out/'frames').mkdir(exist_ok=True)
    for i in range(450):
        assert cv2.imwrite(str(out/'frames'/f'{i:03}.png'),frame(i),[cv2.IMWRITE_PNG_COMPRESSION,1])
    (out/'quality.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':movie()
