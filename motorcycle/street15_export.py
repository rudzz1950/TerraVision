from .street15_finish import finish,root,im,mask
import cv2,numpy as np,json
def export():
    def writer(name,w,h):
        return cv2.VideoWriter(str(root/name),cv2.VideoWriter_fourcc(*'mp4v'),3,(w,h))
    final=writer('repaired.mp4',384,192)
    compare=writer('splat_comparison.mp4',1152,224)
    header=np.full((32,1152,3),26,'u1')
    for k,title in enumerate(['Input','Repaired video','Gaussian render']):
        cv2.putText(header,title,(k*384+10,22),0,.57,(255,255,255),1,cv2.LINE_AA)
    for i in range(45):
        repaired=finish(i)
        assert np.array_equal(repaired[~mask[i]],im[i][~mask[i]])
        rendered=cv2.imread(str(root/'display_splats'/f'view_{i:02}.png'))
        row=np.vstack([header,np.hstack([im[i,:192],repaired[:192],cv2.resize(rendered,(384,192))])])
        final.write(repaired[:192])
        compare.write(row)
        if i==24:cv2.imwrite(str(root/'splat_comparison.jpg'),row)
    final.release()
    compare.release()
    for name in ['repaired.mp4','splat_comparison.mp4','display_splats/render.mp4','static_splats/render.mp4']:
        cap=cv2.VideoCapture(str(root/name))
        n=0
        while cap.grab():n+=1
        assert n==45 and cap.get(5)==3
        cap.release()
    for model in ['static_splats','display_splats']:
        d=root/model
        pts=np.frombuffer((d/'splats.ply').read_bytes().split(b'end_header\n')[1],'<f4').reshape(-1,17)
        assert np.isfinite(pts).all()
        print(model,len(pts))
    print(np.bincount(np.load(root/'display_splats/synthetic.npy')))
if __name__=='__main__':export()
