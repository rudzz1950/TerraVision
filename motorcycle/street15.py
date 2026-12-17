from pathlib import Path
import cv2,numpy as np,json
root=Path('runs/india/street15')
if __name__=='__main__':
    frames=root/'frames'
    frames.mkdir(exist_ok=True,parents=True)
    v=cv2.VideoCapture(str(root.parent/'hump20.mp4'))
    fps=v.get(5)
    print(fps,v.get(7))
    assert fps>0 and v.get(7)>=15*fps
    writer=cv2.VideoWriter(str(root/'input.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),30,(960,540))
    assert writer.isOpened()
    n=-1
    for k in range(450):
        while n<round(k*fps/30):
            assert v.grab()
            n+=1
        ok,im=v.retrieve()
        assert ok
        small=cv2.resize(im,(960,540),interpolation=cv2.INTER_AREA)
        writer.write(small)
        if k%10==0:cv2.imwrite(str(frames/f'{k//10:03}.jpg'),small)
    v.release()
    writer.release()
    from main import reconstruct
    reconstruct(frames,root/'model',None,384)
