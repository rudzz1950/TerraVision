"""Generate a synthetic textured ground plane and raised patch for testing."""
import numpy as np
import cv2
from pathlib import Path
folder=Path('data/demo')
folder.mkdir(parents=True,exist_ok=True)
rng=np.random.default_rng(42)
textures=[cv2.GaussianBlur(rng.integers(0,256,(900,1200,3),dtype=np.uint8),(5,5),1) for _ in range(2)]
y,x=np.mgrid[:480,:640].astype('f')
for i in range(9):
    for k,scale in enumerate([1,.78]):
        u=(x-320)*scale+500+i%3*100
        v=(y-240)*scale+370+i//3*80
        layer=cv2.remap(textures[k],u,v,cv2.INTER_LINEAR)
        if k==0:
            img=layer
        else:
            mask=(abs(u-600)<120)&(abs(v-450)<90)
            img[mask]=layer[mask]
    cv2.imwrite(str(folder/f'{i}.png'),img)
