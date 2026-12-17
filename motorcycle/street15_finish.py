from .street15_restore import *
def finish(i):
    a=cv2.imread(str(root/'blended'/f'{i:03}.png')).astype('f')
    if i<7:return a.astype('u1')
    dist=cv2.distanceTransform(mask[i].astype('u1'),2,5)
    r,z,g=geometry(i)
    # Draw fine detail for the verge from unobstructed strips.
    texture=im[26,124:145,100:137].astype('f')
    coord=C[i]+r*np.minimum(.29/np.maximum(.02,r@down),3)[...,None]-C[5]
    def uv(axis,scale,period):
        k=np.mod((coord@axis)*scale,2*period)
        return np.minimum(k,2*period-k).astype('f')
    patch=cv2.remap(texture,np.minimum((x+7*i)%72,72-(x+7*i)%72).astype('f'),np.minimum((y-117)%40,40-(y-117)%40).astype('f'),cv2.INTER_LINEAR)
    target=cv2.GaussianBlur(a,(0,0),6)
    detail=patch-cv2.GaussianBlur(patch,(0,0),2.2)
    grass=.52*target+.48*patch+.28*detail
    gate=np.clip((y-109)/15,0,1)*np.clip((141-x)/30,0,1)*np.clip(dist/7,0,1)
    weight=gate[...,None]
    a=a*(1-weight)+weight*grass
    # Blend over the mask outline; restore unmasked pixels after processing.
    feather=cv2.GaussianBlur(a,(0,0),3)
    a=np.where(((dist>0)&(dist<6))[...,None],.5*feather+.5*a,a)
    return np.clip(a,0,255).astype('u1')
if __name__=='__main__':
    imgs=[finish(i) for i in range(45)]
    cv2.imwrite(str(root/'final_test.jpg'),np.vstack([imgs[i] for i in [12,24,32,42]]))
