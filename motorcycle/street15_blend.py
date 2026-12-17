from .street15_restore import *
def blend(i):
    image=cv2.imread(str(out/f'{i:03}.png')).astype('f')
    r,z,ground=geometry(i)
    m=mask[i]
    lat=(C[i]-C[5])@right+z*(r@right)
    # Estimate asphalt chroma and contrast from visible road to the right of the bike.
    a=(r@down)
    area=(a>.19)&(a<.50)&~m&(lat>.1)&(lat<1.5)&ground
    area&=(labels[i]==6)
    reference=np.median(im[i][area],axis=0) if area.sum()>70 else np.median(im[i,120:145,256:310],axis=(0,1))
    road=ground&(a>.035)&(lat>-.22)
    # Use reflected texture residuals from actual clear asphalt rather than a flat fill.
    tex=im[13,123:146,252:308].astype('f')
    tex-=cv2.GaussianBlur(tex,(0,0),2)
    tex=np.clip(tex,-6,6)
    coord=C[i]+r*z[...,None]-C[5]
    def tile(axis,scale,period):
        k=np.mod((coord@axis)*scale,2*period)
        return np.minimum(k,2*period-k).astype(int)
    grain=tex[tile(forward,115,22),tile(right,160,55)]
    local=image-cv2.GaussianBlur(image,(0,0),3)
    replace=(m&road).astype('f')
    weight=cv2.GaussianBlur(road.astype('f'),(0,0),3)*np.clip((a-.03)*30,0,1)
    pavement=reference+grain*.6+np.clip(local,-9,9)*.38
    target=image*(1-weight[...,None])+pavement*weight[...,None]
    # Match the observed boundary with a smooth, decaying correction.
    edge=cv2.dilate(m.astype('u1'),np.ones((7,7),'u1')).astype(bool)&~m
    diff=np.zeros_like(target)
    diff[edge]=im[i][edge]-target[edge]
    adjust=np.zeros_like(target)
    for sigma in (18,8,3):
        num=cv2.GaussianBlur(diff,(0,0),sigma)
        den=cv2.GaussianBlur(edge.astype('f'),(0,0),sigma)
        value=num/(.01+den[...,None])
        adjust=np.where((den>.025)[...,None],value,adjust)
    if i>=8:
        green=(lat<-.33)&(a>.10)&(x<155)&m
        turf=im[22,117:137,98:132].astype('f')
        noise=turf-cv2.GaussianBlur(turf,(0,0),2)
        detail=noise[tile(forward,90,19),tile(right,100,33)]
        target[green]+=np.clip(detail[green],-17,17)
    target+=adjust
    target[~m]=im[i][~m]
    b=cv2.morphologyEx(m.astype('u1'),cv2.MORPH_GRADIENT,np.ones((5,5),'u1'))>0
    target[b&m]=cv2.GaussianBlur(target,(0,0),1.5)[b&m]
    return np.clip(target,0,255).astype('u1')
if __name__=='__main__':
    result=[blend(i) for i in range(45)]
    cv2.imwrite(str(out/'test.jpg'),np.vstack([result[i] for i in [1,6,13,27,40]]))
