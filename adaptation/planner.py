import numpy as np

def detour(a,pos,center,obs):
    # Straight corridor, sampled in world metres on footprint-expanded grid.
    options=[]
    X=np.linspace(pos[0],obs[0]+2.5,100)
    for offset in (.86,-.86,1.,-1.):
        clearance=abs(center+offset-obs[1])
        if clearance<.82:continue
        ramp=np.clip((X-pos[0])/max(.1,obs[0]-.65-pos[0]),0,1)
        Y=(1-ramp)*pos[1]+ramp*(center+offset*np.clip((obs[0]+2.5-X)/1.45,0,1))
        x,y=np.rint((np.c_[X,Y]-a['origin'])/a['cell']).astype(int).T
        h,w=a['cost'].shape
        if np.any((x<0)|(x>=w)|(y<0)|(y>=h)):continue
        risk=a['cost'][y,x]
        if np.isfinite(risk).all():
            options.append((risk.mean()+.3*risk.max()+abs(offset)-.6*clearance,offset))
    return min(options)[1] if options else None
