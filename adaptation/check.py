"""Held-out bridge geometry and synthetic cost interventions."""
import numpy as np
from .planner import detour
from fusion.maps import terrain,inflate
from .prepare import out

def check():
    geo=np.load('bridge_geo.npz')
    origin=np.array([-139.2,113.2])
    grid=np.full((33,71),-np.inf)
    tri=(geo['v'][geo['f']]-[*origin,0])*[10,10,1]
    for abc in tri[((tri[:,:,:2].max(1)>=0)&(tri[:,:,:2].min(1)<=[70,32])).all(1)]:
        a,b,c=abc[:,:2]
        B=np.array([b-a,c-a])
        if abs(np.linalg.det(B))<1e-5:continue
        y,x=np.indices(grid.shape)
        u,v=((np.c_[x.ravel(),y.ravel()]-a)@np.linalg.inv(B)).T
        ok=(u>=0)&(v>=0)&(u+v<=1)
        z=np.c_[1-u-v,u,v]@abc[:,2]
        grid.flat[ok]=np.maximum(grid.flat[ok],z[ok])
    grid[~np.isfinite(grid)]=np.nan
    _,s,r,step,rel,support=terrain(grid.astype('f'),.1)
    g=inflate(np.where(support<.91,3,np.where((s>15)|(r>.045)|(step>.115)|(rel>.35),2,1)),.1)
    a=dict(origin=origin,cell=.1,cost=np.where(g==1,s/15,np.inf))
    def plan():return detour(a,origin+[1.5,1.6],114.8,origin+[3.25,1.5])
    first=plan()
    print('bridge feasible cells',np.sum(g==1),'initial offset',first)
    assert first is not None
    np.savez(out/'bridge.npz',height=grid,geometric=g,**a)
    rows=np.indices(grid.shape)[0]
    a['cost'][(rows-16)*first>0]+=8
    second=plan()
    print('synthetic high cost on preferred side',second)
    assert second*first<0
    a['cost'][:,30]=np.inf
    assert plan() is None
    print('blocked corridor rejected')
if __name__=='__main__':check()
