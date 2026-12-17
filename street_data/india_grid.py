"""Experimental local road evidence, 20 cm bins, no inference through gaps."""
from pathlib import Path
import numpy as np,cv2,trimesh
from scipy.ndimage import distance_transform_edt,gaussian_filter,maximum_filter,minimum_filter
import sys
p=Path('runs/india')/sys.argv[sys.argv.index('--stage')+1] if '--stage' in sys.argv else Path('runs/india/six') if '--six' in sys.argv else Path('runs/india/ride360' if '--ride360' in sys.argv else 'runs/india/street')
def build():
    reg=np.load(p/'registration.npz')
    fit=np.load(p.parent/'six/registration.npz')['fit'] if '--stage' in sys.argv else reg['fit']
    direction=fit[-1]-fit[0];direction/=np.linalg.norm(direction)
    u,v=direction
    basis=np.array([[u,-v],[v,u]])
    cloud=trimesh.load(p/'dense.ply',process=False)
    a=np.load(p/'classes.npz')
    road=a['ade']==6
    xyz=np.array(cloud.vertices)
    xy=(xyz[:,:2]-fit[0])@basis
    origin=np.floor(xy[road].min(0))-2
    size=np.ceil((xy[road].max(0)+2-origin)/.2).astype(int)+1
    if '--stage' in sys.argv:
        ref=np.load(p.parent/'six/grid.npz')
        end=np.maximum(origin+size*.2,ref['origin']+np.array(ref['state'].shape[::-1])*.2)
        origin=np.minimum(origin,ref['origin'])
        size=np.ceil((end-origin)/.2).astype(int)
    x,y=np.rint((xy-origin)/.2).astype(int).T
    valid=(x>=0)&(y>=0)&(x<size[0])&(y<size[1])
    key=y*size[0]+x
    shape=tuple(size[::-1])
    def counts(k):return np.bincount(k,minlength=int(size.prod())).reshape(shape)
    total=counts(key[valid]);n=counts(key[road])
    frames=counts(np.unique(key[road]*100+a['frame'][road])//100)
    order=np.lexsort((xyz[road,2],key[road]))
    k,start,c=np.unique(key[road][order],return_index=True,return_counts=True)
    h=np.full(shape,np.nan)
    heights=xyz[road,2][order]
    h.flat[k]=heights[start+c//2]
    spread=np.zeros(shape);spread.flat[k]=heights[start+3*c//4]-heights[start+c//4]
    supported=(n>=2)&(n>=.8*total)&(spread<.12)
    smooth=gaussian_filter(np.where(supported,h,0),1)/np.maximum(gaussian_filter(supported.astype(float),1),1e-9)
    slope=np.degrees(np.arctan(np.hypot(*np.gradient(smooth,.2))))
    hazard=((slope>15)|(abs(smooth-h)>.085))&supported
    hazard|=(total>=3)&((n<.5*total)|(spread>=.12))
    state=np.where(hazard,2,np.where(supported,1,0))
    safe=distance_transform_edt(state==1)>.45/.2
    # Longest contiguous centerline candidate along local x
    y,x=np.where(np.diff(np.pad(safe.astype(int),((0,0),(1,1))),axis=1))
    lengths=x[1::2]-x[::2]
    j=2*lengths.argmax()
    row,l,r=int(y[j]),int(x[j]),int(x[j+1]-1)
    print(shape,'road pixels',road.sum(),'states',np.bincount(state.ravel()),'route',row,l,r,(r-l)*.2,'multiple views',np.mean(frames[row,l:r+1]>1))
    np.savez_compressed(p/'grid.npz',state=state,safe=safe,height=smooth,raw=h,slope=slope,frames=frames,origin=origin,basis=basis,offset=fit[0],cell=.2,route=[row,l,r])
    im=np.array([[36,26,20],[84,155,42],[66,76,207]],'u1')[state]
    im[safe]=[126,221,74]
    cv2.line(im,(l,row),(r,row),(35,225,255),2)
    cv2.imwrite(str(p/'map.png'),cv2.resize(im[::-1],None,fx=2,fy=2,interpolation=0))
if __name__=='__main__':build()
