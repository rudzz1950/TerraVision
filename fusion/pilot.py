import numpy as np
from scipy.spatial.transform import Rotation
from street_camera import W,H,F
class Pilot:
    obstacle=None
    def __init__(self,spawn,grid=None):self.spawn=spawn;self.grid=grid;self.offset=None
    def step(self,rgb,z,o,A,pose):
        x,y=pose[:2]
        heading=Rotation.from_quat(pose[[4,5,6,3]]).as_euler('xyz')[2]
        red=rgb[:,:,2].astype(float)
        marked=(red>160)&(red>1.7*rgb[:,:,1])&(rgb[:,:,0]<80)
        v,u=np.where((z>.15)&(z<3.5)&marked)
        pts=o+(np.column_stack(((u-W/2)/F,(v-H/2)/F,np.ones(len(v))))*z[v,u,None])@A.T
        pts=pts[pts[:,2]>pose[2]+.08]
        if len(pts)>100 and self.obstacle is None:
            self.obstacle=np.median(pts[:,:2],axis=0)
        target=self.spawn[1]
        mode='CRUISE'
        if self.obstacle is not None:
            dx=self.obstacle[0]-x
            side=1 if self.obstacle[1]<self.spawn[1] else -1
            if dx> -1.05:
                if self.grid is not None:
                    from adaptation.planner import detour
                    if self.offset is None:
                        self.offset=detour(self.grid,pose[:2],target,self.obstacle)
                    if self.offset is None:return np.zeros(4),'NO PATH',len(pts)
                    side=np.sign(self.offset)
                target+=self.offset if self.grid is not None else side*.86
                mode='PASS LEFT' if side>0 else 'PASS RIGHT'
            else:mode='RECENTER'
        angle=np.clip((target-y)*1.2,-.55,.55)
        turn=np.clip((angle-heading)*5,-2.6,2.6)
        speed=4.2-abs(turn)*.18
        # Emergency stop for unmarked obstacles in the immediate forward lane.
        v,u=np.where((z>.05)&(z<.65))
        points=o+(np.column_stack(((u-W/2)/F,(v-H/2)/F,np.ones(len(v))))*z[v,u,None])@A.T
        if np.sum((points[:,2]>pose[2]+.02)&(abs((u-W/2)*z[v,u]/F)<.29))>70:
            speed=turn=0;mode='STOP'
        return np.clip(speed+turn*np.array([1,-1,1,-1]),-5,5),mode,len(pts)
