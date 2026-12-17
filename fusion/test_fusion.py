from .maps import terrain,inflate,classify
from .policy import veto
import numpy as np,unittest

class Tests(unittest.TestCase):
    def test_plane_and_gap(self):
        y,x=np.indices((41,41))
        h=(.01*x).astype('f')
        h[0,0]=np.nan
        normal,slope,rough,step,relative,support=terrain(h,.1)
        self.assertAlmostEqual(float(slope[20,20]),np.degrees(np.arctan(.1)),places=3)
        self.assertTrue(np.isnan(normal[0,0]).all())
        self.assertTrue(np.isfinite(rough[1:,1:]).all())

    def test_conflict(self):
        a=np.array([6,1,1,2],dtype='uint8')
        x=np.ones(4)
        cls,conflict,risk=classify(a,x,np.array([1,1,0,2]),x,x*3,np.array([1,1,1,0]))
        self.assertTrue(conflict[0] and risk[0])
        self.assertEqual(cls.tolist(),[0,1,1,0])

    def test_footprint(self):
        a=np.ones((40,40),'uint8')
        a[15,15]=2
        a[25,25]=3
        b=inflate(a,.1)
        self.assertEqual(b[15,20],2)
        self.assertEqual(b[25,21],3)
        self.assertEqual(b[0,0],3)
        self.assertEqual(b[9,9],1)

    def test_veto(self):
        grid=np.ones((15,15),'uint8')
        a=dict(route=grid,origin=np.zeros(2),cell=.1)
        for value in [0,1,2,3]:
            grid[3,5]=value
            self.assertEqual(veto(a,'route',np.array([.3,.3]),np.array([1,0])),value!=1)
        self.assertTrue(veto(a,'route',np.array([1.4,.4]),np.array([1,0])))

    def test_exports(self):
        from .audit import root
        import trimesh
        for n in ['outdoor','vineyard']:
            d=np.load(root/n/'map.npz')
            valid=np.isfinite(d['height'])
            self.assertTrue(np.all(d['route'][~valid]==0))
            self.assertTrue(np.all(d['geometric'][d['route']==1]==1))
            self.assertTrue(np.all(np.isfinite(d['normal'][valid])))
            for k in ['route','fused']:
                self.assertEqual(len(trimesh.load(root/n/(k+'.ply'),process=False).vertices),int(valid.sum()))

if __name__=='__main__':unittest.main()
