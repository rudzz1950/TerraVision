from . import six_stage as s
s.center=s.C[s.idx%14]
s.mat=s.M[:,:,:3]
s.export('six_cal',s.D)
