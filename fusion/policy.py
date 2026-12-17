import numpy as np

def veto(a,key,pos,direction):
    # Evaluate the current center and 30cm ahead on footprint-expanded maps.
    xy=pos+np.linspace(0,.30,5)[:,None]*direction/np.linalg.norm(direction)
    x,y=np.rint((xy-a['origin'])/a['cell']).astype(int).T
    grid=a[key]
    if np.any((x<0)|(x>=grid.shape[1])|(y<0)|(y>=grid.shape[0])):return True
    return bool(np.any(grid[y,x]!=1))
