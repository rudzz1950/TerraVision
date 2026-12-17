from .six_faces import out
import splat
if __name__=='__main__':
    splat.train(out,420,limit=100000,previews=[14*j+8 for j in range(6)])
