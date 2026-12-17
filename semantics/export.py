from .data import OUT,NAMES,COLORS,ROOT
import numpy as np,json,base64,csv

def write(folder):
    xyz,rgb,lab,conf=[np.load(folder/(k+'.npy'),mmap_mode='r') for k in ('xyz','rgb','labels','confidence')]
    n=len(xyz)
    header=f'ply\nformat binary_little_endian 1.0\ncomment MALiBU3D LitePT-B RGB and XYZ only\nelement vertex {n}\n'
    for name in 'x y z red green blue label confidence'.split():
        header+='property '+('float' if name in ['x','y','z','confidence'] else 'uchar')+' '+name+'\n'
    with open(folder/'Semantic.ply','wb') as f:
        f.write((header+'end_header\n').encode())
        for i in range(0,n,200000):
            s=slice(i,i+200000)
            a=np.empty(len(lab[s]),dtype=[('xyz','<f4',3),('color','u1',3),('id','u1'),('score','<f4')])
            a['xyz']=xyz[s];a['color']=COLORS[lab[s]];a['id']=lab[s];a['score']=conf[s]
            a.tofile(f)
    counts=np.bincount(lab,minlength=15)
    with open(folder/'classes.csv','w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['id','class','color','points','percent','mean_max_softmax'])
        for j,k in enumerate(NAMES):
            writer.writerow([j,k,'#'+bytes(COLORS[j]).hex(),counts[j],100*counts[j]/n,float(conf[lab==j].mean()) if counts[j] else ''])
    ids=np.random.default_rng(37).choice(n,min(420000,n),replace=False)
    center=np.mean(np.percentile(xyz[ids],[1,99],axis=0),axis=0)
    data=np.empty((len(ids),11),np.uint8)
    data[:,:6]=np.rint((xyz[ids]-center)*300).astype('<i2').view('u1')
    data[:,6:9]=rgb[ids];data[:,9]=lab[ids];data[:,10]=np.round(conf[ids]*255)
    return dict(title='Outdoor Test 1' if folder.name=='outdoor' else 'Vineyard',n=n,
                counts=counts.tolist(),agreement=json.loads((folder/'sensitivity.json').read_text())['agreement'],
                score=float(conf.mean()),low=float((conf<.5).mean()),points=base64.b64encode(data).decode())
if __name__=='__main__':
    scene=[write(OUT/n) for n in ['outdoor','vineyard']]
    html=(ROOT/'semantics/view.html').read_text(encoding='utf8')
    (OUT/'Explore.html').write_text(html.replace('@@DATA@@',json.dumps([scene,NAMES,COLORS.tolist()])),encoding='utf8')
    for s in scene: print(s['title'],s['score'],s['low'])
