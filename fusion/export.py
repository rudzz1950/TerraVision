from .audit import *
import csv
C=np.array([[13,23,34],[46,212,165],[249,104,85],[235,187,86]],'uint8')
L=np.array([[235,187,86],[155,169,194],[173,126,91],[170,220,87],[228,110,85],[18,152,101],[42,124,239]],'uint8')
def draw_text(pic,msg,x,y,sz=.58,col=(228,237,241),bold=1):
    cv2.putText(pic,msg,(x,y),cv2.FONT_HERSHEY_SIMPLEX,sz,col,bold,cv2.LINE_AA)

def save(out,layer,data):
    cv2.imwrite(str(out/(layer+'.png')),data[::-1,:,::-1])

def build():
    summary=np.full((964,1460,3),[13,23,34],np.uint8)
    draw_text(summary,'DRONE3D    /    ROVER FOOTPRINT',32,42,.84,(192,234,220),2)
    for j,label in enumerate(['Candidate','Blocked','Unknown','No surface']):
        x=740+j*175
        cv2.rectangle(summary,(x,25),(x+16,41),C[(j+1)%4].tolist() if j!=3 else (40,52,67),-1)
        draw_text(summary,label,x+23,40)
    for row,name in enumerate(['outdoor','vineyard']):
        out=root/name
        a=dict(np.load(out/'map.npz'))
        h=a['height'];valid=np.isfinite(h)
        for layer in ['geometric','route','local']:
            save(out,layer,C[a[layer]])
        for layer in ['lite','fused','seg']:
            b=L[a[layer]]
            b[~valid]=C[0];save(out,layer,b)
        b=a['source_rgb'].copy();b[~valid]=C[0];save(out,'rgb',b)
        for layer,hi in [('slope',25),('roughness',.05),('quality',1),('height',0),('relative',.4)]:
            lo=0
            if not hi:lo,hi=np.nanpercentile(h,[2,98])
            m=np.clip(np.nan_to_num((a[layer]-lo)/(hi-lo))*255,0,255).astype('uint8')
            b=cv2.applyColorMap(m,cv2.COLORMAP_VIRIDIS)[:,:,::-1].copy()
            b[~valid]=C[0];save(out,layer,b)
        b=np.full((*h.shape,3),[60,79,93],np.uint8)
        b[a['conflict']]=[255,117,104];b[~valid]=C[0];save(out,'conflict',b)
        ids=np.where(valid)
        xyz=np.column_stack((a['origin']+np.column_stack(ids[::-1])*a['cell'],h[valid]))
        for layer,palette in [('route',C),('fused',L)]:
            data=np.empty(len(xyz),dtype=[('xyz','<f4',3),('rgb','u1',3),('label','u1'),('quality','<f4')])
            data['xyz']=xyz;data['rgb']=palette[a[layer][valid]];data['label']=a[layer][valid];data['quality']=a['quality'][valid]
            with open(out/(layer+'.ply'),'wb') as f:
                f.write(('ply\nformat binary_little_endian 1.0\nelement vertex '+str(len(xyz))+'\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar label\nproperty float quality\nend_header\n').encode())
                data.tofile(f)
        y0=row*444+70
        draw_text(summary,['Outdoor Test 1','Vineyard'][row],30,y0+28,.78,(244,242,220),2)
        for j,k in enumerate(['geometric','route']):
            x=30+710*j
            b=C[a[k]][::-1].copy()
            # Preserve the grid aspect ratio and crop only unobserved border.
            yy,xx=np.where(valid[::-1])
            b=b[yy.min():yy.max()+1,xx.min():xx.max()+1]
            scale=min(690/b.shape[1],332/b.shape[0])
            b=cv2.resize(b,None,fx=scale,fy=scale,interpolation=cv2.INTER_NEAREST)
            ox=x+(690-b.shape[1])//2
            summary[y0+59:y0+59+len(b),ox:ox+b.shape[1]]=b
            pct=100*np.sum(a[k]==1)/valid.sum()
            draw_text(summary,('Geometry only' if j==0 else 'Geometry + semantic checks')+f'     /     {pct:.1f}% candidate',x,y0+419,.64)
    cv2.imwrite(str(root/'comparison.png'),summary[:,:,::-1])
    cv2.imwrite(str(root/'preview.jpg'),cv2.resize(summary[:,:,::-1],(876,578),interpolation=3),[1,97])
def dashboard():
    summaries={n:json.loads((root/n/'summary.json').read_text()) for n in ('vineyard','outdoor')}
    with open(root/'benchmark.csv') as f:rows=list(csv.DictReader(f))
    assert len(rows)==6
    page=Path('fusion/view.html').read_text(encoding='utf8')
    (root/'Explore.html').write_text(page.replace('@@STATS@@',json.dumps(summaries)).replace('@@ROWS@@',json.dumps(rows)),encoding='utf8')

if __name__=='__main__':
    build()
    if (root/'benchmark.csv').exists():dashboard()
