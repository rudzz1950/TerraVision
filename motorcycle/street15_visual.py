from .street15_blend import *
rng=np.random.default_rng(23)
cloud=trimesh.load(root/'static.ply',process=False)
pts=[cloud.vertices];colors=[cloud.colors[:,:3]]
flags=[np.zeros(len(cloud.vertices),'u1')]
images=[]
for i in range(45):
    img=blend(i)
    images.append(img)
    r,z,ground=geometry(i)
    sky=(labels[i]==2)&~mask[i]
    # Far-field dome for background. Keep clouds out of road geometry.
    z[sky]=80/np.linalg.norm(r[sky],axis=1)
    weight=np.where(sky,.18,np.where(ground,1.,.68))
    use=rng.random((h,w))<weight*.155
    pts.append(C[i]+r[use]*z[use,None])
    colors.append(img[use][:,::-1])
    flags.append(np.where(mask[i][use],2,1))
trimesh.PointCloud(np.vstack(pts),colors=np.vstack(colors)).export(root/'visual.ply')
np.save(root/'visual_flags.npy',np.concatenate(flags))
final=root/'blended'
final.mkdir(exist_ok=True)
writer=cv2.VideoWriter(str(root/'restored.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),3,(w,h-h%2))
for i,img in enumerate(images):
    cv2.imwrite(str(final/f'{i:03}.png'),img)
    writer.write(img[:h-h%2])
writer.release()
cv2.imwrite(str(root/'revised.jpg'),np.vstack([np.hstack([im[i],images[i]]) for i in [5,15,27,40]]))
