from pathlib import Path
import splat,shutil
p=Path('runs/india/six_joint')
shutil.copytree(p.parent/'six/scene/images',p/'scene/images',dirs_exist_ok=True)
splat.train(p,420,limit=100000,previews=[14*j+8 for j in range(6)])
