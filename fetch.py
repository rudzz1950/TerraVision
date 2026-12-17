import requests,json,concurrent.futures,pathlib
from PIL import Image
dir=pathlib.Path('data/vineyard')
dir.mkdir(exist_ok=True)
def get(item):
    name=item['rfilename']
    r=requests.get('https://huggingface.co/datasets/AIDroneMap/aidm-vineyard-small/resolve/main/'+name,timeout=90)
    print(name,r.status_code,len(r.content),flush=True)
    if r.ok:
        f=dir/name.split('/')[-1]
        f.write_bytes(r.content)
        if name.startswith('images'): Image.open(f).verify()
with concurrent.futures.ThreadPoolExecutor(6) as pool:
    list(pool.map(get,json.load(open('vineyard.json'))['siblings'][4:16]))
