from ling import *
model=load()
def run(n,paths):
    for size in (518,392,308):
        try:
            infer(model,paths,base/f'runs/ling_hd/{n}.npz',size)
            print(n,size,torch.cuda.max_memory_allocated()/1e9)
            return
        except torch.cuda.OutOfMemoryError:
            model.clean_kv_cache()
            torch.cuda.empty_cache()
    raise RuntimeError(n)
for f in sorted((base/'runs/ling').glob('*.npz')):
    run(f.stem,np.load(f)['paths'])
run('aerial',[base/'Taj'/n for n in ['air83025471.png','South107138776.jpg','ref113235.jpg']])
run('portal',[base/'Taj'/n for n in ['East76558828.jpg','East76558826.jpg','North21117293.jpg']])
