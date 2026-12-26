from experiment import sha,hashes,raw,Path,np
f=raw/'cifar10_v.npz'
assert sha(f)==hashes['cifar']
a=[]
with np.load(f) as z:
    for sp,n in [('tr',45000),('va',1024),('te',2048)]:
        x=z['x_'+sp][:n].reshape(n,3,8,4,8,4).mean((3,5))
        a.extend([x,z['y_'+sp][:n]])
p=Path('data/cifar8.npz')
np.savez_compressed(p,*a)
Path('data/cifar8.sha').write_text(sha(p))
