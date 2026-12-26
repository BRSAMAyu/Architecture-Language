"""Independent synthetic worlds for the experience control. No training or external data."""
import numpy as np

EDGES = [(i,j) for i in range(64) for j in (i+1,i+8)
         if j<64 and (j==i+8 or i%8<7)]
def candidates(x):
    a,b=np.array(EDGES).T
    products=x[:,a]*x[:,b]
    return np.concatenate([products,-products],axis=1)
def pair(pair_id,*,root):
    # A and B have the same covariates and independent latent rules and noise.
    streams=np.random.SeedSequence([root,pair_id]).spawn(3)
    x=np.random.default_rng(streams[0]).choice(np.array([-1,1],dtype='i1'),(6144,64))
    h=candidates(x)
    ys=[]
    for stream in streams[1:]:
        rng=np.random.default_rng(stream)
        true=h[:,rng.integers(h.shape[1])]>0
        ys.append((true ^ (rng.random(len(x))<.10)).astype('i1'))
    return x,np.stack(ys)
def oracle(train_x,train_y,query_x):
    """Bayes P(Y=1 | query_x, experience), with uniform prior over 224 rules."""
    err=((candidates(train_x)>0)!=train_y[:,None]).sum(0)
    weights=np.exp(-(err-err.min())*np.log(9.))
    weights/=weights.sum()
    return .10+.80*((candidates(query_x)>0)@weights)
def entropy(p):
    return -(p*np.log2(p)+(1-p)*np.log2(1-p))
if __name__=='__main__':
    assert len(set(EDGES))==112 and len(EDGES)==112
    x,y=pair(0,root=74101) # development only
    assert np.array_equal(pair(0,root=74101)[1],y)
    q=x[2048:]
    for v in y:
        assert np.allclose(oracle(x[:0],v[:0],q),.5)
        for n in [16,64,1024]:
            p=oracle(x[:n],v[:n],q)
            assert np.all((p>=.1-1e-10)&(p<=.9+1e-10))
            assert entropy(p).mean()>=entropy(.1)-1e-10
            assert np.allclose(p+oracle(x[:n],1-v[:n],q),1)
    print('OK: 112 edges, 224 hypotheses, prior, support, entropy and symmetry')
