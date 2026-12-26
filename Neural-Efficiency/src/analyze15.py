from pathlib import Path
import numpy as np,pandas as pd,torch as t
from followup import gather,summarize
import operators,order
r=Path('results')
t.set_num_threads(1)
def test():
    rows=[]
    for seed in range(8):
        perm=t.tensor(np.random.default_rng(18101+seed).permutation(8))
        for d,c in [(24,10),(27,27)]:
            for h in (32,64):
                for kind in ('att1','att4','linear'):
                    t.manual_seed(seed+73133)
                    m=operators.Model(d,h,c,kind).double()
                    z=order.Model(d,h,c,kind).double()
                    z.load_state_dict(m.state_dict());z.order=perm;z.back=perm.argsort()
                    if kind=='linear':
                        with t.no_grad():z.mix.weight.copy_(m.mix.weight[perm][:,perm])
                    x=t.randn((8,8,d),requires_grad=True,dtype=t.double)
                    a=m(x);b=z(x)
                    grad=lambda f:t.autograd.grad(f.square().sum(),x)[0]
                    rows.append(dict(seed=seed,d=d,h=h,kind=kind,pred=float((a-b).detach().abs().max()),grad=float((grad(a)-grad(b)).abs().max())))
    a=pd.DataFrame(rows)
    a.to_csv(r/'e15_symmetry.csv',index=False)
    assert a.pred.max()<1e-10 and a.grad.max()<1e-10
    print('max symmetry discrepancy',a.pred.max(),a.grad.max())
def score():
    x=gather('e15','order')
    assert x.job.nunique()==960
    b=pd.read_csv(r/'e14_meta.csv.gz')
    m=pd.read_csv(r/'e15_meta.csv.gz')
    common=['ds','seed','n','h','lr','kind','init','ref','mm','idx_hash','subset_hash','source']
    assert len(m.merge(b,on=common,validate='m:1'))==len(m)
    a=pd.read_csv(r/'e14_choice.csv.gz').query('price=="ref" and mode=="early" and width>0')
    key=['ds','seed','n','h','kind']
    pairs=[]
    for budget in (1,2,4,8):
        w=x[(x.step>0)&(x.step*x.ref<=budget*1e9)].sort_values(['val','step','lr']).drop_duplicates(key+['change'])
        u=a[a.budget==budget].merge(w,on=key,suffixes=('_natural','_changed'),validate='1:m')
        assert len(u)==480
        u['gain']=u.test_changed-u.test_natural
        pairs.append(u)
    d=pd.concat(pairs)
    d.to_csv(r/'e15_pairs.csv.gz',index=False)
    z=summarize(d,['ds','kind','change'])
    s=summarize(d,['ds','kind','change','budget','h','n'])
    s.to_csv(r/'e15_fine.csv',index=False)
    z=z.merge(s.assign(positive=s['mean']>0).groupby(['ds','kind','change']).positive.sum().reset_index())
    z.to_csv(r/'e15_order.csv',index=False)
    print(z.round(5).to_string(index=False))
    w=d.query('change=="reverse"').groupby(['ds','seed','kind']).gain.mean().unstack('ds').reset_index()
    w['gain']=abs(w.text)-abs(w.cifar8)
    summarize(w,['kind']).to_csv(r/'e15_reverse_interaction.csv',index=False)
if __name__=='__main__':
    import sys
    test()
    if len(sys.argv)<2:score()
