import sys,json
from bridge_net import Net,t
import pandas as pd
t.set_num_threads(1)
d=pd.read_csv('results/nds_pairs.csv.gz').query('widths=="16,32,64"')
assert len(d)==8
manifest=[]
for row in d.itertuples():
    D=list(map(int,row.depths.split(',')))
    for skip,label in enumerate(['p','r']):
        net=Net(D,skip)
        mac=[]
        def count(l,x,y):
            mac.append(y.numel()*l.weight[0].numel())
        for l in net.modules():
            if isinstance(l,(t.nn.Conv2d,t.nn.Linear)):l.register_forward_hook(count)
        with t.no_grad():net.eval()(t.zeros(1,3,32,32))
        P=sum(p.numel() for p in net.parameters())
        assert P==getattr(row,'params_'+label)
        m=getattr(row,'F_epoch_proxy_'+label)/300000
        print(D,label,P,sum(mac),m,m-sum(mac))
        manifest.append(dict(depths=D,skip=skip,params=P,mac=sum(mac),published=m,job=getattr(row,'job_'+label)))
with open('data/bridge_design.json','w') as f:json.dump(manifest,f,indent=2)
