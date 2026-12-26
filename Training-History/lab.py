import os,sys,math,csv,json
from pathlib import Path
import torch,numpy as np
from torch import nn
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from collections import Counter
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
B=128
years={'Vote':1958,'Delta':1960,'MLP':1986,'Local':1989,'RNN':1990,'LSTM':1997,'GRU':2014,'Skip':2015,'Att1':2017,'Att4':2017,'LinAtt':2020,'Mixer':2021,'Experts':2017,'GateFF':2020,'GatedAtt':2025}
extras={'ProjCat':2003,'DeepAdd':2015,'DepthAtt':2026,'RNNall':1990,'LSTMall':1997,'GRUall':2014,'Experts8':2017,'Experts1':2017,'Thin':2017}
main=dict(years);years.update(extras)
tasks=['optdigits','pendigits','fashion','text']
class Count(TorchDispatchMode):
 def __init__(self):super().__init__();self.ops=Counter();self.unknown=set()
 def __torch_dispatch__(self,func,types,args=(),kwargs=None):
  out=func(*args,**(kwargs or {})); k=func._schema.name.split('::')[-1].rstrip('_')
  n=out.numel() if torch.is_tensor(out) else 0
  if k in ['mm','bmm','addmm']:
   v=2*n*args[1 if k=='addmm' else 0].size(-1)
   if k=='addmm':v+=n
  elif k in ['mul','add','sub','rsub','div','reciprocal','sqrt','rsqrt','neg','pow','exp','log','relu','threshold_backward']:v=n
  elif k in ['addcmul','addcdiv','lerp']:v=3*n
  elif k in ['mean','sum']:v=args[0].numel()
  elif k=='tanh':v=n
  elif k=='sigmoid':v=4*n
  elif k in ['tanh_backward','sigmoid_backward']:v=3*n
  elif k=='_softmax':v=4*n
  elif k=='_log_softmax':v=4*n+n//args[0].shape[-1]
  elif k in ['_softmax_backward_data','_log_softmax_backward_data']:v=4*n
  elif k=='nll_loss_forward':v=2*args[0].shape[0]
  elif k=='nll_loss_backward':v=args[1].shape[0]
  elif k in ['index_add','index_put','scatter_add']:v=args[-1].numel() if torch.is_tensor(args[-1]) else args[-2].numel()
  elif k=='native_layer_norm':v=8*args[0].numel()
  elif k=='native_layer_norm_backward':v=15*args[0].numel()
  else:self.unknown.add(k);return out
  self.ops[k]+=v
  return out
class Net(nn.Module):
 def __init__(self,k,d,c):
  super().__init__();self.k=k.replace('all','');self.allpos=k.endswith('all');k=self.k;w=12;self.w=w
  if k in ['Vote','Delta']:self.head=nn.Linear(8*d,c);return
  if k=='ProjCat':
   self.emb=nn.Linear(d,8,bias=False);self.body=nn.Linear(64,32);self.head=nn.Linear(32,c);return
  if k in ['DeepAdd','DepthAtt']:
   self.emb=nn.Linear(d*8,32);self.body=nn.ModuleList([nn.Linear(32,32) for _ in range(4)])
   self.head=nn.Linear(32,c);self.proj=nn.Parameter(torch.zeros(4,32)) if k=='DepthAtt' else None
   return
  if k in ['MLP','Skip']:
   self.a=nn.Linear(d*8,32);self.b=nn.Linear(32,32);self.head=nn.Linear(32,c);return
  if k in ['RNN','LSTM','GRU']:
   p={'RNN':1,'LSTM':4,'GRU':3}[k]
   self.a=nn.Linear(d,p*w);self.b=nn.Linear(w,p*w);self.head=nn.Linear(w*8 if self.allpos else w,c);return
  self.a=nn.Linear(d,w);self.head=nn.Linear(8*w,c)
  if k=='Local':self.b=nn.Linear(w*3,w);return
  if k=='Mixer':self.b=nn.Sequential(nn.Linear(8,16),nn.ReLU(),nn.Linear(16,8))
  else:
   self.qkv=nn.Linear(w,3*w);self.b=nn.Linear(w,w)
   if k=='GatedAtt':self.g=nn.Linear(w,w)
  self.norm=nn.LayerNorm(w)
  if k.startswith('Experts'):
   n=8 if k=='Experts8' else 4;self.route=nn.Linear(w,n)
   self.up=nn.Parameter(torch.randn(n,w,w)/math.sqrt(w))
   self.down=nn.Parameter(torch.randn(n,w,w)/math.sqrt(w))
  elif k=='GateFF':self.up=nn.Linear(w,32);self.down=nn.Linear(16,w)
  elif k=='Thin':self.ff=nn.Sequential(nn.Linear(w,w,bias=False),nn.ReLU(),nn.Linear(w,w,bias=False))
  else:self.ff=nn.Sequential(nn.Linear(w,w*2,bias=False),nn.ReLU(),nn.Linear(w*2,w,bias=False))
 def forward(self,x):
  k=self.k;b=x.size(0);w=self.w
  if k in ['Delta','Vote']:return self.head(x.flatten(1))
  if k in ['MLP','Skip']:
   h=self.a(x.flatten(1)).relu();z=self.b(h).relu();return self.head(z+h if k=='Skip' else z)
  if k=='ProjCat':return self.head(self.body(self.emb(x).flatten(1)).tanh())
  if k in ['DeepAdd','DepthAtt']:
   z=self.emb(x.flatten(1)).relu();vs=[z]
   for i,layer in enumerate(self.body):
    o=layer(z).relu();vs.append(o)
    if k=='DeepAdd':z=z+o
    else:
     r=torch.stack(vs,1);norm=r*torch.rsqrt((r*r).mean(-1,keepdim=True)+1e-6)
     u=(norm*self.proj[i]).sum(-1,keepdim=True).softmax(1)
     z=(r*u).sum(1)
   return self.head(z)
  v=self.a(x)
  if k in ['RNN','LSTM','GRU']:
   h=v.new_zeros(b,w);c=h;allh=[]
   for a in v.unbind(1):
    u=self.b(h)
    if k=='RNN':h=(a+u).tanh()
    elif k=='LSTM':
     i,f,o,g=(a+u).chunk(4,-1);c=f.sigmoid()*c+i.sigmoid()*g.tanh();h=o.sigmoid()*c.tanh()
    else:
     i,j,l=a.chunk(3,-1);m,n,p=u.chunk(3,-1);r=(i+m).sigmoid();z=(j+n).sigmoid();h=z*h+(1-z)*(l+r*p).tanh()
    allh.append(h)
   return self.head(torch.cat(allh,-1) if self.allpos else h)
  if k=='Local':
   q=F.pad(v.relu(),(0,0,1,1)).unfold(1,3,1).flatten(2)
   return self.head(self.b(q).relu().flatten(1))
  if k=='Mixer':z=self.b(v.transpose(1,2)).transpose(1,2)
  else:
   heads=1 if k=='Att1' else 4
   q,h,u=[p.reshape(b,8,heads,w//heads).transpose(1,2) for p in self.qkv(v).chunk(3,-1)]
   if k=='LinAtt':
    q=q.relu()+1;h=h.relu()+1
    y=(q@(h.transpose(-1,-2)@u))/((q*h.sum(-2,keepdim=True)).sum(-1,keepdim=True)+1e-6)
   else:y=((q@h.transpose(-1,-2))/math.sqrt(w//heads)).softmax(-1)@u
   y=y.transpose(1,2).reshape(b,8,w)
   if k=='GatedAtt':y=y*self.g(v).sigmoid()
   z=self.b(y)
  x=self.norm(z+v)
  if k.startswith('Experts'):
   active=1 if k=='Experts1' else 2;weights,ids=self.route(x).topk(active,-1);weights=weights.softmax(-1);idx=ids.flatten()
   a=x.unsqueeze(2).expand(-1,-1,active,-1).reshape(-1,1,w)
   u=torch.bmm(torch.bmm(a,self.up[idx]).relu(),self.down[idx]).reshape(b,8,active,w)
   z=(u*weights.unsqueeze(-1)).sum(2)
  elif k=='GateFF':
   a,h=self.up(x).chunk(2,-1);z=self.down(a*a.sigmoid()*h)
  else:z=self.ff(x)
  return self.head((z+x).flatten(1))
def step(m,x,y,opt,lr):
 if m.k in ('Vote','Delta'):
  with torch.no_grad():
   s=m(x);t=F.one_hot(y,m.head.out_features).float()
   e=t-(F.one_hot(s.argmax(1),t.size(1)).float() if m.k=='Vote' else s)
   e.mul_(lr/B);m.head.weight.add_(e.T@x.flatten(1));m.head.bias.add_(e.sum(0))
 else:
  opt.zero_grad(set_to_none=True);loss=F.cross_entropy(m(x),y);loss.backward();opt.step()
def init(k,x,c,seed,ix):
 torch.manual_seed(1013+seed);m=Net(k,x.size(2),c)
 if k in ('Vote','Delta'):
  with torch.no_grad():m.head.weight.zero_();m.head.bias.zero_()
  return m,None,[.1,.5][ix] if k=='Vote' else [0.2,1.][ix]/(1+float(x.flatten(1).square().sum(1).max()))
 lr=[.003,.01][ix];return m,torch.optim.Adam(m.parameters(),lr=lr,foreach=False,fused=False),lr
def task(name):
 d=np.load('data/'+name+'.npz')
 return [torch.from_numpy(d[s]) for s in d.files]
def profile(name,k):
 x,y,*_=task(name);m,opt,lr=init(k,x,int(y.max()+1),0,0)
 step(m,x[:B],y[:B],opt,lr)
 with Count() as cc:step(m,x[:B],y[:B],opt,lr)
 return dict(flops=sum(cc.ops.values()),params=sum(p.numel() for p in m.parameters()),ops=dict(cc.ops),excluded=sorted(cc.unknown))
def train(name,k,j,seed,d,w):
 x,y,v,r,u,t=task(name); c=int(y.max()+1);m,opt,lr=init(k,x,c,seed,j)
 f=d['flops'];lim={str(p):int(p*1e6//f) for p in [32,96,288,864]};lim['sameD']=8192//B
 idx=torch.Generator().manual_seed(1901+seed);base=y.bincount().argmax();a0=(t==base).double().mean().item()
 for i in range(1,max(lim.values())+1):
  if (i-1)%(len(x)//B)==0:order=torch.randperm(len(x),generator=idx).view(-1,B)
  ii=order[(i-1)%len(order)]
  step(m,x[ii],y[ii],opt,lr)
  if i in lim.values():
   with torch.no_grad():
    ev=m(v);et=m(u);assert torch.isfinite(et).all()
    acc=(et.argmax(1)==t).double().mean().item()
    for tag,l in lim.items():
     if l==i:w.writerow([name,k,years[k],j,lr,seed,d['params'],tag,f,i,B*i,i*f,a0,(ev.argmax(1)==r).double().mean().item(),acc,100*(acc-a0)/(1-a0)])
if __name__=='__main__':
 if sys.argv[1]=='profile':
  d={a:{k:profile(a,k) for k in years} for a in tasks}
  Path('data/ops.json').write_text(json.dumps(d,indent=1))
  print({k:(a['flops'],a['params']) for k,a in d['text'].items()})
  print(set().union(*[set(a['excluded']) for a in d['text'].values()]))
 else:
  d=json.load(open('data/ops.json'))
  more=sys.argv[1]=='extra'
  for name in sys.argv[2 if more else 1:]:
   with open('data/'+name+('_extra' if more else '')+'.csv','w') as f:
    w=csv.writer(f);w.writerow('task model year option lr seed params budget work_per_step steps exposures work null valid test score'.split())
    for k in (extras if more else main):
     print(name,k,flush=True)
     for seed in range(5):
      for j in [0,1]:train(name,k,j,seed,d[name][k],w)
     f.flush()
