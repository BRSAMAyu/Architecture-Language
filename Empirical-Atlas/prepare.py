import json,zipfile,numpy as np,pandas as pd,re,pickle,hashlib
# Restrict external NASLib file to data primitives & NumPy scalars
class ReadData(pickle.Unpickler):
 def find_class(self,m,n):return {('numpy.core.multiarray','scalar'):np._core.multiarray.scalar,('numpy','dtype'):np.dtype}[m,n]
short={'avg_pool_3x3':'p','nor_conv_3x3':'b','nor_conv_1x1':'a','none':'z','skip_connect':'s'}
def nb():
 d=ReadData(open('sources/nb201_all.pickle','rb')).load()
 out=[]
 for arch,data in d.items():
  edges=''.join(short[x] for x in re.findall(r'([a-z_0-9]+)~',arch))
  # Path edge indices in original string order: 01,02,12,03,13,23
  paths=[''.join(edges[i] for i in p) for p in [[3],[0,4],[1,5],[0,2,5]]]
  valid=[p for p in paths if 'z' not in p]
  depth=[p.count('a')+p.count('b') for p in valid]
  features=[edges,arch,''.join(sorted(edges)),*map(edges.count,'abpsz'),len(valid),sum(z==0 for z in depth),sum('b' in p for p in valid),max(depth,default=0),min(depth,default=0),sum(depth),int(edges[3]=='s'),max([p.count('b')+p.count('p') for p in valid],default=0)]
  for task in ('cifar10','cifar100','ImageNet16-120','cifar10-valid'):
   r=data[task]
   out.append(features+[task,r['epochs'],round(r['flop'],6),round(r['params'],6),r['train_acc1es'],r['eval_acc1es'],r['eval_losses']])
 t=pd.DataFrame(out,columns='id arch bag n1 n3 pool skip zero paths no_conv_paths paths3 deepest shortest sumdepth direct_skip spatial_depth task epochs MFLOPs params_M train_acc acc loss'.split())
 assert t.id.nunique()==15625 and len(t)==62500
 print(t.groupby('task').agg({'acc':['mean','min','max'],'epochs':'mean','MFLOPs':'nunique'}))
 t.to_csv('data/nb201.csv.gz',index=False)
def nds():
 z=zipfile.ZipFile('sources/nds.zip')
 rows=[]
 for f in sorted(z.namelist()):
  if not f.endswith('.json'):continue
  name=f.split('/')[-1][:-5]
  objects=json.load(z.open(f))
  if isinstance(objects,list): objects={'all':objects}
  for subgroup,l in objects.items():
   for i,r in enumerate(l):
    net=r['net'];opt=r['optim'];e=r['test_ep_top1']
    ds=net.get('ds',[''])[1:];ws=net.get('ws',[''])[1:]
    arch=json.dumps(net,sort_keys=True,separators=(',',':'))
    rows.append([name,subgroup,i,r['job_id'],r['rng_seed'],hashlib.sha256(arch.encode()).hexdigest()[:20],arch,net.get('depth',sum(ds)),net.get('width',0),','.join(map(str,ds)),','.join(map(str,ws)),r['flops'],r['params'],opt['base_lr'],opt['wd'],opt['mom'],opt['lr_policy'],opt['max_ep'],len(e),e[-1],r['train_ep_top1'][-1],r['min_test_top1']])
 t=pd.DataFrame(rows,columns='space subgroup index job seed arch_id network blocks width depths widths MACs params lr wd momentum schedule epochs recorded_epochs error train_error min_error'.split())
 print(t.groupby('space').agg({'job':'size','seed':'nunique','arch_id':'nunique','epochs':'mean','error':'median','lr':'nunique'}).to_string())
 t.to_csv('data/nds.csv.gz',index=False)
nb()
nds()
