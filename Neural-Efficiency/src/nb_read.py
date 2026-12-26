from pathlib import Path
import base64,hashlib,json,struct
import numpy as np
from google.protobuf import descriptor_pool,descriptor_pb2,message_factory
root=Path('data/nb101')
source=root/'nasbench_full.tfrecord'
with source.open('rb') as f:
 assert hashlib.file_digest(f,'sha256').hexdigest()=='3d64db8180fb1b0207212f9032205064312b6907a3bbc81eabea10db2f5c7e9c'
pool=descriptor_pool.DescriptorPool()
pool.Add(descriptor_pb2.FileDescriptorSet.FromString((root/'metrics.desc').read_bytes()).file[0])
cls=message_factory.GetMessageClass(pool.FindMessageTypeByName('nasbench.ModelMetrics'))
ind={}; epochs=[4,12,36,108]; n=423624
keys=np.empty((n,),dtype='S32'); graphs=np.zeros((n,),dtype='S49'); ops=np.zeros((n,),dtype='S108')
P=np.zeros(n,dtype='i8'); rep=np.zeros((n,4),dtype='u1')
score=np.full((n,4,3,3,3),np.nan,'f4')
with source.open('rb') as f:
 while h:=f.read(12):
  length=struct.unpack('<Q',h[:8])[0]
  key,e,graph,op,enc=json.loads(f.read(length)); assert len(f.read(4))==4
  metric=cls.FromString(base64.b64decode(enc))
  b=epochs.index(e)
  if key not in ind:
   i=ind[key]=len(ind)
   keys[i],graphs[i],ops[i],P[i]=key,graph,op,metric.trainable_parameters
   if i%50000==0: print(i,f.tell(),flush=True)
  else:
   i=ind[key];assert P[i]==metric.trainable_parameters and graphs[i]==graph.encode() and ops[i]==op.encode()
  r=rep[i,b]
  assert len(metric.evaluation_data)==3
  for j,m in enumerate(metric.evaluation_data):
   assert m.current_epoch==e*j/2,(i,m.current_epoch,e)
   score[i,b,r,j]=(m.train_accuracy,m.validation_accuracy,m.test_accuracy)
  rep[i,b]+=1
print(len(ind),np.unique(rep,return_counts=True),np.isfinite(score).all(),rep.sum())
assert len(ind)==n
np.savez(root/'full.npz',keys=keys,graphs=graphs,ops=ops,P=P,rep=rep,score=score,epochs=epochs)
