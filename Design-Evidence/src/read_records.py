"""Static decoding of literal metadata. Represent every callable/class as inert tuples; never import or execute serialized globals."""
import pickletools,zipfile
def decode(b):
 s=[];memo=[];marks=[]
 def popmark():
  i=marks.pop();t=s[i:];del s[i:];return t
 for op,v,j in pickletools.genops(b):
  k=op.name
  if k in ['PROTO','FRAME']:continue
  if k=='STOP':assert len(s)==1;return s.pop()
  if k=='MARK':marks.append(len(s))
  elif k=='MEMOIZE':memo.append(s[-1])
  elif k in ['BINGET','LONG_BINGET']:s.append(memo[v])
  elif k in ('EMPTY_LIST','EMPTY_TUPLE','EMPTY_DICT','NONE','NEWTRUE','NEWFALSE'):s.append(dict(EMPTY_LIST=[],EMPTY_DICT={},EMPTY_TUPLE=(),NONE=None,NEWTRUE=True,NEWFALSE=False)[k])
  elif k in ('SHORT_BINUNICODE','BINUNICODE','BININT','BININT1','BININT2','LONG1','BINFLOAT','SHORT_BINBYTES','BINBYTES'):s.append(v)
  elif k=='SETITEMS':
   a=popmark();s[-1].update(zip(a[::2],a[1::2]))
  elif k=='SETITEM':b=s.pop();s[-2][s[-1]]=b;s.pop()
  elif k=='APPEND':v=s.pop();s[-1].append(v)
  elif k=='APPENDS':a=popmark();s[-1].extend(a)
  elif k=='TUPLE':s.append(tuple(popmark()))
  elif k in ('TUPLE1','TUPLE2','TUPLE3'):
   n=int(k[-1]);a=tuple(s[-n:]);del s[-n:];s.append(a)
  elif k=='STACK_GLOBAL':s[-2:]=[tuple(s[-2:])]
  elif k in ('REDUCE','NEWOBJ'):s[-2:]=[dict(symbol=s[-2],args=s[-1])]
  elif k=='BUILD':v=s.pop();s[-1]['state']=v
  else:raise ValueError(k)
 raise ValueError('truncated')
if __name__=='__main__':
 z=zipfile.ZipFile('raw/xlstm_scaling_laws.zip')
 for f in z.namelist():
  if '/data/isoflop' not in f or not f.endswith('.pkl'):continue
  d=decode(z.read(f));r=next(iter(d.values()))[0]['state']
  print(f.split('/')[-1],sum(len(t) for t in d.values()))
  if 'llama_ctx2048' in f:
   print(r.keys());print(list(r['summary'].keys())[:48]);print(list(r['config'].keys())[:25]);print(list(r['logs'].keys())[:15])
