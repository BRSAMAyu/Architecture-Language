"""Only run uncommitted tasks after a stopped pool. No change to seed, code or committed records."""
import sys,importlib
from pathlib import Path
k=int(sys.argv[1]);assert k in (29,30)
s=importlib.import_module('pairs'+str(k))
s.t.set_num_threads(1);s.t.set_num_interop_threads(1);s.t.use_deterministic_algorithms(True)
for f in s.kinds:
 for h in [32,64]:
  for a,b in s.pairs:
   for lr in [0,.001,.003]:
    for i in range(2 if lr and k==30 else 4):
     seed=((7300 if lr else 8300) if k==29 else (10300 if lr else 9300))+i
     q=(f,h,a,b,seed,lr)
     if (s.out/('_'.join(map(str,q))+'.npz')).exists():continue
     print(q,flush=True);s.run(q)
