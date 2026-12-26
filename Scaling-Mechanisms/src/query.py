"""Read-only interface to the local review. Relative database paths keep copies portable."""
from pathlib import Path
import argparse,duckdb
p=argparse.ArgumentParser();p.add_argument('what',choices=['find','source','compare','why','gaps','cost'])
p.add_argument('key',nargs='?',default='');p.add_argument('--limit',type=int,default=25)
p.add_argument('--arm');p.add_argument('--target',type=float);v=p.parse_args()
d=duckdb.connect(str(Path(__file__).resolve().parents[1]/'scaling.duckdb'),read_only=True)
if not 1<=v.limit<=1000:p.error('limit 1..1000')
key=v.key;args=[key]
if v.what=='find':
 if d.execute('select count(*) from pages').fetchone()[0]==0:p.error('only the portable catalog is present, use source')
 sql="""select paper,path,page,regexp_replace(substr(content,greatest(1,instr(lower(content),lower(?))-55),155),'[[:space:]]+',' ','g') snippet from pages join library using(sha256) where contains(lower(content),lower(?)) order by path,page""";args=[key,key]
elif v.what=='source':
 sql="select paper,path,url,source_status,pages from library where contains(lower(concat_ws(' ',paper,path,label_or_first_line)),lower(?)) order by path"
elif v.what=='compare':
 sql="select panel,ref,arm,ledger,lo,hi,delta_lo,delta_hi,sign,E_switch,gain0,gain1,kmin,kmax from comparison where contains(lower(panel||' '||arm),lower(?)) order by panel,arm"
elif v.what=='why':
 sql="""select id,question,source,locator,calculation,use,"limit",artifact from claims where contains(lower(concat_ws(' ',question,source,calculation,use,artifact)),lower(?)) order by id"""
elif v.what=='gaps':
 sql="select paper,path,candidate_pages from pending where contains(lower(path), lower(?)) order by candidate_pages desc,path"
else:
 if not v.arm or not v.target:p.error('cost requires panel --arm name --target loss')
 import numpy as np
 g=d.execute('select ref,arm,F,loss,ledger from frontiers where panel=? order by F',[key]).df()
 if g.empty or v.arm not in set(g.arm):p.error('unknown panel or arm')
 def cost(arm):
  r=g[g.arm==arm]
  if len(r)<3 or not r.loss.min()<=v.target<=r.loss.max():p.error('outside shared support or fewer than 3 points')
  return np.exp(np.interp(v.target,r.loss.values[::-1],np.log(r.F.values[::-1])))
 ref=g.ref.iloc[0];a,b=cost(v.arm),cost(ref)
 print(dict(ledger=g.ledger.iloc[0],panel=key,ref=ref,arm=v.arm,target=v.target,reference_F=float(b),candidate_F=float(a),gain=float(b/a),saving=float(1-a/b)))
 raise SystemExit
print(d.execute(sql+' limit ?',args+[v.limit]).df().to_string(index=False))
