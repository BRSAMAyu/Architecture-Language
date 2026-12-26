import duckdb, pathlib, numpy as np,re,subprocess
from pathlib import Path
c=duckdb.connect('design.duckdb',read_only=True)
def one(s):return c.execute(s).fetchone()[0]
for k,v in dict(studies=34,repositories=8,search=74,pages=1082,C4=9810,all_curves=243839,effects=255,supported_effects=246,task_nll=1606,matched_operator=21,ho_endpoints=280,crosswalk=347).items():
 assert one(f'select count(*) from "{k}"')==v,k
for q,v in [("select count(*) from C4 a anti join curve_index b on a.sha=b.sha",0),("select count(distinct sha) from c4",51),("select count(distinct run) from xlstm where complete and main",620),("select count(*) from effects where abs(Fref/Fcand-gain)>1e-8 or gain<=0",0),("select avg(ape) from composition where method='compose' and test='combine'",.882458),("select avg(ape) from transfer where B>2.9e18 and metric='val_loss'",.890883),("select avg(ape) from transfer where metric='answer_nll'",11.101942),("select count(*) from matched_operator where improve_pct>0",21)]:
 assert np.isclose(one(q),v,atol=1e-5),q
for f in Path('.').glob('*.md'):
 for link in re.findall(r'\]\(([^\n)]+)\)',f.read_text()):
  if link.startswith(('https:','http:','#')):continue
  assert Path(link.split('#')[0]).exists(),(f,link)
print('Verified counts, identities, model contrasts, transfer errors and local Markdown links')
