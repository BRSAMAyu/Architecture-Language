"""Exercise a fresh checkout without raw files, and a new protocol. No production tables modified."""
from pathlib import Path
import subprocess,tempfile,shutil,sys,os,duckdb,json
here=Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as tmp:
 a=Path(tmp)/'Scaling-Mechanisms';a.mkdir()
 for k in ('src','results','inputs'):shutil.copytree(here/k,a/k)
 for k in ('pipeline.json','run.py'):shutil.copy2(here/k,a/k)
 for k in ('Design-Evidence','Transfer-Scale','Unified-Study','Neural-Efficiency'):(a.parent/k).symlink_to(here.parent/k,target_is_directory=True)
 def run():
  q=subprocess.run([sys.executable,'run.py','--verify'],cwd=a,capture_output=True,text=True);print(q.stdout)
  if q.returncode:raise RuntimeError(q.stderr)
  return q.stdout
 run()
 (a/'inputs/test.csv').write_text('panel,paper,unit,ledger,mode,ref,arm,F,loss,key\n'+''.join(f'test,fixture,nat,mock,schedule,B,{m},{j*price},{3-i},r{i}\n' for m,price in [('B',2),('A',1)] for i,j in enumerate([1,2,4])))
 report=run();assert 'CACHED utility' in report and 'RUN measure' in report
 with duckdb.connect(str(a/'scaling.duckdb'),read_only=True) as c:
  v=c.execute("select gain0,gain1,kappa from comparison where panel='test'").fetchone()
  assert max(abs(v[0]-2),abs(v[1]-2),abs(v[2]))<1e-8
 assert 'RUN ' not in run()
 print('PASS: table-only checkout, new panel, no-op reuse')
