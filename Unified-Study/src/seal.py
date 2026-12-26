from pathlib import Path
import hashlib,re,duckdb
root=Path('.')
for f in ['README.md','数据库与复核.md']:
 s=Path(f).read_text()
 for link in re.findall(r'\]\(([^)]+)\)',s):
  if not link.startswith('https://'):assert Path(link).exists(),link
d=duckdb.connect('study.duckdb',read_only=True)
for q in Path('数据库与复核.md').read_text().split('```sql')[1].split('```')[0].split(';'):
 if q.strip():print(len(d.execute(q).fetchall()))
print(d.execute('select * from analysis.targets order by start').df().shape)
d.close()
paths=[]
for f in sorted(root.rglob('*')):
 if not f.is_file() or f.name.startswith('.') or '__pycache__' in f.parts or f.name in ['SHA256SUMS','build.previous'] or f.suffix=='.log':continue
 if 'blobs' in f.parts or ('data' in f.parts and len(f.parts)>2 and re.fullmatch('e[0-9]+',f.parts[1]) and f.name!='checksums.json'):continue
 with f.open('rb') as z:paths.append(hashlib.file_digest(z,'sha256').hexdigest()+'  '+str(f))
Path('SHA256SUMS').write_text('\n'.join(paths)+'\n')
print(len(paths))
