from pathlib import Path
import hashlib
files=[p for pat in ('*.md','requirements.txt','design.duckdb','raw/*.*','results/*','src/*','pdf/*','txt/*') for p in Path('.').glob(pat) if p.is_file()]
with open('SHA256SUMS','w') as out:
 for f in sorted(set(files)):
  with f.open('rb') as stream:out.write(hashlib.file_digest(stream,'sha256').hexdigest()+'  '+str(f)+'\n')
