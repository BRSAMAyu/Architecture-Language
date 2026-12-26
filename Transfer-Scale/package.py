from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
p=Path('transfer-scale.zip')
with ZipFile(p,'w',compression=ZIP_DEFLATED) as z:
 for f in sorted(Path('.').rglob('*')):
  if f.is_file() and f.parts[0] not in ('raw','__pycache__','.venv','logs') and f.name not in ('index.sqlite',p.name,'.DS_Store'):
   z.write(f,'Transfer-Scale/'+str(f))
with ZipFile(p) as z:
 assert z.testzip() is None
 print(p.stat().st_size,len(z.namelist()))
