from pathlib import Path
import hashlib,duckdb,pandas as pd,subprocess,re
R=Path('results'); root=Path('..')
def digest(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
d=duckdb.connect('../Unified-Study/study.duckdb',read_only=True)
tags={h:(t,key,s) for h,t,key,s in d.execute("select sha256,title,arxiv_id,extraction_status from atg.pdf_corpus_catalog").fetchall()}
old=set(r[0] for r in d.execute('select distinct sha256 from frontier.pages').fetchall())
de=pd.read_csv('../Design-Evidence/results/studies.csv').set_index('sha256')
files=[];pages=[];summary=[];seen=set()
for p in sorted(root.rglob('*.pdf')):
 if p.is_symlink() or not p.is_file(): continue
 path=str(p.relative_to(root));h=digest(p)
 skip='excluded_retrieval' if '/rejected/' in path else 'asset' if '/figures/' in path or '/results/' in path or path.startswith('Design-Evidence/raw/') else ''
 files.append([path,h,p.stat().st_size,skip or 'document'])
 if skip or h in seen:continue
 seen.add(h);title,id,status=tags.get(h,('','','index_only'));url=''
 if h in de.index:
  meta=de.loc[h];title,url,status=meta.label,meta.url,meta.role
 if 'sealed_pdfs/' in path:
  summary.append([h,path,'','','sealed index only','sealed',0,'not indexed']);continue
 if path=='Training-History/raw/adaline.pdf':
  subprocess.run(['python','src/ocr.py'],check=True)
  xs=[(n,Path(f'cache/adaline-{n}.txt').read_text()) for n in range(1,10)];origin='OCR uncorrected'
 elif h in old:
  xs=d.execute('select page,content from frontier.pages where sha256=? order by page',[h]).fetchall();origin='study.frontier.pages'
 elif h in de.index:
  txt=root/'Design-Evidence/txt'/(de.loc[h].id+'.txt')
  assert digest(txt)==de.loc[h].txt_sha256
  xs=enumerate(txt.read_text().split('\f'),1);origin=str(txt)
 else:
  txt=Path('cache')/(h+'.txt')
  if not txt.exists():txt.write_bytes(subprocess.check_output(['pdftotext','-layout',str(p),'-']))
  xs=enumerate(txt.read_text(errors='replace').split('\f'),1);origin='pdftotext'
 xs=[(n,b.replace(chr(0),'')) for n,b in xs if b and b.strip()];first=' '.join(xs[0][1].split()) if xs else ''
 key=re.search(r'arXiv:\s*(\d{4}\.\d{4,5}(?:v\d+)?)',first[:2200],re.I)
 if key:id=key[1]
 elif re.fullmatch(r'\d{4}\.\d{4,5}',p.stem):id=p.stem
 if not url and id and re.fullmatch(r'\d{4}\.\d{4,5}(?:v\d+)?',str(id)):url='https://arxiv.org/abs/'+id
 if not title:title=first[:115]
 if 'ho-proceedings' in path:id='2403.05812-proceedings'
 summary.append([h,path,id,url,title,status,len(xs),origin])
 for n,b in xs:pages.append([h,n,b])
d.close()
pd.DataFrame(files,columns='path sha256 bytes role'.split()).to_csv(R/'pdf_files.csv',index=False)
pd.DataFrame(summary,columns='sha256 path paper url label_or_first_line source_status pages text_source'.split()).to_csv(R/'library.csv',index=False)
pd.DataFrame(pages,columns=['sha256','page','content']).to_parquet('cache/pages.parquet')
print(len(files),len(summary),len(pages))
