import gzip,re,html,pandas as pd
from pathlib import Path
from urllib.parse import urljoin
def clean(s):return ' '.join(html.unescape(re.sub('<[^>]*>','',s)).split())
def get(reg,s):
 a=re.search(reg,s,re.S|re.I);return clean(a[1]) if a else ''
rows=[]
for f in sorted(Path('raw').glob('nips*')):
 for link,title,authors in re.findall(r'<a title="paper title" href="([^"]+)">(.*?)</a>\s*<span class="paper-authors">(.*?)</span>',f.read_text(),re.S):
  rows.append(['NeurIPS',f.name[4:8],clean(title),clean(authors),'https://proceedings.neurips.cc'+link])
for f in sorted(Path('raw').glob('icml*')):
 for item in f.read_text().split('<div class="paper">')[1:]:
  rows.append(['ICML',f.name[4:],get(r'class="title">(.*?)</p>',item),get('class="authors">(.*?)</span>',item),get('href="([^"]+)"[^>]*>abs',item)])
for f in sorted(Path('raw').glob('jmlr[0-9]*')):
 for item in re.split('(?i)<dt>',f.read_text(errors='replace'))[1:]:
  title=get('(.*?)<dd>',item)
  link=get(r"""href=['"]?([^'" >]+\.html)['"]?[^>]*>\[?abs""",item)
  if not title:continue
  date=get(r'((?:19|20)\d\d)\s*\.?\s*<br',item)
  rows.append(['JMLR',date,title,get('<i>(.*?)</[ib]>',item),urljoin('https://www.jmlr.org/papers/v'+f.name[4:]+'/',link) if link else ''])
for s in gzip.open('raw/acl.bib.gz','rt').read().split('\n@')[1:]:
 if not s.startswith(('article{','inproceedings{')):continue
 def value(name):return get(r'\n\s*'+name+r'\s*=\s*"(.*?)"\s*,?\n',s)
 title=value('title').replace('{','').replace('}','')
 if not title or title.lower() in ['front matter','preface','back matter','table of contents']:continue
 rows.append(['ACL Anthology',value('year'),title,value('author'),value('url')])
d=pd.DataFrame(rows,columns='collection year title authors url'.split()).replace('',pd.NA)
d.year=pd.to_numeric(d.year,errors='coerce').astype('Int64')
print(d.groupby('collection').agg(rows=('title','size'),titles=('title','count'),dates=('year','count'),authors=('authors','count'),links=('url','count'),first=('year','min'),last=('year','max')))
print(d.groupby(['collection','year']).size().to_string()[-950:])
d=d[~d.url.duplicated()|d.url.isna()].copy()
d['screen']=d.title.str.contains(r'(?i)scaling laws?|algorithmic (?:progress|efficiency)|compute[- ](?:efficient|optimal|budget|matched)|training (?:efficiency|compute)|learning curves?|neural architecture (?:search|benchmark)|efficiency of (?:neural|deep|language)|sample efficiency',na=False)
print(len(d),d.screen.sum());print(d.groupby('collection').size())
d.to_csv('data/bibliography.csv.gz',index=False)
d[d.screen].to_csv('data/candidates.csv',index=False)
