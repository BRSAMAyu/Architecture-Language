import re,html,collections,hashlib,pandas as pd,json,zipfile,duckdb
from pathlib import Path
R=Path('results');raw=Path('raw')
def sha(p):return hashlib.file_digest(open(p,'rb'),'sha256').hexdigest()
def clean(s):return ' '.join(re.sub(r'<[^>]+>','',html.unescape(s)).replace('|','/').split())
df=pd.read_csv('src/evidence.tsv',sep='|',dtype=str)
pages=[];rows=[]
for v in df.itertuples():
 p=Path('pdf')/(v.id+'.pdf');t=Path('txt')/(v.id+'.txt')
 s=t.read_text().replace('\0','')
 m=re.search(r'arXiv:(\d{4}\.\d{4,5}v\d+)',s[:4000])
 key=m[1] if m else v.id
 link='https://arxiv.org/abs/'+key if v.id!='ho-proceedings' else 'https://proceedings.neurips.cc/paper_files/paper/2024/file/6b066da6a23bc55f9b887e7298102884-Paper-Conference.pdf'
 assert key.startswith(v.id) or v.id in ['ho-proceedings','ho-v1','origin']
 rows.append([key,link,str(p),sha(p),sha(t)])
 for i,b in enumerate(s.split('\f'),1):
  if b.strip():pages.append((v.id,i,b))
df[['version','url','pdf','sha256','txt_sha256']]=rows
df.to_csv(R/'studies.csv',index=False)
print(df.version.to_list())
repo=[]
for p in sorted(raw.glob('*_tree.json')):
 j=json.loads(p.read_text());r=j['url'].split('/repos/')[1].split('/git')[0];a=raw/(p.name[:-10]+'.zip')
 z=zipfile.ZipFile(a);assert z.testzip() is None and j['sha'] in z.namelist()[0]
 repo.append([r,j['sha'],'https://github.com/'+r+'/tree/'+j['sha'],str(a),sha(a),len(z.namelist())])
pd.DataFrame(repo,columns=['repo','commit_sha','url','archive','sha256','entries']).to_csv(R/'repositories.csv',index=False)
search=(raw/'search.txt').read_text().strip();found=[]
for block in re.split(r'\n  (?=\[\d+\] \(score)',search)[1:]:
 m=re.match(r'\[(\d+)\] \(score (\d+)\) (.*?)\n      Authors: (.*?)\n      Year: (.*?)  Citations: (.*?)  Venue: (.*?)\n      Sources: (\S+)(.*?)\n      URL: (\S+)',block,re.S)
 assert m,block[:40]
 n,score,title,by,year,cit,venue,sources,keys,url=map(clean,m.groups())
 found.append([int(n),title,by,year,venue,int(cit),score,sources,url,keys])
assert len(found)==74
s=pd.DataFrame(found,columns='rank title authors year venue citations score sources url keys'.split());s.to_csv(R/'search.csv',index=False)
def md(p,header,lines):
 print('| '+' | '.join(header.split())+' |',file=p);print('|'+'---|'*len(header.split()),file=p)
 for l in lines:print('| '+' | '.join(map(str,l))+' |',file=p)
 print(file=p)
with open('文献索引.md','w') as p:
 print('# 研究证据与复用位置\n\n按用途编排。标题为短名。页码或表名以所存版本为准。曲线、对照、控制标明提取位置，其余条目用于机制筛选与限定结论。全文及版本哈希见 [studies.csv](results/studies.csv)。\n',file=p)
 md(p,'论文 原文 用途 定位 采用的结论或限制 本地表',[(f'[{v.label}]({v.url})',f'[PDF]({v.pdf})',v.role,v.where_in_paper,v.reuse,v.tables) for v in df.itertuples()])
 print('## 仓库快照\n',file=p)
 md(p,'仓库 固定版本 归档',[(f'[{k}]({u})',c,f'[zip]({a})') for k,c,u,a,_,_ in repo])
with open('allinone.md','w') as p:
 print('# 发现记录 · 与定量入选分开\n\n'+'  \n'.join(search.splitlines()[:2])+'\n',file=p)
 md(p,'# Title Date Venue Citations Score Sources',[(f'[{n}]({url})',title,year,venue,cit,score,src) for n,title,by,year,venue,cit,score,src,url,keys in found])
 print('## 补充检索与用户指定文献\n\n按编号去重，Ho 的发表版见文献索引。标题短名，纳入级别见[证据表](文献索引.md)。\n',file=p)
 md(p,'研究 角色',[(f'[{v.label}]({v.url})',v.role) for v in df.itertuples() if v.version.split('v')[0] not in search and v.id!='ho-proceedings'])
 print('## 渠道未返回的原因（原文）\n\n~~~text\n'+(raw/'search.err').read_text()+'~~~\n',file=p)
 print('## Overview\n\n1950–2026。algorithmic progress language models / architecture compute optimal scaling laws / controlled architecture scaling language model ablations。每源每词组上限 12，合并 74 条，包含跨学科误命中。DBLP、OpenAlex 和 OpenReview 零返回，Semantic Scholar 与 Crossref 部分失败。引用量是原接口快照，缺值可能显示为 0。\n',file=p)
 print('## Trends\n\n年份分布',s.year.value_counts().to_dict(),'。arXiv / arXiv.org 标签占 38 条，ICLR 和 NeurIPS 多次出现。样本从历史回归到混合架构与预算扫描均有覆盖。Ho 等与 Poli 等分别代表历史估计与机制实验。固定返回上限与缺年份使本表不能用来估计发表增速。\n',file=p)
 print('## Key themes\n\n* 历史归因和选择偏差 [1,18]。\n* 混合机制与条件容量 [2,3,5,11]。\n* 非纯文本领域的标度 [4,8,9]。\n* 数据制度与优化条件 [14,15,21,22]。\n* 跨尺度形状设计 [7,27,73]。\n\n## Keywords frequency\n\n按标题出现计数，合并单复数。\n',file=p)
 terms='scaling law model architecture compute language transformer network algorithm training optimal'.split()
 md(p,'Keyword Count',sorted([(t,sum(s.title.str.contains(r'\b'+t+r's?\b',case=False))) for t in terms],key=lambda v:-v[1])[:5])
 print('## Most cited by accepted paper\n\n使用非空的正式出版 venue 字段作代理，接收状态未逐条独立复审。\n',file=p)
 q=s[(s.venue!='')&~s.venue.str.contains('arXiv|SSRN|preprint',case=False)].nlargest(5,'citations')
 md(p,'Rank Title Year Citations',[(i,v.title,v.year,v.citations) for i,v in enumerate(q.itertuples(),1)])
 print('## Most cited by first author\n',file=p)
 z=s.assign(first=s.authors.str.split(',').str[0].str.rstrip('.')).groupby('first').citations.agg(['size','sum']).nlargest(5,'sum')
 md(p,'Rank Author Papers-in-set Total-citations',[(i,k,*v) for i,(k,v) in enumerate(z.iterrows(),1)])
 print('## Recommendations for reading\n\n1. [1] 历史总进步的上限和限制。\n2. [2] 控制混合比例后如何改拓扑。\n3. [3] 把稀疏容量与活动成本拆开。\n4. [7] 检验经典递归的结论能否迁移。\n5. [11] 检查重复访问在不同稀疏度下的收益。',file=p)
c=duckdb.connect('design.duckdb')
t=pd.DataFrame(pages,columns=['study','page','body']);c.execute('create or replace table pages as select * from t')
files=[]
for f in sorted(R.glob('*'))+[Path('../Unified-Study/results')/(k+'.csv') for k in ['three_gates','head_blocks','e14_control','e35_scores']]:
 if f.suffix not in ('.csv','.parquet'):continue
 name=('prior_' if f.parent!=R else '')+f.stem
 typ='read_parquet(?)' if f.suffix=='.parquet' else "read_csv(?,header=true,sample_size=-1,auto_detect=true,types={'"+('study' if name in ['effects','external'] else 'id')+"':'VARCHAR'})" if name in ['effects','external','studies'] else 'read_csv(?,header=true,sample_size=-1,auto_detect=true)'
 c.execute(f'create or replace table "{name}" as select * from '+typ,[str(f)])
 files.append([name,str(f),sha(f),c.execute(f'select count(*) from "{name}"').fetchone()[0]])
t=pd.DataFrame(files,columns='name source sha256 rows'.split());c.execute('create or replace table inventory as select * from t')
c.execute("create or replace view supported_effects as select * from effects where estimator in ('first_recorded','log_interp')")
print(c.sql('select count(*) from pages'),c.sql('select count(*) from supported_effects'))
assert c.execute('select count(*) from effects e anti join studies s on s.id=e.study').fetchone()[0]==0
assert not set(' '.join(df.tables).split())-set(t.name)-{'-'}
c.close()
