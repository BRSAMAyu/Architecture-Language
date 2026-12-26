import re,pandas as pd,html,collections
from pathlib import Path
s=Path('data/search.log').read_text()
r=re.findall(r'  \[(\d+)\] \(score (\d+)\) ([\s\S]*?)\n      Authors: (.*)\n      Year: (.*?)  Citations: (.*?)  Venue: (.*)\n      Sources: (.*)\n      URL: (.*)',s)
d=pd.DataFrame(r,columns=['id','score','title','authors','year','citations','venue','source','url'])
assert len(d)==419
d.title=d.title.map(lambda t:html.unescape(t).replace('\n',' ').replace('|',' / ').replace('<','&lt;').replace('>','&gt;'))
d.citations=d.citations.astype(int)
d['first']=d.authors.str.split(',').str[0]
d.to_csv('data/search.csv',index=False)
out=['# 补充检索的全部返回记录','按检索服务排序。原始错误与每条作者、标识见 [search.log](data/search.log)。DBLP 返回无法解析，OpenAlex 有请求拒绝、限流与连接异常，Semantic Scholar 限流，OpenReview 缺客户端。四个零计数均不代表没有相关文献。','arXiv 240，Crossref 240，DBLP 0，OpenAlex 0，OpenReview 0，Semantic Scholar 0。合并 61 条，余 419 条。','','| 排名 | 标题 | 年 | 来源刊物 | 引用 | 相关分 | 索引 |','|---|---|---|---|---|---|---|']
for a in d.itertuples():out.append(f'| [{a.id}]({a.url}) | {a.title} | {a.year} | {a.venue} | {a.citations} | {a.score} | {a.source.split()[0]} |')
out+=['','## 研究者补充','[LCDB](https://github.com/fmohr/lcdb)、[OLMo ladder](https://github.com/allenai/OLMo-ladder)、[Ho 等语言模型进步研究](https://arxiv.org/abs/2403.05812) 另做来源核对。','## 概览','1950–2026。检索 machine learning algorithmic efficiency、scaling laws compute optimal architectures、benchmark learning curves。包含其他行业的同名研究，不能将 419 条作为实验证据。','## 趋势','在限量检索结果中，最常见年份为 '+str(d.year.value_counts().head(4).to_dict())+'，记录来源以 '+str(d.venue.value_counts().head(2).to_dict())+' 为主。未据此推断发表趋势。主题从固定规模下的误差扩展到预算分配、训练时长和架构迁移。','## 主要主题','- 计算与容量分配涉及第 4、10、11 项。','- 模型结构涉及第 3、7、16 项。','- 训练日程涉及第 15、25、33 项。','- 学习曲线涉及第 26、37、74 项。','## 标题技术短语出现次数','| 短语 | 命中标题 |','|---|---|']
for k,v in sorted([(k,int(d.title.str.contains(k,case=False,regex=False).sum())) for k in ['scaling law','learning curve','machine learning','language model','benchmark','compute-optimal','efficiency','neural network','transformer','architecture']],key=lambda kv:-kv[1])[:5]:out.append(f'| {k} | {v} |')
out+=['## 期刊与会议论文引用','以返回的非空且非 arXiv 刊名作近似，未独立确认录用。引用数缺失时检索器也可能输出 0。','', '| 排名 | 标题 | 年 | 引用 |','|---|---|---|---|']
for i,a in enumerate(d[~d.venue.isin(['','arXiv'])].nlargest(5,'citations').itertuples(),1):out.append(f'| {i} | {a.title} | {a.year} | {a.citations} |')
out+=['## 按首位作者累计引用','作者截断和同名会带来误差。','', '| 排名 | 作者 | 条目 | 引用 |','|---|---|---|---|']
for i,(a,t) in enumerate(d[d['first']!=''].groupby('first').citations.agg(['size','sum']).nlargest(5,'sum').iterrows(),1):out.append(f'| {i} | {a} | {t["size"]} | {t["sum"]} |')
out+=['## 推荐阅读顺序','1. 第 10 项，先看训练选择如何影响标度估计。','2. 第 33 项，检查固定训练时长假设。','3. 第 7 项，理解模型混合机制和数据分布的关系。','4. 第 3 项，理解稀疏结构中总参数与激活计算的区别。']
Path('检索全表.md').write_text('\n'.join(out))
