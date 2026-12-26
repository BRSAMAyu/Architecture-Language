"""Generate a compact reader from the immutable numeric ledgers."""
from pathlib import Path
import duckdb
d=duckdb.connect('scaling.duckdb',read_only=True)
def rows(sql):return d.execute(sql).fetchall()
def safe(x):
 if x is None:return '—'
 if isinstance(x,float):return f'{x:.5g}'
 return str(x).replace('|','/').replace('\n',' ')
def tbl(headers,data):
 print('| '+' | '.join(headers)+' |',file=f);print('|'+'---|'*len(headers),file=f)
 for r in data:print('| '+' | '.join(map(safe,r))+' |',file=f)
 print(file=f)
with open('对照索引.md','w') as f:
 print('# 自动生成的扩展效率对照\n\n每个协议独立。G 从宽到严取共同损失区间内部 10% 和 90% 位置，κ 范围跨三个裁剪比例和两种插值，不是置信区间。方向指同预算扩展时的相对剩余损失收缩率。不同组的预算区间不同。E 临界值仅列出会在协议内产生方向反转的值。主文的固定参照预算分解另见 [attribution](results/attribution.csv)。\n',file=f)
 for key,mode,paper,ledger,unit,n,ref in rows('select panel,mode,paper,ledger,unit,sum(n),ref from groups group by all order by panel'):
  print(f'## {key}\n\n来源 {paper}，{mode}，{ledger}，{unit}。原记录 {n} 个，参照 {ref}。\n',file=f)
  data=rows("select arm,lo,hi,delta_lo,delta_hi,case sign when 'higher' then '更快' when 'lower' then '更慢' when 'equal' then '相同' else '依赖下界' end,E_switch,gain0,gain1,kmin,kmax from comparison where panel=? order by arm".replace('panel=?',"panel='"+key.replace("'","''")+"'"))
  if data:tbl('候选 C低 C高 起点损失优势 终点损失优势 收缩率 E临界 G宽 G严 κ低 κ高'.split(),data)
  else:print('单族参考，无配对。\n',file=f)
  notes=d.execute('select arm,reason from issues where panel=?',[key]).fetchall()
  if notes:tbl(['未纳入','原因'],notes)
with open('证据索引.md','w') as f:
 print('# 可复核主张与使用边界\n\n研究定位与证据用途分开，论文结论和我们的重算以“取数或计算”列区分。[完整文档目录](results/library.csv) · [全部数据库关系](results/relations.csv)\n',file=f)
 data=[]
 for i,q,source,loc,calc,use,limit,artifact,url in rows('select id,question,source,locator,calculation,use,"limit",artifact,url from evidence order by id,url'):
  name=f'[{source}]({url})' if url else source
  data.append((i,q,name,loc,calc,use,limit,f'[{artifact}](results/{artifact}.csv)'))
 tbl('编号 问题 来源 定位 取数或计算 用途 边界 结果'.split(),data)
 print('## 待核对条目\n\n候选页仅为词项命中，可能讨论推理或引用其他研究。已关联条目不表示论文其余部分已处理。\n',file=f)
 tbl('研究号 首行或短名 候选页数 已有状态'.split(),rows('select paper,left(label_or_first_line,85),candidate_pages,source_status from pending order by candidate_pages desc,path'))
