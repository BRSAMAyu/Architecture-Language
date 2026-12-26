from pathlib import Path
import base64,json,subprocess,csv,re
def rows(path):return list(csv.DictReader(open(path,encoding='utf8')))
body=subprocess.check_output(['pandoc','-f','markdown','-t','html5','--wrap=none','--mathml','report.md']).decode()
assert body.count('<math ')==4 and body.count('<table')==15
def src(m):
 p=Path(m[1]);return 'src="data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()+'"'
body=re.sub('src="(figures/[^"]+)"',src,body)
body=body.replace('href="data/catalog.csv"','href="#catalog"')
toc=''.join('<a href="#'+x+'">'+t+'</a>' for x,t in re.findall('<h2 id="([^"]+)">([^<]+)</h2>',body))
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>架构、计算与泛化 · 实证比较</title><style>
:root{--ink:#182e44;--teal:#007568}*{box-sizing:border-box}body{margin:0;font:16px/1.8 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;color:var(--ink);background:#f5f7f8}nav{position:sticky;top:0;z-index:1;background:#172e45;padding:12px 4vw;display:flex;align-items:center;gap:24px;overflow:auto;white-space:nowrap}nav a{color:white;font-size:14px;text-decoration:none}nav b{color:#9ee4d7}main{background:white;max-width:1160px;margin:0 auto;padding:3vw 5vw 9vw}h1,h2,h3{line-height:1.4;letter-spacing:-.01em}h1{font-size:clamp(25px,3.1vw,38px)}h2,section{scroll-margin:76px}h2{border-top:2px solid #c3dad9;padding-top:24px;margin-top:48px}h3{color:var(--teal);margin-top:32px}a{color:#006b70;text-underline-offset:4px}li{margin:.55em 0}img{width:100%}figure{margin:1rem 0}figcaption,small{color:#596d7c;font-size:14px}figcaption{text-align:center}math{overflow-x:auto;padding:12px 0}table{border-collapse:collapse;font-size:14px;width:100%;font-variant-numeric:tabular-nums}th,td{padding:9px 12px;text-align:left;vertical-align:top;border-bottom:1px solid #dfe7e9}th{background:#e5f3ef;color:#15544e}tr:nth-child(even){background:#f7fafa}.scroll{overflow:auto;margin:1em 0}section{padding:20px;background:#f3f8f7;border-top:4px solid var(--teal);margin:32px 0}section h2{border:0;margin:0;padding:0}input,select,button{background:white;border:1px solid #bfd5d3;color:var(--ink);padding:8px;margin:4px 6px 4px 0;border-radius:4px;font:inherit;font-size:14px}button{cursor:pointer}#grid td{white-space:nowrap}#grid td:last-child{white-space:normal;min-width:300px}#grid th{position:sticky;top:0}#grid{max-height:68vh}#out td{white-space:nowrap}details a{display:block}
@media(max-width:680px){main{padding:20px}table{min-width:565px}section{padding:12px}h2{font-size:21px}}@media print{nav,section,details{display:none}main{padding:0}tr,img{break-inside:avoid}}
</style><nav><b>模型实证比较</b><a href="#top">报告</a><a href="#cost">算力比较</a><a href="#catalog">检索论文数据</a></nav><main id="top">'''
body=body.replace('<table','<div class="scroll"><table').replace('</table>','</table></div>')
body=body.replace('</h1>','</h1><details><summary>章节目录</summary>'+toc+'</details>')
tool='''<section id="cost"><h2>切换比较条件</h2><p>Books3 · 训练成本以 10¹⁹ FLOPs 计。成本比大于 1 表示该方法比所选参照省算力。</p>
<label>上下文 <select id="context">''' + ''.join('<option value="'+str(x)+'">'+str(x)+'K</option>' for x in [32,16,8,4,2,1])+'''</select></label>
<label>目标 PPL <select id="target"><option>10</option><option>11</option><option>12</option></select></label>
<label>成本口径 <select id="how"><option value="obs">已报告规模</option><option value="log">对数插值</option><option value="linear">普通线性插值</option><option value="pchip">单调三次插值</option></select></label>
<label>参照 <select id="ref"><option value="best">两种 TF 取优</option><option value="tf">从头 TF</option></select></label>
<div class="scroll" id="out"></div><small>TF-ft 多用约 20% token，仅 4K 以上提供。空缺表示无覆盖，不做外推。已报告规模仍为从论文图中读取的近似值。</small></section>'''
body=body.replace('<p><strong>先固定数据规模',tool+'<p><strong>先固定数据规模')
assert 'id="cost"' in body
page+=body+'''<section id="catalog"><h2>论文数据检索</h2><p>先选比较组，再核对任务、指标方向与单位。箭头指向较优值。条件栏保留英文缩写，空白表示本表未记录。</p>
<input type="search" id="term" placeholder="模型、数据集、年份或论文编号" size="30"><select aria-label="比较组" id="group"><option value="">全部比较组</option></select>
<select aria-label="证据" id="grade"><option value="">全部证据</option><option value="training">训练总量</option><option value="matched">匹配计算</option><option value="forward">前向计算</option><option value="interaction">环境交互</option><option value="protocol">协议或规模</option><option value="context">历史背景</option></select>
<button id="reset">重置</button><br><button id="prev">上一页</button><button id="next">下一页</button><small id="status"></small><div id="grid" class="scroll"></div></section></main><script>'''
for nam,f in [('data','data/catalog'),('cost','analysis/iso_quality'),('obs','analysis/observed_costs')]:
 page+='const '+nam+'='+json.dumps(rows(f+'.csv'),ensure_ascii=False).replace('<','\\u003c')+';\n'
page+=Path('reader.js').read_text()+'</script></html>'
Path('index.html').write_text(page)
