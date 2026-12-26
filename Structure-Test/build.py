from pathlib import Path
import csv,re,subprocess,json,base64
def read(x):return list(csv.DictReader(open('results/'+x+'.csv')))
body=subprocess.check_output(['pandoc','--mathml','-f','markdown','-t','html5','--wrap=none','report.md']).decode()
assert body.count('<math ')==7
def src(m):return 'src="data:image/png;base64,'+base64.b64encode(Path(m[1]).read_bytes()).decode()+'"'
body=re.sub('src="(figures/[^"]+)"',src,body)
body=body.replace('<table','<div class="scroll"><table').replace('</table>','</table></div>')
body=re.sub('<colgroup>.*?</colgroup>','',body,flags=re.S)
links=''.join('<a href="#'+k+'">'+t+'</a>' for k,t in re.findall('<h2 id="([^"]+)">([^<]+)</h2>',body))
body=body.replace('</h1>','</h1><details><summary>章节目录</summary>'+links+'</details>')
def select(id,label,items,i):
 return f'<label>{label} <select id="{id}">'+''.join('<option '+('selected ' if j==i else '')+f'value="{z}">{z}</option>' for j,z in enumerate(items))+'</select></label>'
cost='''<section id="cost"><h2>相同算力下，多少次尝试能找到达标模型？</h2><p>单次训练量按 FLOPs 计，损失越低越好。改变候选数观察同一架构族的成功率。</p>'''+select('costIn','单次训练量',['1e18','3e18','1e19','3e19','1e20'],2)+select('tries','候选数',[1,2,4,8,16,32,48],2)+select('target','目标损失',[2.75,2.8,2.9,3,3.04,3.1,3.2,3.3,3.4,3.5],5)+'''<div id="output" class="scroll"></div></section>'''
body=body.replace('<p><strong>离散预算',cost+'<p><strong>离散预算')
names=['Qwen3.5 · 8K','OLMo3 · 8K · 64 维头','Mamba · 16 维状态','TF · 8K · 64 维头','TTT-Linear · 64','TTT-MLP · 64','Griffin · 2K','MQA · 2K','Hawk 标量读出','自定义']
box='''<section id="catalog"><h2>用模型形状计算 S</h2><p>每一组输入三个整数，按层数、读取项数、查询维数的顺序填写，使用英文逗号。多类层之间用 / 隔开。比较时请统一上下文。</p>'''
for side in ['A','B']:
 box+='<div>'+select('pick'+side,side,names,0)+f'<input aria-label="结构 {side}" id="{side}" size="30" value="1,1,0"></div>'
box+='''<div id="prediction" class="scroll"></div><small>这是对候选公式的演示。训练策略、输入分布、实际精度和完整运算代价没有进入公式。留出检验的倍数误差约 1.685，甚至超过公式能给出的最大优势。请勿据此作模型选型。</small></section>'''
body=body.replace('<h3 id="哪些证据',box+'<h3 id="哪些证据')
assert 'id="catalog"' in body and 'id="cost"' in body
page=Path('header.html').read_text()+body+'</main><script>\n'
for key,f in [('prob','probability'),('search','finite_search')]:page+='const '+key+'='+json.dumps(read(f))+';\n'
page+='const beta='+read('calibration')[0]['beta']+';\n'+Path('reader.js').read_text()+'</script></html>'
Path('index.html').write_text(page)
for f in re.findall('href="([^"#]+)"',page):
 if not f.startswith('https'):assert Path(f).exists(),f
