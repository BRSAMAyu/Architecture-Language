from pathlib import Path
import pandas as pd,base64,json,re,subprocess
def markup(f):
 t=subprocess.check_output(['pandoc','--mathml','-f','markdown','-t','html5','--wrap=none',f]).decode()
 t=re.sub(r'<colgroup>.*?</colgroup>','',t,flags=re.S)
 t=t.replace('<table','<div class="wrap"><table').replace('</table>','</table></div>')
 return re.sub('src="(figures/[^"]+)"',lambda m:'src="data:image/png;base64,'+base64.b64encode(Path(m[1]).read_bytes()).decode()+'"',t)
def js(obj):return json.dumps(obj,ensure_ascii=False).replace('<','\\u003c')
m=pd.read_csv('data/models.csv.gz')
m=m[['Model','Publication date','Domain','Parameters','Training compute (FLOP)','Confidence','Link','Organization','Training compute estimation method']].astype(object).fillna('').values.tolist()
t=Path('template.html').read_text().replace('REPORT_HERE',markup('report.md')).replace('METHOD_HERE',markup('method.md')).replace('MODELS_HERE',js(m)).replace('COEF_HERE',Path('results/coefficients.json').read_text())
t=t.replace('href="method.md"','href="#guide"')
assert t.count('<math ')>=6 and t.count('data:image/png')==2
Path('index.html').write_text(t)
