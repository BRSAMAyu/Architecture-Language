const by=id=>document.getElementById(id);
const val=id=>by(id).value;
function prices(){
 const keep=r=>r.corpus==='Books' && r.ctx_K===val('context') && (r.target_ppl||r.target)===val('target');
 const how=val('how'), raw=how==='obs'||how==='pchip';
 const list=(raw?obs:cost).filter(r=>keep(r)&&(raw||r.interp===how)).map(r=>[r.method,Number(raw?(how==='obs'?r.lowest_observed_reaching:r.pchip_cost):r.cost)/1e19]).filter(x=>x[1]>0).sort((a,b)=>a[1]-b[1]);
 const base=list.find(r=>r[0]==='TF'||(val('ref')==='best'&&r[0]==='TF-ft'));
 by('out').innerHTML='<table><tr><th>方法</th><th>达标成本</th><th>参照成本 / 该方法</th></tr>'+list.map(([m,c])=>'<tr><td>'+m+'</td><td>'+c.toFixed(2)+'</td><td>'+(base?(base[1]/c).toFixed(2)+' 倍':'缺参照')+'</td></tr>').join('')+'</table>';
}
for(const id of ['how','context','target','ref'])by(id).onchange=prices;
prices();
const esc=t=>String(t).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
let start=0;
for(const group of [...new Set(data.map(r=>r.comparison))]) by('group').add(new Option(group,group));
function show(){
 const term=val('term').toLowerCase().trim();
 const rows=data.filter(r=>(!val('grade')||val('grade')===r.control)&&(!val('group')||val('group')===r.comparison)&&Object.values(r).join(' ').toLowerCase().includes(term));
 by('status').textContent=(rows.length?start+1:0)+'–'+Math.min(start+40,rows.length)+' / '+rows.length+' 条';
 by('prev').disabled=start===0;by('next').disabled=start+40>=rows.length;
 by('grid').innerHTML='<table><thead><tr>'+['来源','比较组','任务','模型','指标','结果','参数 M','算力与单位','条件'].map(t=>'<th>'+t+'</th>').join('')+'</tr></thead><tbody>'+rows.slice(start,start+40).map(r=>'<tr><td><a target="_blank" rel="noopener" href="'+r.url+'">'+esc(r.year+' '+r.table)+'</a></td>'+[r.comparison,r.task,r.model,r.metric+(r.better==='lower'?' ↓':' ↑'),r.value,r.nominal_M,r.work+' '+r.work_unit,r.conditions].map(v=>'<td>'+esc(v)+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
}
for(const id of ['term','group','grade'])by(id).oninput=()=>{start=0;show()};
by('prev').onclick=()=>{start-=40;show()};by('next').onclick=()=>{start+=40;show()};
by('reset').onclick=()=>{for(const id of ['term','group','grade'])by(id).value='';start=0;show()};show();
