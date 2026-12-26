const el=id=>document.getElementById(id);
function compute() {
 const C=+el('costIn').value, K=+el('tries').value, threshold=+el('target').value;
 const d=prob.filter(r=>+r.budget===C && +r.tries===K && +r.target===threshold);
 const y=search.find(r=>+r.budget===C && +r.K===K);
 el('output').innerHTML='<table><tr><th>家族</th><th>达标项 / 总候选</th><th>至少一次达标</th><th>选出最低损失的期望</th></tr>'+d.map(r=>'<tr><td>'+(r.family==='Q'?'Qwen3.5':'OLMo3')+'</td><td>'+r.hits+' / '+r.n+'</td><td>'+Number(r.success*100).toFixed(2)+'%</td><td>'+Number(y['loss_est_'+r.family]).toFixed(4)+'</td></tr>').join('')+'</table><small>若每个候选均从头训练，每方总计 '+(K*C).toExponential(2)+' FLOPs。按共同候选无放回抽取，达标概率为样本库内结果，百分数有四舍五入。</small>';
}
for (const id of ['costIn','tries','target']) el(id).onchange=compute;
compute();
function score(v){
 const rows=v.trim().split(/\s*\/\s*/).map(t=>t.split(',').map(Number));
 if(!v.trim()||rows.some(r=>r.length!==3||!r.every(Number.isSafeInteger)||r[0]<1||r[1]<1||r[2]<0))return null;
 let a=0,b=0,slots=0,layers=0;
 for(const [n,m,q] of rows){const rank=Math.min(m-1,q);a+=n*rank/m;b+=n*rank;slots+=m*n;layers+=n}
 return [a/layers,b/slots];
}
const presets=['3,128,128 / 1,8192,256','3,4096,64 / 1,8192,64','1,16,16','1,8192,64','1,64,64','1,256,64','2,1,0 / 1,1024,128','1,2048,128','1,1,0'];
function update(){
 const x=score(el('A').value),y=score(el('B').value);
 if(!x||!y){el('prediction').textContent='请按“层数,读取项数,查询维数”填写整数，各组之间用 / 分开。';return}
 const ratio=2**(beta*(x[0]-y[0]));
 el('prediction').innerHTML='<table><tr><th>结构</th><th>逐层平均 S</th><th>合并后求比</th></tr>'+[x,y].map((z,i)=>'<tr><td>'+['A','B'][i]+'</td><td>'+z[0].toFixed(4)+'</td><td>'+z[1].toFixed(4)+'</td></tr>').join('')+'</table><p>用全部样本的斜率 '+beta.toFixed(4)+' 演示，B / A 的预测训练量为 <b>'+ratio.toFixed(3)+' 倍</b>。'+(ratio>1?'方向偏向 A。':ratio<1?'方向偏向 B。':'该量不能区分。')+'</p>';
}
for(const side of ['A','B']){
 const op=el('pick'+side), inp=el(side);
 op.selectedIndex=side==='A'?0:1;
 op.onchange=()=>{if(op.selectedIndex<presets.length)inp.value=presets[op.selectedIndex];update()};
 inp.oninput=()=>{op.selectedIndex=presets.length;update()};
 op.onchange();
}
