const fs=require('fs'),assert=require('assert'),vm=require('vm');
const html=fs.readFileSync('index.html','utf8');
const els=Object.fromEntries([...html.matchAll(/ id="([^"]+)"/g)].map(m=>[m[1],{value:'1,1,0'}]));
for(const t of ['costIn','tries','target']) els[t].value=html.split('id="'+t+'">')[1].split('selected value="')[1].split('"')[0];
const ctx={document:{getElementById:k=>els[k]}};
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],ctx);
assert(els.output.innerHTML.includes('80.43%')&&els.output.innerHTML.includes('23.03%'));
assert(els.prediction.innerHTML.includes('1.405')||els.prediction.innerHTML.includes('1.40'));
for(const c of [1e18,3e18,1e19,3e19,1e20])for(const k of [1,2,4,8,16,32,48])for(const t of [2.75,2.8,2.9,3,3.04,3.1,3.2,3.3,3.4,3.5]){
 els.costIn.value=c;els.tries.value=k;els.target.value=t;ctx.compute();
 assert(els.output.innerHTML.includes('Qwen3.5')&&els.output.innerHTML.includes('OLMo3')&&!els.output.innerHTML.includes('NaN'));
}
for(let i=0;i<9;i++)for(let j=0;j<9;j++){
 els.pickA.selectedIndex=i;els.pickB.selectedIndex=j;els.pickA.onchange();els.pickB.onchange();
 assert(!els.prediction.innerHTML.includes('NaN'));
 if(i===j)assert(els.prediction.innerHTML.includes('1.000 倍'));
}
assert(!ctx.score('1,0,0'));assert(ctx.score('1,16,16')[0]===15/16);
console.log('350 budget cases and 81 architecture cases passed.');
