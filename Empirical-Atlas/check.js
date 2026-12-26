const fs=require('fs'), vm=require('vm'), assert=require('assert');
const html=fs.readFileSync('index.html','utf8');
const fields={context:'32',target:'10',ref:'best',how:'obs'};
const nodes=Object.fromEntries([...html.matchAll(/ id="([^"]+)"/g)].map(x=>[x[1],{value:fields[x[1]]||'',add(){}}]));
const ctx={document:{getElementById:x=>nodes[x]},Option:function(){}};
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],ctx);
assert(nodes.status.textContent.includes('1304'));
nodes.group.value='Slim15B';nodes.group.oninput();assert(nodes.status.textContent.endsWith('/ 14 条'));nodes.reset.onclick();
nodes.grade.value='training';nodes.grade.oninput();assert(nodes.status.textContent.includes('119 条'));
nodes.next.onclick();assert(nodes.status.textContent.startsWith('41'));
assert(nodes.out.innerHTML.includes('0.69 倍'));
nodes.how.value='log';nodes.how.onchange();assert(nodes.out.innerHTML.includes('1.25 倍'));
nodes.ref.value='tf';nodes.ref.onchange();assert(nodes.out.innerHTML.includes('4.25 倍'));
for(const c of [1,2,4,8,16,32])for(const t of [10,11,12])for(const h of ['obs','log','linear','pchip'])for(const b of ['tf','best']){
 nodes.context.value=String(c);nodes.target.value=String(t);nodes.how.value=h;nodes.ref.value=b;nodes.how.onchange();
 assert(!/NaN|Infinity|undefined/.test(nodes.out.innerHTML));
 assert(nodes.out.innerHTML.includes('TTT-Linear')&&nodes.out.innerHTML.includes('TF'));
}
console.log('Passed embedded table filters and 144 cost options.');
