const fs=require('fs'),vm=require('vm'),assert=require('assert');
const page=fs.readFileSync('index.html','utf8');
const elem=()=>({children:[],append(a){this.children.push(a)},replaceChildren(){this.children=[]},value:'',selectedIndex:0});
const items=Object.fromEntries([...page.matchAll(/ id="([^"]+)"/g)].map(m=>[m[1],elem()]));
for(const m of page.matchAll(/<input[^>]+>/g)){const id=m[0].match(/id="([^"]+)"/)[1];items[id].value=(m[0].match(/value="([^"]+)"/)||['',''])[1]}
const ctx={document:{getElementById:k=>items[k],createElement:elem}};
vm.runInNewContext(page.split('<script>')[1].split('</script>')[0],ctx);
for(let i=0;i<3;i++){items.keep.selectedIndex=i;ctx.db();assert(items.count.textContent.startsWith(String([3746,1432,454][i])))}
items.keep.selectedIndex=0;items.find.value='lstm';items.find.oninput();assert(items.rows.children.length>0);
assert(items.guess.textContent.includes('1.348'));assert(items.bound.textContent.includes('100.000%'));
items.pa.value='1,1,0';ctx.calc();assert(items.guess.textContent.includes('检查'));
items.al.value=0;ctx.rate();assert(items.bound.textContent.includes('正数'));
console.log('UI model counts, text filter, reciprocal-cost example and validation passed');
