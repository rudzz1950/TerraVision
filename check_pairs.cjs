const fs=require('fs'),assert=require('assert')
const src=fs.readFileSync('runs/paired/SameStreet.html','utf8').split('<script>')[1].split('</script>')[0]
let els={}
const document={getElementById:id=>els[id]??={style:{},replaceChildren(...items){this.selectedIndex=items.length?0:-1;this.value=items[0]?.value}}}
class Option{constructor(label,value){this.value=value}}
new Function('document','Option','assert',src+`
assert(data.length===100);assert(el('air').style.left==='36.875%');
for(let k=0;k<100;k++){frame(k);assert(el('pair').src.startsWith('data:image/jpeg;base64,/9j'));assert(el('air').hidden===!data[k][2].length)}
console.log('100 pairs checked')`)(document,Option,assert)
