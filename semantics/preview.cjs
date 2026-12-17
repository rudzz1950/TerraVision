const fs=require('node:fs'),assert=require('node:assert');
const dir='runs/semantics/',src=fs.readFileSync(dir+'Explore.html','utf8').split('<script>')[1].split('</script>')[0];
const e={},document={getElementById:n=>e[n]??={width:1120,height:735,getContext:()=>ctx,replaceChildren:()=>{},appendChild:()=>{}},createElement:()=>({})};
let frame;
const ctx={createImageData:(w,h)=>({data:new Uint8ClampedArray(w*h*4)}),putImageData:im=>frame=im.data};
new Function('document','requestAnimationFrame','save',src+`
for(let i=0;i<2;i++){
 select(i);
 for(let k=0;k<3;k++){mode(k);save(i,k)}
}
`)(document,f=>f(),(i,k)=>{const data=frame;
 assert(data.filter((v,j)=>j%4===3&&v).length>70000);
 fs.writeFileSync(dir+['outdoor','vineyard'][i]+'/view'+k+'.raw',data)
})
