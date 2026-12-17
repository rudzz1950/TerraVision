const fs=require('fs'),assert=require('assert');
const src=fs.readFileSync('runs/outdoor/autonomy/Atlas.html','utf8').split('<script>')[1].split('</script>')[0];
const ctxFake=new Proxy({getImageData:()=>({data:[7,208,0,255]})},{get:(o,k)=>o[k]||(()=>{})});
const elements={};
const document={getElementById:id=>elements[id]??={getContext:()=>ctxFake,getBoundingClientRect:()=>({left:0,top:0,width:512,height:320})},createElement:()=>({getContext:()=>ctxFake})};
class Image{set src(s){assert(s.startsWith('data:image/'));this.onload()}}
new Function('Image','document','assert',src+`
assert(n===12);
mapEl.onclick({target:mapEl,clientX:route[72][0],clientY:route[72][1]});
assert(Math.abs(n-72)<2);
cam.onclick({target:cam,clientX:256,clientY:160});
assert(info.textContent.includes('2.00 m'));
slider.value=0;slider.oninput();assert(n===0);
console.log('Route, depth projection and scrubber passed');
`)(Image,document,assert)
