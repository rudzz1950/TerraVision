// Run the offline canvas renderer against an in-memory framebuffer.
const fs=require('node:fs'), dir='runs/vines/';
const source=fs.readFileSync(dir+'explore.html','utf8').split('<script>')[1].split('</script>')[0];
const mapImage={},hint={},document={querySelectorAll:()=>[]},requestAnimationFrame=cb=>cb();
let frame;
const view={width:1100,height:650,getContext:()=>({
 createImageData:(w,h)=>({data:new Uint8ClampedArray(w*h*4)}),
 putImageData:f=>frame=f.data
})};
function save(name){
 if(frame.filter((c,i)=>i%4===3&&c).length<20000) throw Error('insufficient coverage');
 fs.writeFileSync(dir+name+'.rgba',frame)
}
eval(source+";save('points');selectMode(2);save('gaussian');selectMode(0)");
