// Exercise the real HTML's event logic in a tiny offline DOM double (no external dependencies).
const fs=require('fs'), vm=require('vm'), assert=require('assert/strict');
const src=fs.readFileSync(process.argv[2],'utf8');
const task=JSON.parse(src.match(/const task=(.*);/)[1]);
const elements={}, radios=[];
for(let i=0;i<task.sizes.length;i++){
 for(let j=0;j<task.sizes[i];j++){
  const name='i'+i+'n'+j;
  for(let v=0;v<5;v++){
   const el={name,value:String(v),checked:false};
   elements[name+'v'+v]=el;radios.push(el);
  }
 }
}
const out={};
let change;
const page={
 document:{
  getElementById:id=>(elements[id]??={}),
  querySelector:selector=>radios.find(r=>r.name===selector.split('"')[1]&&r.checked),
  querySelectorAll:()=>radios,
  addEventListener:(kind,handler)=>{change=handler},
  createElement:()=>({click(){out.name=this.download}})
 },
 Blob,URL:{createObjectURL:b=>{out.data=b;return 'blob:demo'},revokeObjectURL:()=>{}},
 confirm:()=>true,alert:()=>{out.alert=true},setTimeout:fn=>fn()
};
vm.runInNewContext(src,page);
(async()=>{
 assert.equal(elements.done.disabled,true);
 elements.partial.onclick();
 assert.equal(out.name,'review_progress.json');
 const input=JSON.parse(await out.data.text());
 assert.ok(input.scores.flat().every(v=>v===null));
 for(const radio of radios)radio.checked=(radio.value==='3');
 change();assert.equal(elements.done.disabled,false);
 elements.done.onclick();assert.equal(out.name,'review_scores.json');
 const data=JSON.parse(await out.data.text());
 assert.equal(data.task,task.id);
 assert.ok(data.scores.flat().every(v=>v===3));
 const restore=async x=>elements.restore.onchange({target:{files:[{text:async()=>JSON.stringify(x)}]}});
 await restore(input);assert.equal(elements.done.disabled,true);
 await restore(data);assert.equal(elements.done.disabled,false);
 await restore({...data,task:'bad'});assert.equal(out.alert,true);
 console.log('UI event tests passed: incomplete progress, save, restore, finish, wrong task.');
})().catch(e=>{console.error(e);process.exitCode=1;});
