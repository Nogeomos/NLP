// Reconstruct Qwen byte-BPE token counts from tokenizer.json only. No model or executable checkpoint load.
// Node.js 18+; the optional Python tokenizers cross-check is study.training.
import {readFileSync,writeFileSync,mkdirSync} from "node:fs";
import {join,dirname} from "node:path";
import {fileURLToPath} from "node:url";
import assert from "node:assert/strict";
const [root,out=join(dirname(fileURLToPath(import.meta.url)),'..','snapshots')]=process.argv.slice(2);
if(!root) throw Error('Run node study/bpe_audit.mjs <private-project> [snapshot-directory]');
const tokenizer=JSON.parse(readFileSync(join(root,'checkpoints/profile_extractor_qwen25_3b/final_adapter/tokenizer.json'),'utf8'));
assert.equal(tokenizer.model.type,'BPE');
assert.equal(tokenizer.normalizer.type,'NFC');
assert.equal(tokenizer.model.dropout,null);
const [split,level]=tokenizer.pre_tokenizer.pretokenizers;
assert.equal(level.type,'ByteLevel');
assert.equal(level.add_prefix_space,false);
assert.equal(level.use_regex,false);
const pattern=String.raw`(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`;
assert.equal(split.pattern.Regex,pattern);
const tokens=new RegExp(pattern.replace('(?i:', '(?:'),'giu');
const added=tokenizer.added_tokens.map(t=>t.content);
const special=new RegExp('('+added.map(t=>t.replace(/[.*+?^$`{}()|[\]\\]/g,'\\$&')).join('|')+')','g');
const byteMap=[];
let unused=256;
for(let i=0;i<256;i++)byteMap.push(String.fromCodePoint((i>=33&&i<=126)||(i>=161&&i<=172)||i>=174?i:unused++));
const ranks=new Map(tokenizer.model.merges.map(([a,b],k)=>[a+' '+b,k]));
const memo=new Map();
function cost(word) {
    if(memo.has(word))return memo.get(word);
    let a=Array.from(Buffer.from(word),b=>byteMap[b]);
    while(a.length>1) {
        let start=-1,best=Infinity;
        for(let j=0;j+1<a.length;j++){
            const rank=ranks.get(a[j]+' '+a[j+1]);
            if(rank<best){start=j;best=rank}
        }
        if(start<0)break;
        // Earliest adjacent pair wins ties, as in the rank-ordered BPE queue.
        a.splice(start,2,a[start]+a[start+1]);
    }
    assert(a.every(t=>Object.hasOwn(tokenizer.model.vocab,t)));
    memo.set(word,a.length);
    return a.length;
}
function count(text){
    let n=0;
    for(const part of text.split(special)){
        if(!part) continue;
        if(added.includes(part)){n++; continue;}
        const normalized=part.normalize("NFC");
        const words=normalized.match(tokens)||[];
        assert.equal(words.join(''),normalized);
        for(const w of words)n+=cost(w);
    }
    return n;
}
const lines=readFileSync(join(root,'data/processed/profile_extractor_sft.jsonl'),'utf8').split(/\r?\n/).filter(Boolean);
const kept={},log=[];
const limit=360;
for(const line of lines){
    const ex=JSON.parse(line),ms=ex.messages;
    assert.deepEqual(ms.map(m=>m.role),['system','user','assistant']);
    const rendered=ms.map(m=>'<|im_start|>'+m.role+'\n'+m.content+'<|im_end|>\n').join('');
    const length=count(rendered);
    log.push(length);
    const t=ex.sample_id.split('_r').at(-1);
    if(log.length<=limit && length<=1344) kept[t]=(kept[t]||0)+1;
}
const trainLengths=log.slice(0,limit).filter(n=>n<=1344);
const retained=trainLengths.length;
const stats={accumulation:8,all_under_limit:log.filter(n=>n<=1344).length,assumed_prefix:limit,estimated_steps:Math.ceil(retained/8),exported:log.length,max:Math.max(...log),max_length:1344,min:Math.min(...log),retained,retained_turns:kept};
console.log(stats);
if(process.argv.includes('--lengths')) {
    mkdirSync(out,{recursive:true});
    writeFileSync(join(out,'retained_lengths.json'),JSON.stringify(trainLengths)+'\n');
}
mkdirSync(out,{recursive:true});
writeFileSync(join(out,'training_filter.json'),JSON.stringify(stats,null,2)+'\n');
