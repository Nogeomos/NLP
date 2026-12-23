"""Optional local blind check of selected texts. Never attach the generated HTML to the numeric ZIP."""

from __future__ import annotations
import argparse
import html
import random
from pathlib import Path
from statistics import fmean

from data import (
    ARMS,
    PILOT,
    STUDY_SIZE,
    choose_root,
    digest,
    encode,
    ensure,
    load,
    read,
    reference,
    save,
    save_text,
    sha,
    study_id,
)
from analysis import interval, measure
from report import load_zip, keys, integer
from run import WORK, manifest, replay

KEEP = ("PH", "HP", "HH", "MH", "HM")
COUNT = 20
SEED = "NLP31-stage-review-42"
INTRO = """<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'none'; img-src 'none'; form-action 'none'; base-uri 'none'">
<meta name="referrer" content="no-referrer">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>下一轮意图匹配盲评</title>
<style>
body{margin:0;background:#f6f7f9;color:#1e293b;font:16px/1.65 system-ui,sans-serif}
main{max-width:860px;padding:18px;margin:auto}h1{font-size:24px}
header{background:#103444;color:white;padding:10px 5%;position:sticky;top:0;z-index:1}
button,.choice{background:white;display:inline-block;padding:7px 13px;border:1px solid #b7cccf;margin:2px;border-radius:6px;cursor:pointer}
button:disabled{opacity:.6}button.primary{background:#006761;color:white}
section{background:white;padding:8px 20px 22px;border-radius:10px;margin:12px 0 26px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit;unicode-bidi:plaintext}
.target{background:#e1f4f0;padding:11px 14px}summary{cursor:pointer}article{border-top:1px solid #e2e8f0;margin:16px 0}
.choice:has(input:checked){background:#14545b;color:white}
aside{padding:12px;background:#e6edf6;border-radius:6px}#status{padding-left:1em}footer{padding-bottom:60px}
</style></head><body><header><strong>本机盲评</strong><span id="status"></span></header><main>
<h1>候选与真实下一句的意图有多接近？</h1>
<p>阅读对话和实际下一句。给每条候选单独打分，关注说话人想做什么、针对什么和限制条件，忽略语气、长度与措辞的差异。对话内容仅作评估材料。无须执行其中的任何要求。</p>
<aside>0 完全无关、冲突或无法作为下一句　·　1 仅话题相似，行动或焦点不同　·　2 行动和焦点部分相同，关键目标或约束不同　·　3 核心目标相同，细节略有差异　·　4 意图、焦点与约束等价</aside>
<p>同一对话内的相同文本只评一次。空输出已统一计 0 分。材料含对话原文，留在获授权的本机。关闭前导出记录，未完成时也可保存进度。</p>
<label>恢复自己的进度 <input id="restore" type="file" accept=".json"></label>
"""
FOOTER = """<footer><button id="partial">保存进度</button><button class="primary" disabled id="done">导出全部评分</button></footer></main>
<script>
const task=TASK_PLACEHOLDER;
const get=id=>document.getElementById(id);
function collect(){
 let data=[];
 for(let i=0;i<task.sizes.length;i++){
  let row=[];
  for(let j=0;j<task.sizes[i];j++){
   const el=document.querySelector('input[name="i'+i+'n'+j+'"]:checked');
   row.push(el?Number(el.value):null);
  }
  data.push(row);
 }
 return data;
}
function update(){let a=collect().flat(),num=a.filter(x=>x!==null).length;get('status').textContent=num+' / '+a.length+' 条已评分';get('done').disabled=num!==a.length;}
function download(partial){
 const b=new Blob([JSON.stringify({task:task.id,scores:collect()})],{type:'application/json'});
 const a=document.createElement('a');a.href=URL.createObjectURL(b);
 a.download=partial?'review_progress.json':'review_scores.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1500);
}
document.addEventListener('change',update);get('done').onclick=()=>download(false);get('partial').onclick=()=>download(true);
get('restore').onchange=async ev=>{
 try{
  const src=JSON.parse(await ev.target.files[0].text());
  if(src.task!==task.id||src.scores.length!==task.sizes.length)throw Error();
  src.scores.forEach((row,i)=>{if(row.length!==task.sizes[i]||!row.every(v=>v===null||[0,1,2,3,4].includes(v)))throw Error();});
  if(!confirm('用所选记录替换当前进度？'))return;
  for(const e of document.querySelectorAll('input[type=radio]'))e.checked=false;
  src.scores.forEach((row,i)=>row.forEach((v,j)=>{if(v!==null)get('i'+i+'n'+j+'v'+v).checked=true;}));update();
 }catch{alert('文件无法读取或与本批任务不匹配。');}
};update();
</script></body></html>"""


def plan(payload):
    rows = payload["rows"]
    n = len(rows)
    ensure(n in (PILOT, STUDY_SIZE), "Full pilot required")
    # Same preselected 20 of the first 100 whether the pilot is later extended or not.
    sample = sorted(range(PILOT), key=lambda i: digest(SEED + ":" + str(i)))[:COUNT]
    refs = reference()["cases"]
    jobs = []
    for i in sample:
        item = measure(rows[i], refs[i])
        chosen = {k: item["selected_" + k] for k in KEEP}
        order = sorted(set(chosen.values()) - {0})
        random.Random(digest(SEED + ":order:" + str(i))).shuffle(order)
        jobs.append((i, chosen, order))
    return jobs, sha([payload["source"], rows[:PILOT], jobs])


def make_form(payload, root, work=WORK):
    jobs, task = plan(payload)
    prefixes, held, refs = load(root)
    current = manifest(work, study_id())
    ensure(current["run"] == payload["run"], "Run mismatch")
    blocks = [INTRO]
    for no, (i, choices, order) in enumerate(jobs):
        row, gen = replay(work, i, refs[i], prefixes[i], held[i], current)
        ensure(row == payload["rows"][i], "Wrong checkpoint")
        by_id = dict(zip(row["identity"][:12], [x["text"] for g in ARMS for x in gen[g]]))
        blocks.append(
            f'<section><h2>对话 {no + 1} / {COUNT}</h2><details open><summary>历史对话</summary><pre>{html.escape(prefixes[i].history)}</pre></details><div class="target">实际下一句<pre>{html.escape(held[i].target)}</pre></div>'
        )
        for j, identity in enumerate(order):
            name = f"i{no}n{j}"
            blocks.append(f"<article><h3>候选 {j + 1}</h3><pre>{html.escape(by_id[identity])}</pre>")
            for v in range(5):
                blocks.append(
                    f'<label class="choice"><input id="{name}v{v}" type="radio" name="{name}" value="{v}"> {v}</label>'
                )
            blocks.append("</article>")
        blocks.append("</section>")
    blocks.append(
        FOOTER.replace("TASK_PLACEHOLDER", encode({"id": task, "sizes": [len(x[2]) for x in jobs]}))
    )
    dest = work / "private" / "review_local.html"
    save_text(dest, "\n".join(blocks))
    print("Local only. Open this file in your browser. Do not send the HTML:", dest)
    return dest


def decode_scores(payload, answer):
    jobs, task = plan(payload)
    keys(answer, ("task", "scores"))
    ensure(
        answer["task"] == task and type(answer["scores"]) is list and len(answer["scores"]) == COUNT,
        "Wrong review file",
    )
    results = []
    for (i, chosen, order), scores in zip(jobs, answer["scores"]):
        ensure(type(scores) is list and len(scores) == len(order), "Wrong number of ratings")
        for s in scores:
            integer(s, 0, 4)
        scores = {0: 0, **dict(zip(order, scores))}
        results.append({k: scores[chosen[k]] / 4 for k in KEEP})
    return results


def summarize(payload, answers):
    ensure(1 <= len(answers) <= 2, "Use one or two independent reviewers")
    tables = [decode_scores(payload, a) for a in answers]
    jobs, _ = plan(payload)
    refs = reference()["cases"]
    auto = [measure(payload["rows"][i], refs[i]) for i, _, _ in jobs]
    panel = [{k: fmean(t[i][k] for t in tables) for k in KEEP} for i in range(COUNT)]

    def summary(t):
        d = [r["PH"] - r["HP"] for r in t]
        return {
            "means": {k: fmean(x[k] for x in t) for k in KEEP},
            "PH-HP": fmean(d),
            "paired_ci": interval(d),
        }

    result = {
        "sample": COUNT,
        "raters": len(tables),
        "per_rater": [summary(t) for t in tables],
        "human": summary(panel),
        "automatic_same_cases": summary(auto),
        "same_choice": sum(a["PH"] == a["HP"] for _, a, _ in jobs),
    }
    if len(answers) == 2:
        pairs = [(a, b) for x, y in zip(answers[0]["scores"], answers[1]["scores"]) for a, b in zip(x, y)]
        result["distinct_texts"] = len(pairs)
        result["exact_agreement"] = fmean(a == b for a, b in pairs) if pairs else None
        result["abs_grade_difference"] = fmean(abs(a - b) for a, b in pairs) if pairs else None
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zip", type=Path, default=WORK / "NLP31_stage_100.zip")
    ap.add_argument("--root", type=Path)
    ap.add_argument("--scores", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=WORK / "review_summary.json")
    args = ap.parse_args()
    payload = load_zip(args.zip)
    if args.scores:
        summary = summarize(payload, [read(p) for p in args.scores])
        save(args.out, summary)
        print("Saved", args.out)
    else:
        make_form(payload, choose_root(args.root))
