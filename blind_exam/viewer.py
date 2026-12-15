"""Render this run from its actual image bytes and recorded decision boxes."""
from __future__ import annotations

import json
from pathlib import Path


def write_viewer(path: Path, data: dict) -> None:
    """Create an offline viewer, including the answer key. Release after scoring."""
    if data["kind"] != "local":
        raise ValueError("The labels in this viewer describe the local baseline only.")
    if not data["boards"] or any(len(b["cases"]) != 3 for b in data["boards"]):
        raise ValueError("Expected three queries per board")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    Path(path).write_text(PAGE.replace("__RUN__", payload), encoding="utf-8")


PAGE = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'none'">
<title>One board, three queries · Visual search</title>
<style>
:root{--paper:#f6f6f2;--ink:#17211f;--dim:#536361;--rule:#daddd8;--blue:#294aca;--red:#b83f21;--green:#086445}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.4 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1160px;padding:20px 28px;margin:auto}
h1,h2,p{margin:0}
.bar,.row,nav,.legend,.foot,.stats{display:flex;align-items:center;justify-content:space-between;gap:12px}
.bar{padding-bottom:16px;border-bottom:1px solid var(--rule);margin-bottom:22px}
.brand{display:flex;align-items:center;gap:9px;font-weight:750;letter-spacing:-.04em}
.small,small{font:500 12px/1.4 ui-monospace,monospace;color:var(--dim)}
.badge{display:inline-flex;align-items:center;gap:6px;color:var(--green);font-size:13px;font-weight:650}
.badge:before{content:"";width:7px;height:7px;background:currentColor;border-radius:50%}
h1{font-size:clamp(30px,3.7vw,48px);line-height:1.1;letter-spacing:-.055em;font-weight:730}
header p{font-size:15px;color:var(--dim);margin-top:9px}
header{display:flex;align-items:center;justify-content:space-between;gap:16px}
.stats{gap:26px}
.stat{display:flex;flex-direction:column;gap:1px}
.stat b{letter-spacing:-.04em;font-size:26px;font-weight:670;line-height:1.2}
.stat span{color:var(--dim);font-size:13px}
nav{margin:26px 0 14px}
button,select{background:white;color:inherit;font:inherit;font-size:14px;font-weight:610;cursor:pointer;border-radius:9px;border:1px solid var(--rule);min-height:40px;padding:6px 12px}
button:hover,select:hover{border-color:var(--blue)}
button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid var(--blue);outline-offset:3px}
select{max-width:235px;min-width:150px;text-overflow:ellipsis}
button:disabled{opacity:.45;cursor:default}
.arrows{display:flex;gap:5px}
.arrows button{width:42px;padding:0;display:grid;place-items:center}
svg{display:block}
.filter{font-size:14px;font-weight:510;color:var(--dim);display:flex;align-items:center;gap:6px;cursor:pointer}
input{accent-color:var(--blue);width:17px;height:17px;margin:0}
.grid{display:grid;grid-template-columns:minmax(0,1.7fr) minmax(320px,1fr);grid-template-rows:auto 1fr;gap:18px 28px}
figure{margin:0;grid-row:1/3;grid-column:1;align-self:start}
.frame{position:relative;overflow:hidden;border-radius:12px;line-height:0;background:#e9ece7}
#board{width:100%;height:auto}
#overlay{inset:0;position:absolute;width:100%;height:100%;pointer-events:none}
figcaption{padding:12px 0 0}
.legend{justify-content:start;gap:17px;color:var(--dim);font-size:13px}
.legend span{display:flex;align-items:center;gap:6px}
.swatch{width:14px;height:14px;border-radius:3px;border:2px solid var(--blue)}
.swatch.truth{border:2px dashed #ae4617}
#reveal{border:none;background:none;padding:3px 0;min-height:32px;color:var(--blue);font-size:13px}
h2{font-size:16px;line-height:1.2;letter-spacing:-.02em;font-weight:680}
.refset,.crops{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:12px}
.refset button{min-width:0;display:flex;flex-direction:column;align-items:center;justify-content:space-between;gap:4px;padding:7px 8px 5px;border-radius:12px}
.refset button[aria-pressed=true]{color:var(--blue);border-color:var(--blue);box-shadow:0 0 0 2px var(--blue);background:#f2f5ff}
.refset img{width:100%;height:auto;aspect-ratio:1;object-fit:contain;border-radius:6px}
.refset span{font:600 13px/1.4 ui-monospace,monospace}
.detail{border-top:1px solid var(--rule);padding-top:16px}
#verdict{display:inline-block;font-weight:710;font-size:21px;line-height:1.2;letter-spacing:-.034em}
.good{color:var(--green)}.error{color:var(--red)}
#reason{font-size:14px;color:var(--dim);min-height:39px;margin:6px 0 14px}
.crops{margin:0;gap:8px}
.crops div{text-align:center;font-size:12px;color:var(--dim)}
.crop{width:100%;aspect-ratio:1;border:1px solid var(--rule);border-radius:9px;background:#edefeb;display:grid;place-items:center;overflow:hidden;font-size:13px;margin-bottom:6px}
.crop img,.crop canvas{display:block;width:100%;height:100%;object-fit:contain}
.values{border-top:1px solid var(--rule);margin:14px 0 0;padding:10px 0 0;display:grid;grid-template-columns:auto 1fr;gap:6px;color:var(--dim);font-size:13px}
dd{margin:0;text-align:right;color:var(--ink);font:500 13px/1.4 ui-monospace,monospace}
.foot{border-top:1px solid var(--rule);padding:17px 0;margin-top:24px;align-items:baseline;font-size:13px;color:var(--dim)}
.foot p{max-width:800px}.foot b{color:var(--ink)}
@media(max-width:970px){header{display:block}.stats{margin-top:17px;justify-content:start;gap:40px}}
@media(max-width:800px){
main{padding:15px 16px}.bar{margin-bottom:15px;padding-bottom:12px}.grid{display:flex;flex-direction:column;gap:15px}.query{order:-1}
header p{font-size:14px}.stats{gap:10px;justify-content:space-between;margin-top:15px}.stat b{font-size:21px}.stat span{font-size:12px}
nav{margin:15px 0 12px;border-top:1px solid var(--rule);padding-top:12px;gap:6px}
nav .row{gap:6px;min-width:0}select{min-width:0;max-width:38vw;font-size:13px;padding:5px}.arrows button{width:36px}
.filter{font-size:13px}.query h2{font-size:14px}.refset{gap:9px;margin-top:9px}.refset button{padding:5px;display:flex;flex-direction:row;justify-content:space-evenly}
.refset img{width:min(15vw,76px)}.refset span{font-size:13px}
figcaption{padding-top:6px}.legend{gap:10px}.detail{padding-top:14px}.foot{display:block}.foot small{display:block;margin-top:12px}
.crops{max-width:390px;margin:auto}#reason{min-height:0}
}
@media(max-width:380px){.badge,.legend,.filter,#reveal{font-size:12px}.brand{font-size:14px}.arrows button{width:32px}.stat span{font-size:11px}.row{gap:6px}main{padding:12px}.legend{gap:7px}}
</style>
</head><body><main>
<div class="bar"><div class="brand">
<svg width="26" height="26" viewBox="0 0 26 26" fill="none" aria-hidden="true"><path stroke="#294aca" stroke-width="2.8" d="M2 10V2h8m6 0h8v8m0 6v8h-8m-6 0H2v-8"/><circle cx="13" cy="13" r="5" fill="#294aca"/></svg>
Visual search</div><span class="badge">Offline · No Jev calls</span></div>
<header><div><h1>One board, three queries</h1>
<p>Two symbols are present. One is missing. Only the reference changes.</p></div>
<div class="stats">
<div class="stat"><b id="complete"></b><span>Boards with 3/3</span></div>
<div class="stat"><b id="hits"></b><span>Targets found</span></div>
<div class="stat"><b id="alarms"></b><span>False alarms</span></div>
</div></header>
<nav><div class="row"><select aria-label="Board" id="picker"></select>
<div class="arrows"><button id="prev" aria-label="Previous board"><svg width="18" height="18" viewBox="0 0 20 20" fill="none"><path d="M11 4L5 10l6 6M5 10h12" stroke="currentColor" stroke-width="1.8"/></svg></button>
<button id="next" aria-label="Next board"><svg width="18" height="18" viewBox="0 0 20 20" fill="none"><path d="M9 4l6 6-6 6m6-6H3" stroke="currentColor" stroke-width="1.8"/></svg></button></div></div>
<label class="filter"><input type="checkbox" id="errors">Failed boards</label></nav>
<div class="grid">
<figure><div class="frame"><img id="board" alt="Crowded board of symbols"><svg aria-hidden="true" id="overlay"></svg></div>
<figcaption class="row"><div class="legend"><span><i class="swatch"></i>Prediction</span><span id="truthlabel"><i class="swatch truth"></i>Answer</span></div>
<button id="reveal">Hide answer</button></figcaption></figure>
<section class="query"><h2>Choose a reference</h2><div id="refs" class="refset"></div></section>
<section class="detail" aria-live="polite">
<h2 id="verdict"></h2><p id="reason"></p>
<div class="crops"><div><span class="crop" id="ref"></span>Reference</div><div><span class="crop" id="best"></span>Top local crop</div><div><span class="crop" id="actual"></span>Answer</div></div>
<dl class="values">
<dt>Similarity / cutoff</dt><dd id="similarity"></dd>
<dt>Predicted center</dt><dd id="xy"></dd>
<dt>Answer center</dt><dd id="ground"></dd>
</dl></section>
</div>
<div class="foot"><p><b>Local baseline only.</b> Each outline is compared with the reference. The best crop needs to clear a cutoff fitted on earlier examples. A hit requires at least 50% intersection over union with the labeled box. Each board passes only if all three decisions are correct. The totals always cover the entire run.</p><small id="commit"></small></div>
<noscript>Open in a browser with JavaScript enabled to explore the saved results.</noscript>
</main>
<script id="data" type="application/json">__RUN__</script>
<script>
const $=id=>document.getElementById(id), data=JSON.parse($('data').textContent), boards=data.boards;
const good=q=>q.outcome==='hit'||q.outcome==='correct_rejection';
const names={hit:'Target found',wrong_location:'Wrong location',false_alarm:'False alarm',abstained_present:'Missed target',correct_rejection:'Correct rejection'};
const reasons={
hit:'The predicted box overlaps the answer enough to count as a hit.',
wrong_location:'The accepted crop missed the labeled location.',
false_alarm:'The reference is missing. A similar symbol passed the cutoff.',
abstained_present:'The reference is present. The baseline returned no location.',
correct_rejection:'The reference is missing. The baseline correctly returned no location.'};
const all=boards.flatMap(b=>b.cases), present=all.filter(q=>q.truth), missing=all.filter(q=>!q.truth);
const passed=boards.filter(b=>b.cases.every(good)).length;
$('complete').textContent=passed+' / '+boards.length;
$('hits').textContent=present.filter(good).length+' / '+present.length;
$('alarms').textContent=missing.filter(q=>q.outcome==='false_alarm').length+' / '+missing.length;
$('commit').textContent='finder.py · '+data.commit;
$('errors').disabled=passed===boards.length;
let index=0, query=0, revealed=true, visible=[];
const board=$('board');
function choices(){
  visible=boards.map((b,i)=>i).filter(i=>!$('errors').checked || !boards[i].cases.every(good));
  $('picker').replaceChildren(...visible.map(i=>new Option(String(i+1).padStart(2,'0')+' · '+boards[i].family,i)));
  for(const id of ['prev','next']) $(id).disabled=visible.length<2;
  choose(visible.includes(index)?index:visible[0]);
}
function choose(i){
  index=i;$('picker').value=i;
  const b=boards[i];
  query=$('errors').checked?b.cases.findIndex(q=>!good(q)):0;
  $('refs').replaceChildren(...b.cases.map((q,j)=>{
    const btn=document.createElement('button'),img=new Image(),label=document.createElement('span');
    label.textContent='ABC'[j];img.alt='';img.src=q.ref;
    btn.setAttribute('aria-label','Reference '+label.textContent);btn.append(img,label);
    btn.onclick=()=>{query=j;render()};return btn;
  }));
  board.alt=b.family+' board '+(i+1);board.src=b.image;render();
}
function step(n){choose(visible[(visible.indexOf(index)+n+visible.length)%visible.length])}
function coords(box){return box?'('+[box[0]+Math.floor(box[2]/2),box[1]+Math.floor(box[3]/2)].join(', ')+')':'None'}
function crop(id,box){
  const el=$(id);el.textContent='';
  if(!box){el.textContent=id==='actual'?'Absent':'No crop';return}
  const [x,y,w,h]=box,s=Math.max(w,h),c=document.createElement('canvas');
  c.width=w;c.height=h;
  c.style.width=(100*w/s)+'%';c.style.height=(100*h/s)+'%';
  c.getContext('2d').drawImage(board,x,y,w,h,0,0,w,h);el.append(c);
}
function mark(box,answer){
  if(!box)return;
  const [x,y,w,h]=box;
  const gap=answer?9:3;
  for(const edge of [true,false]){
    const r=document.createElementNS('http://www.w3.org/2000/svg','rect');
    const attrs={x:x-gap,y:y-gap,width:w+2*gap,height:h+2*gap,rx:4,fill:'none',stroke:edge?'white':answer?'#bb4710':'#294aca','stroke-width':edge?4.5:2.5,'vector-effect':'non-scaling-stroke'};
    if(answer) attrs['stroke-dasharray']='6 4';
    for(const [k,v] of Object.entries(attrs))r.setAttribute(k,v);
    $('overlay').append(r);
  }
}
function render(){
  const q=boards[index].cases[query];
  [...$('refs').children].forEach((b,j)=>b.setAttribute('aria-pressed',j===query));
  $('verdict').textContent=revealed?names[q.outcome]:q.prediction?'Location proposed':'No location proposed';
  $('verdict').className=revealed?(good(q)?'good':'error'):'';
  $('reason').textContent=revealed?reasons[q.outcome]:'Inspect the top local crop, then reveal the answer to check the prediction.';
  $('xy').textContent=coords(q.prediction);$('ground').textContent=revealed?coords(q.truth):'Hidden';
  $('similarity').textContent=(q.score==null?'—':q.score.toFixed(4))+' / '+data.threshold.toFixed(4);
  $('reveal').textContent=revealed?'Hide answer':'Show answer';$('truthlabel').style.visibility=revealed?'visible':'hidden';
  const img=new Image();img.src=q.ref;img.alt='Reference '+'ABC'[query];$('ref').replaceChildren(img);
  $('overlay').replaceChildren();$('actual').textContent=revealed?'':'Hidden';$('best').textContent='';
  if(!board.complete||!board.naturalWidth)return;
  $('overlay').setAttribute('viewBox','0 0 '+board.naturalWidth+' '+board.naturalHeight);
  if(revealed){mark(q.truth,true);crop('actual',q.truth)}
  mark(q.prediction,false);crop('best',q.top);
}
$('errors').onchange=choices;$('picker').onchange=e=>choose(+e.target.value);
$('next').onclick=()=>step(1);$('prev').onclick=()=>step(-1);
$('reveal').onclick=()=>{revealed=!revealed;render()};
board.onload=render;choices();
</script></body></html>"""
