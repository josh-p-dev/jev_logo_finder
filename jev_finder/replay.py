"""Generate a portable replay from a recorded Jev search. No key or server needed."""

import argparse
import base64
import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from jev_finder.imaging import read_image


def _blank_png():
    return b64(cv.imencode(".png", np.zeros((1, 1, 3), dtype=np.uint8))[1])


def b64(data):
    return base64.b64encode(data).decode("ascii")


def picture(path, size=None):
    pixels = path if isinstance(path, np.ndarray) else read_image(path)
    if size != list(pixels.shape[1::-1]) and size is not None:
        raise ValueError("Board dimensions do not match the search record")
    # Embed the decoded pixels losslessly, without paths or EXIF metadata.
    return b64(cv.imencode(".png", pixels)[1]), list(pixels.shape[1::-1])


def evidence(result):
    """Export only the geometry and measurements used in the replay."""
    if not isinstance(result, dict) or "box_xywh" not in result:
        raise ValueError("Choose one search result JSON, such as example/auto.json")
    fields = (
        "size_wh",
        "mode",
        "requested_mode",
        "decision",
        "model",
        "search_ms",
        "local_ms",
        "proposals",
        "status",
        "box_xywh",
        "center_xy",
        "presence",
        "hidden",
        "causal_drop",
        "find_all",
        "match_count",
        "total_count",
        "category_counts",
        "votes",
        "individual_presence",
    )
    data = {k: result.get(k) for k in fields}
    if result.get("mode") == "find" and result.get("find_query"):
        data["find_query"] = str(result["find_query"])
    data["matches"] = [
        {
            k: row.get(k)
            for k in (
                "box_xywh",
                "center_xy",
                "score",
                "hidden",
                "causal_drop",
                "overlap",
                "support",
                "category",
                "category_index",
                "category_rank",
            )
        }
        for row in (result.get("matches") or [])
    ]
    data["categories"] = [
        {
            "index": row.get("index"),
            "query": row.get("query"),
            "status": row.get("status"),
            "decision": row.get("decision"),
            "count": row.get("count"),
            "peak_visible": row.get("peak_visible"),
        }
        for row in (result.get("categories") or [])
    ]
    first = result.get("fallback_from") or result
    data["fallback"] = first is not result
    for key in ("local_ms", "proposals", "votes", "individual_presence"):
        data[key] = first.get(key)
    for group in ("initial_pair", "screen", "candidates", "regions", "checks"):
        source = first if group in ("initial_pair", "screen", "candidates") else result
        data[group] = [
            {
                k: row.get(k)
                for k in (
                    "box_xywh",
                    "score",
                    "proposal",
                    "correlation",
                    "coarse",
                    "hidden",
                    "causal_drop",
                    "overlap",
                    "accepted",
                    "estimate",
                    "category",
                    "category_index",
                )
            }
            for row in source.get(group) or []
        ]
    if data["mode"] == "rank":
        for key in ("shortlist_size", "max_distance", "selected_rank"):
            data[key] = result.get(key)
        recorded_screen = first.get("screen") or []
        for row, recorded in zip(data["screen"], recorded_screen, strict=True):
            for key in ("rank", "stroke_distance", "eligible_score"):
                if key in recorded:
                    row[key] = recorded[key]
        data["screen"].sort(key=lambda row: row["rank"])
    metrics = result.get("metrics") or {}
    data["metrics"] = {
        k: metrics.get(k)
        for k in ("requests", "input_tokens", "upload_bytes", "waves", "cost_usd")
    }
    if data["metrics"]["waves"] is None:
        data["metrics"]["waves"] = result.get("waves")
    calls = first.get("calls") or []
    data["calls"] = [
        {
            "order": row["order"],
            "box": row["box_vote"],
            "choice": row["choice_vote"],
            "ms": row.get("elapsed_ms"),
        }
        for row in calls
        if "order" in row
    ]
    # A partial token count for a screen or tie-break would misstate the total.
    if (
        calls
        and not data["fallback"]
        and not data["individual_presence"]
        and not data["screen"]
    ):
        tokens = [(r.get("usage") or {}).get("input_tokens") for r in calls]
        if None not in tokens and data["metrics"]["input_tokens"] is None:
            data["metrics"]["input_tokens"] = sum(tokens)
        if data["metrics"]["requests"] is None:
            data["metrics"]["requests"] = len(calls)
    return data


def render(board, reference, report):
    data = evidence(report)
    source, dims = picture(board, data["size_wh"])
    data["size_wh"] = dims
    payload = json.dumps(data, ensure_ascii=True, allow_nan=False).replace(
        "<", "\\u003c"
    )
    code = "'use strict';\nconst data=" + payload + ";\n" + SCRIPT
    hashes = [b64(hashlib.sha256(s.encode()).digest()) for s in (STYLE, code)]
    ref_b64 = picture(reference)[0] if reference is not None else _blank_png()
    return (
        PAGE.replace("%CSS_HASH%", hashes[0])
        .replace("%JS_HASH%", hashes[1])
        .replace("%CSS%", STYLE)
        .replace("%SOURCE%", source)
        .replace("%REF%", ref_b64)
        .replace("%JS%", code)
    )


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; base-uri 'none'; form-action 'none'; img-src data:; style-src 'sha256-%CSS_HASH%'; script-src 'sha256-%JS_HASH%'">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>*typesafe logo finder · Search replay</title><style>%CSS%</style></head><body>
<header><strong><svg viewBox="0 0 32 32" width="28" height="28" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="2.5">
<path d="M3 11V3H11M21 3H29V11M29 21V29H21M11 29H3V21"/><circle cx="16" cy="16" r="6"/></svg>
*typesafe <span>/ Search replay</span></strong><small id="model"></small></header>
<main><div class="title"><h1 id="headline"></h1><div id="metrics"></div></div>
<nav aria-label="Search stages"><div id="steps"></div>
<div class="shortcuts"><button id="prev" aria-label="Previous stage">←</button>
<button id="next" aria-label="Next stage">→</button></div></nav>
<div id="catbar" hidden aria-label="Category filter"></div>
<section><div class="map">
<div class="frame"><img id="source" alt="Original search board" src="data:image/png;base64,%SOURCE%">
<svg id="overlay" xmlns="http://www.w3.org/2000/svg" aria-label="Source coordinates"></svg></div>
<div class="caption"><span id="dimensions"></span><span id="cursor">Select a point to inspect</span></div></div>
<aside><small id="stage"></small>
<div class="pair"><figure><img id="ref" alt="Reference symbol" src="data:image/png;base64,%REF%"><figcaption>Reference</figcaption></figure>
<figure><canvas id="zoom" width="384" height="384"></canvas><figcaption id="zoomLabel"></figcaption></figure></div>
<div id="detail" aria-live="polite"></div>
<button id="hide" hidden aria-pressed="false"></button>
<p id="explain"></p><div id="receipts"></div></aside>
</section><div id="strip" aria-label="Recorded regions"></div>
<footer><span>Offline replay · Original pixels</span><span>← → stages &nbsp; / &nbsp; ↑ ↓ regions</span></footer>
</main><script>%JS%</script></body></html>"""

STYLE = """
:root{--paper:#f4f2e8;--mint:#79efbf;--ink:#0e1213;--line:#303939;--soft:#aab6b3;
--mono:ui-monospace,'Cascadia Mono',Consolas,monospace;color-scheme:dark}
*{box-sizing:border-box}body{margin:0;background:var(--ink);color:var(--paper);font:16px 'Segoe UI',Arial,sans-serif}
main,header{max-width:1500px;margin:auto;padding:0 clamp(16px,4vw,68px)}
header,.title,nav,.caption,footer,#detail,.receipt{display:flex;align-items:center;justify-content:space-between;gap:12px}
header{padding-block:24px}strong,#steps,#metrics,.shortcuts{display:flex;align-items:center;gap:10px}
strong{font-size:20px;letter-spacing:-.7px}strong span{color:var(--soft);font-weight:400}
strong svg,h1 span,#cursor,#stage,.vote{color:var(--mint)}
.title{padding:22px 0 34px;border-top:1px solid var(--line);flex-wrap:wrap}
h1{font-weight:550;font-size:clamp(34px,3.8vw,65px);letter-spacing:-.055em;margin:0}
#metrics{gap:clamp(14px,2vw,36px);flex-wrap:wrap;font:20px var(--mono)}
small,figcaption,footer,.caption,#explain{color:var(--soft)}
small{display:block;font:11px var(--mono);text-transform:uppercase;letter-spacing:1.2px;line-height:1.9}
button{color:var(--soft);font:inherit;background:transparent;border:1px solid transparent;cursor:pointer;padding:8px;border-radius:5px}
button:hover,button:focus-visible{color:var(--mint);background:#1e302b}
button:focus-visible{outline:2px solid var(--mint);outline-offset:-2px}
nav{margin-bottom:16px;border-bottom:1px solid var(--line)}
#steps{overflow:auto;gap:0}#steps button{padding:12px 18px 14px;border-radius:0;white-space:nowrap;font-weight:550}
#steps span{font:12px var(--mono);margin-right:8px;opacity:.7}
#steps [aria-pressed=true]{border-bottom:2px solid var(--mint);color:var(--mint)}
.shortcuts{gap:4px}.shortcuts button{font-size:20px;padding:1px 10px;border-color:var(--line)}
#catbar{display:flex;flex-wrap:wrap;gap:8px;margin:-4px 0 14px}#catbar[hidden]{display:none}
#catbar button{display:inline-flex;align-items:center;gap:8px;padding:6px 12px;border:1px solid var(--line);border-radius:999px;font:12px var(--mono);color:var(--paper);background:#161c1d}
#catbar button[aria-pressed=true]{border-color:var(--mint);background:#192e27;color:var(--mint)}
.swatch{width:10px;height:10px;border-radius:50%;display:inline-block}
section{display:grid;grid-template-columns:minmax(0,1fr) clamp(300px,26%,400px);gap:16px;align-items:start}
.map,aside{background:#161c1d;border:1px solid var(--line);border-radius:9px;overflow:hidden}
.map{background:#050808}.frame{position:relative;width:fit-content;margin:auto}
#source{display:block;max-width:100%;max-height:72vh}
#overlay{position:absolute;inset:0;height:100%;width:100%;cursor:crosshair}
.caption,footer{font:12px var(--mono);padding:14px;flex-wrap:wrap}
.caption{border-top:1px solid var(--line);background:#161c1d}
aside{padding:18px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:12px 0 16px}
figure{margin:0}figure>*:first-child{display:block;aspect-ratio:1;width:100%;object-fit:contain;background:#050808;border-radius:5px}
.query-card{display:flex!important;align-items:center;justify-content:center;padding:12px;text-align:center;
font:600 13px/1.4 var(--mono);color:var(--mint);border:1px solid var(--line);word-break:break-word}
figcaption{font-size:13px;margin-top:6px}#detail,.receipt{font:14px var(--mono)}
#explain{font-size:14px;line-height:1.5;margin:10px 0 0}.receipt{border-top:1px solid var(--line);padding-top:10px;margin-top:10px;font-size:12px}
#strip{display:flex;gap:10px;overflow-x:auto;margin-top:14px;padding-bottom:6px}
#strip button{flex:1 0 134px;text-align:left;border-color:var(--line);display:flex;align-items:center;gap:10px;font:14px var(--mono)}
#strip [aria-pressed=true]{color:var(--mint);background:#192e27;border-color:var(--mint)}
#strip canvas{width:48px;height:48px;border-radius:3px}
#hide{width:100%;margin-top:12px;border-color:var(--mint);font-weight:600;font-size:14px;color:var(--mint)}
#hide[aria-pressed=true]{background:var(--mint);color:var(--ink)}
.receipt.selected{color:var(--mint);font-weight:700}
meter{width:40%;height:15px}meter::-webkit-meter-optimum-value{background:var(--mint)}
footer{padding:16px 0;font-size:11px}
@media(max-width:850px){section{grid-template-columns:1fr}#metrics{font-size:16px}#model{font-size:10px}
#steps button{padding:10px;font-size:14px}.shortcuts{display:none}.title{padding:16px 0}
.pair{max-width:320px}#strip{margin-top:10px}#steps span{display:none}strong{font-size:16px}header{padding-block:14px}}
"""

SCRIPT = """
const $ = id => document.getElementById(id), board = $('source'), svg = $('overlay');
const [W,H] = data.size_wh, final = data.box_xywh, calls = data.calls;
const fmt = n => n.toLocaleString('en-US',{maximumFractionDigits:3});
const pair = (x,y) => '('+x+', '+y+')';
const chosen = data.checks.find(c=>c.accepted && String(c.estimate||c.proposal)===String(final));
const size = (w,h) => w+' × '+h+' px';
const center = ([x,y,w,h]) => [x+Math.floor(w/2), y+Math.floor(h/2)];
const stages = [{title:'Source',rows:[],note:'Pick a point on the board for a closer look. Coordinates start at the top left.'}];
function stage(title,rows,note) {if(rows.length) stages.push({title,rows,note})}
stage('Pair',data.initial_pair,'The first two crops did not settle the decision. The search widened.');
const ranked = data.mode==='rank';
const winner = ranked && data.screen.find(r=>String(r.box_xywh)===String(final) &&
    (data.selected_rank==null || r.rank===data.selected_rank));
const rankNote = 'Jev ranks crops by similarity. '+
    (data.screen.some(r=>r.eligible_score!=null)?'A separate location score controls eligibility. ':'')+
    'The top '+data.shortlist_size+' eligible crops face a stroke check on a 64 × 64 canvas.';
stage('Screen',data.screen,ranked?rankNote:'Jev assessed each crop separately. Select a crop to inspect its location.');
if(!data.screen.length || calls.length) stage('Finalists',data.candidates,'The score is the local shape correlation. Each crop shows the source pixels in their original orientation.');
stage('Regions',data.regions,'Tile shading follows Jev’s presence score. The smaller frame shows the predicted symbol.');
stage('Close-ups',data.checks,'Each close-up records a second look. The smaller frame shows the refined location.');
const uncertain = !final, proposal = data.status==='proposal';
const multiMatches = Array.isArray(data.matches) && data.matches.length > 0;
const hasCategories = Array.isArray(data.categories) && data.categories.length >= 2;
const CAT_COLORS = ['#00f0ff','#ff1e8a','#ccff00','#ffb800','#b366ff','#ff5e5b'];
const catColor = idx => CAT_COLORS[Math.abs(idx||0)%CAT_COLORS.length];
let activeCat = -1;
stages.push({title:'Result', rows:multiMatches?data.matches:final?[winner||{box_xywh:final}]:[], note:ranked&&data.screen.length?rankNote:uncertain?
    (data.checks.some(c=>c.accepted)?'Several distinct locations passed verification. The search requires a unique match.':
    'The search returned no location. Earlier stages show the available evidence.'):
    hasCategories?'Verified '+data.matches.length+' matches across '+data.categories.length+' categories. Filter by category pill above or click any match.':
    multiMatches&&data.matches.length>1?'All '+data.matches.length+' matches passed causal deletion verification. Select any numbered match to inspect its show -> hide proof.':
    proposal?'Local proposal only. No Jev decision was requested.':
    calls.length&&!data.fallback?'Box and Choice votes are mapped back to the original board.':
    'The outline shows the returned location in the original image.'});
let step = stages.length-1, active = 0;

function element(tag,parent,text,cls) {
    const el = document.createElement(tag);
    if(text!=null) el.textContent=text;
    if(cls) el.className=cls;
    parent.appendChild(el);
    return el;
}
function stat(label,val) {
    if(val==null) return;
    const metric=element('div',$('metrics'));
    element('small',metric,label); metric.append(val);
}
function receipt(label,value) {
    const row=element('div',$('receipts'),null,'receipt');
    element('span',row,label); element('span',row,value,'vote');
}
function draw(canvas,box,mask,exact=false) {
    const ctx=canvas.getContext('2d'), s=canvas.width;
    const [x,y,w,h]=box||[0,0,W,H], k=s/(Math.max(w,h)*(box&&!exact?1.32:1));
    ctx.clearRect(0,0,s,s);
    ctx.imageSmoothingEnabled=k<3;
    const dx=s/2-(x+w/2)*k,dy=s/2-(y+h/2)*k;
    if(exact) ctx.drawImage(board,x,y,w,h,dx+x*k,dy+y*k,w*k,h*k);
    else ctx.drawImage(board,dx,dy,W*k,H*k);
    if(mask) {
        const [l,t,a,b]=mask;
        ctx.fillStyle=data.mode==='find'?'#808080':'#000'; ctx.fillRect(dx+l*k,dy+t*k,a*k,b*k);
    }
}
function comparison(check,last) {
    const button=$('hide'), charts=[];
    button.hidden=false;
    for(const [label,n] of [['Visible',check.score],['Hidden',check.hidden]]) {
        const row=element('div',$('receipts'),null,'receipt');
        element('span',row,label);
        const meter=element('meter',row); meter.value=n; meter.setAttribute('aria-label',label);
        element('span',row,fmt(n));
        charts.push(row);
    }
    if(check.causal_drop!=null) receipt('Causal drop (show - hide)',fmt(check.causal_drop));
    if(check.overlap!=null) receipt('Coarse vs. refined IoU',fmt(check.overlap));
    if(!last) receipt('Check',check.accepted?'Passed':'Rejected');
    function mask(on) {
        button.setAttribute('aria-pressed',on);
        button.textContent=on?'Restore source pixels':'Hide the predicted region';
        charts.forEach((c,i)=>c.classList.toggle('selected',i===Number(on)));
        const [l,t,w,h]=check.coarse;
        const fillColor=data.mode==='find'?'#808080':'black';
        if(on) {
            shape('rect',{id:'mask',x:l,y:t,width:w,height:h,fill:fillColor,stroke:'#79efbf','stroke-dasharray':'3 2'});
            draw($('zoom'),check.box_xywh,check.coarse,true);
            $('zoomLabel').textContent='Masked control';
        } else {
            $('mask')?.remove();
            draw($('zoom'),check.box_xywh,null,true);
            $('zoomLabel').textContent='Source context';
        }
        $('explain').textContent='Jev scored the same close-up twice. The second view hid the first prediction behind a '+(data.mode==='find'?'neutral gray':'black')+' rectangle.';
    }
    button.onclick=()=>mask(button.getAttribute('aria-pressed')!=='true');
    mask(false);
}
function shape(tag,attrs) {
    const el=document.createElementNS(svg.namespaceURI,tag);
    for (const [a,v] of Object.entries(attrs)) el.setAttribute(a,v);
    el.setAttribute('vector-effect','non-scaling-stroke');
    svg.appendChild(el);
}
function mark(box,selected,score,badge,accent) {
    const [x,y,width,height]=box, rect={x,y,width,height};
    const mint=accent||'#79efbf';
    const ink=selected?mint:(accent||'#fff9e5');
    shape('rect',{...rect,fill:'none',stroke:'#030605','stroke-width':selected?5:3,'stroke-opacity':.75});
    shape('rect',{...rect,fill:mint,'fill-opacity':score==null?0:.32*Math.max(0,score),
                  stroke:ink,'stroke-opacity':selected?1:(accent?.85:.68),'stroke-width':selected?2.5:(accent?1.8:1)});
    if(selected && Math.max(width/W,height/H)<.08) {
        const r=Math.max(Math.hypot(width,height)*.8,Math.min(W,H)*.037);
        const circle={cx:x+width/2,cy:y+height/2,r,fill:'none'};
        shape('circle',{...circle,stroke:'#020808','stroke-width':6});
        shape('circle',{...circle,stroke:mint,'stroke-width':3});
    }
    if(badge) {
        const fs=Math.max(12,Math.round(Math.min(W,H)*0.018));
        const ty=y-4>fs?y-4:Math.min(H-4,y+fs+2);
        const t=document.createElementNS(svg.namespaceURI,'text');
        t.setAttribute('x',Math.max(2,x)); t.setAttribute('y',ty);
        t.setAttribute('fill',ink); t.setAttribute('stroke','#030605');
        t.setAttribute('stroke-width',Math.max(2,Math.round(fs*0.22)));
        t.setAttribute('paint-order','stroke');
        t.setAttribute('font-family','ui-monospace,Consolas,monospace');
        t.setAttribute('font-size',fs); t.setAttribute('font-weight','700');
        t.textContent=badge;
        svg.appendChild(t);
    }
}
function inspect(box,title,location) {
    draw($('zoom'),box);
    $('zoomLabel').textContent=title;
    $('detail').replaceChildren();
    if(box) {
        element('span',$('detail'),pair(...(location||center(box))));
        element('span',$('detail'),size(...box.slice(2)));
    } else $('detail').textContent=size(W,H);
}
function highlight(nodes,index) {
    Array.from(nodes.children).forEach((n,i)=>n.setAttribute('aria-pressed',i===index));
    const on=nodes.children[index];
    if(on) nodes.scrollLeft=on.offsetLeft-nodes.children[0].offsetLeft;
}
function currentRows() {
    const last=step===stages.length-1, rows=stages[step].rows;
    if(last && hasCategories && activeCat>=0)
        return rows.filter(r=>r.category_index===activeCat);
    return rows;
}
function matchBadge(row,idx) {
    if(hasCategories && row && row.category_index!=null)
        return 'C'+(row.category_index+1)+' #'+(row.category_rank||(idx+1));
    return '#'+(idx+1);
}
function select(i) {
    const {title,note}=stages[step], last=step===stages.length-1, rows=currentRows();
    active=i;
    highlight($('strip'),i);
    svg.replaceChildren();
    $('receipts').replaceChildren();
    $('hide').hidden=true;
    $('stage').textContent=title+(rows.length>1?' / '+(i+1)+' of '+rows.length:'');
    $('explain').textContent=rows.length||!hasCategories||activeCat<0?note:'No verified matches for this category.';
    const numbered = last && multiMatches && (rows.length > 1 || hasCategories);
    for(const [j,row] of rows.entries()) if(j!==i)
        mark(row.box_xywh,false,row.score,numbered?matchBadge(row,j):null,hasCategories?catColor(row.category_index):null);
    const row=rows[i], area=row?.box_xywh, focus=row?.proposal||area;
    if(row?.proposal) mark(area,false,row.score);
    if(focus) mark(focus,true,null,numbered?matchBadge(row,i):null,hasCategories?catColor(row.category_index):null);
    inspect(focus,focus?(numbered?'Match '+matchBadge(row,i):'Source crop'):'Full board',last?(row?.center_xy||data.center_xy):null);
    if(!step) {
        if(data.proposals!=null) receipt('Local proposals',fmt(data.proposals));
        if(data.local_ms!=null) receipt('Local search',fmt(data.local_ms)+' ms');
    }
    if(row?.category) receipt('Category',row.category);
    const matchCheck = last && multiMatches && row ? data.checks.find(c=>c.accepted && String(c.estimate||c.proposal)===String(row.box_xywh) && (row.category_index==null || c.category_index==null || c.category_index===row.category_index)) : null;
    const check=last?(matchCheck||chosen):row;
    const hasMask=check?.coarse && check.hidden!=null;
    if(hasMask) comparison(check,last);
    else if(row?.rank!=null) {
        receipt('Jev rank','#'+row.rank+' of '+data.screen.length);
        receipt('Similarity (Noul)',fmt(row.score));
        if(row.eligible_score!=null) receipt('Location eligibility',fmt(row.eligible_score));
        receipt('Stroke mismatch',fmt(row.stroke_distance)+' px · max '+fmt(data.max_distance));
    } else if(row?.score!=null) {
        receipt('Presence',fmt(row.score));
        if(row.hidden!=null) receipt('Hidden',fmt(row.hidden));
        if(row.causal_drop!=null) receipt('Causal drop (show - hide)',fmt(row.causal_drop));
    }
    if(row?.correlation!=null) {
        receipt('Correlation',fmt(row.correlation));
        if(data.votes && title==='Finalists') receipt(data.fallback?'Pre-zoom votes':'Grid votes',data.votes[i]);
    }
    if(last) {
        if(data.decision) receipt('Decision',({
            verified_rank:'Verified match',no_verified_match:'No verified match',ambiguous_rank:'Verified crops tied',
            causal_verified:'Causal deletion verified',causal_verified_all:'All matches causally verified',
            causal_verified_batch:'All categories causally verified',
            causal_veto:'Causal deletion vetoed',overlap_veto:'Geometric overlap vetoed',
            no_coarse_match:'No coarse tile match',ambiguous_match:'Multiple distinct targets',
            clear_pair:'Two-crop check',isolated_match:'One strong match',two_retrievers_and_jev:'Both searches + Jev',no_screen_support:'No strong match'
        })[data.decision]||data.decision);
        if(data.causal_drop!=null && !hasMask && !(row && row.causal_drop!=null)) receipt('Causal drop (show - hide)',fmt(data.causal_drop));
        if(!ranked && !hasMask && !(row && row.score!=null) && data.presence!=null) receipt(data.checks.length?'Peak presence':'Presence',fmt(data.presence));
        if(data.fallback) receipt('Decision stage','Tile search');
    }
    if((last&&!data.fallback)||(title==='Finalists'&&data.fallback)) {
        const win=last?data.candidates.findIndex(c=>String(c.box_xywh)===String(final)):-1;
        if(win>=0 && calls.length && data.votes)
            receipt('Grid votes',data.votes[win]+' / '+(2*calls.length));
        if(win>=0 && data.individual_presence)
            receipt('Individual check',fmt(data.individual_presence[win]));
        calls.forEach((c,k)=>{
            const label=v=>v==null||v>=data.candidates.length?'blank':'#'+(v+1);
            receipt('Grid '+(k+1)+(c.ms==null?'':' · '+c.ms+' ms'),
                    'Box '+label(c.box)+'   Choice '+label(c.choice));
        });
    }
}
function renderCatBar() {
    const bar=$('catbar');
    if(!hasCategories || step!==stages.length-1) { bar.hidden=true; return; }
    bar.hidden=false;
    bar.replaceChildren();
    const mk=(label,idx,color)=>{
        const b=element('button',bar);
        b.setAttribute('aria-pressed',activeCat===idx);
        if(color) { const s=element('span',b,null,'swatch'); s.style.background=color; }
        b.append(label);
        b.onclick=()=>{ activeCat=idx; show(step); };
    };
    mk('ALL · '+data.matches.length,-1,null);
    data.categories.forEach(c=>mk(c.query+' · '+c.count,c.index,catColor(c.index)));
}
function show(index) {
    step=(index+stages.length)%stages.length;
    highlight($('steps'),step);
    renderCatBar();
    $('strip').replaceChildren();
    const rows=currentRows();
    if(step!==stages.length-1 || rows.length>1 || (hasCategories && rows.length>0)) rows.forEach((r,i)=>{
        const b=element('button',$('strip')), preview=element('canvas',b);
        preview.width=preview.height=104;
        draw(preview,r.proposal||r.box_xywh);
        const label=element('div',b), n=r.score??r.correlation;
        element('small',label,hasCategories&&r.category_index!=null?matchBadge(r,i):'#'+(r.rank??(i+1)));
        label.append(n==null?'View':fmt(n));
        b.onclick=()=>select(i);
    });
    select(0);
}
function point(e) {
    const b=svg.getBoundingClientRect();
    return [Math.min(W-1,Math.max(0,Math.floor((e.clientX-b.left)/b.width*W))),
            Math.min(H-1,Math.max(0,Math.floor((e.clientY-b.top)/b.height*H)))];
}
svg.onpointermove=e=>$('cursor').textContent=pair(...point(e));
svg.onpointerleave=()=>$('cursor').textContent='Select a point to inspect';
svg.onclick=e=>{
    const [x,y]=point(e), rows=currentRows();
    const nearest=rows.map((r,i)=>{
        const [l,t,w,h]=r.box_xywh;
        const inside=x>=l&&x<l+w&&y>=t&&y<t+h;
        return {i,d:inside?Math.hypot(x-l-w/2,y-t-h/2):Infinity};
    }).sort((a,b)=>a.d-b.d)[0];
    if(nearest && Number.isFinite(nearest.d)) return select(nearest.i);
    if(step!==0) show(0);
    const s=Math.max(1,Math.ceil(Math.min(W,H)/30));
    const crop=[Math.max(0,x-s),Math.max(0,y-s)];
    crop.push(Math.min(W,x+s+1)-crop[0],Math.min(H,y+s+1)-crop[1]);
    svg.replaceChildren(); mark(crop,true);
    inspect(crop,'Point inspection',[x,y]);
};
function start() {
    if(data.find_query) {
        const refImg=$('ref'), fig=refImg.parentElement;
        const card=document.createElement('div');
        card.className='query-card';
        card.textContent='"'+data.find_query+'"';
        refImg.replaceWith(card);
        fig.querySelector('figcaption').textContent='Target query';
    }
    $('model').textContent=data.model||data.mode;
    $('dimensions').textContent=size(W,H);
    if(hasCategories && multiMatches) {
        $('headline').textContent='Found ';
        element('span',$('headline'),data.matches.length+(data.matches.length===1?' match':' matches')+' · '+data.categories.length+' categories');
    } else if(data.find_all && multiMatches) {
        $('headline').textContent='Found ';
        element('span',$('headline'),data.matches.length+(data.matches.length===1?' match':' matches'));
    } else {
        $('headline').textContent=uncertain?'No confirmed match':proposal?'Proposal at ':'Found at ';
        if(final) element('span',$('headline'),pair(...(data.center_xy||center(final))));
    }
    const m=data.metrics;
    if(data.find_all && data.match_count!=null) stat('Matches',fmt(data.match_count));
    if(hasCategories) stat('Categories',fmt(data.categories.length));
    if(data.search_ms!=null) stat('Search time',fmt(data.search_ms)+' ms');
    if(m.requests!=null) stat('Requests',fmt(m.requests));
    if(m.input_tokens!=null) stat('Input tokens',fmt(m.input_tokens));
    if(m.upload_bytes!=null) stat('Upload',fmt(Math.round(m.upload_bytes/1024))+' KiB');
    if(m.cost_usd!=null) stat('Cost','$'+m.cost_usd);
    if(m.waves!=null) stat('Waves',fmt(m.waves));
    svg.setAttribute('viewBox','0 0 '+W+' '+H);
    stages.forEach((s,i)=>{
        const b=element('button',$('steps'));
        element('span',b,'0'+(i+1)); b.append(s.title);
        b.onclick=()=>show(i);
    });
    $('prev').onclick=()=>show(step-1); $('next').onclick=()=>show(step+1);
    document.addEventListener('keydown',e=>{
        if(e.altKey||e.ctrlKey||e.metaKey) return;
        const n=currentRows().length;
        if(e.key==='ArrowLeft'||e.key==='ArrowRight') show(step+(e.key==='ArrowLeft'?-1:1));
        else if(n>1&&(e.key==='ArrowUp'||e.key==='ArrowDown'))
            select((active+n+(e.key==='ArrowUp'?-1:1))%n);
        else return;
        e.preventDefault();
    });
    show(step);
}
if(board.complete) start(); else board.onload=start;
"""


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("board", "reference", "report", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    if args.output.suffix.lower() != ".html":
        cli.error("Output must be an .html file")
    ref_arg = None if str(args.reference) == "-" else args.reference
    inputs = [p for p in (args.board, ref_arg, args.report) if p is not None]
    if args.output.resolve() in (p.resolve() for p in inputs):
        cli.error("Refusing to overwrite an input")
    try:
        result = json.loads(args.report.read_text(encoding="utf-8"))
        args.output.write_text(
            render(args.board, ref_arg, result), encoding="utf-8", newline="\n"
        )
    except (ValueError, KeyError, OSError, TypeError) as exc:
        cli.error(str(exc))
