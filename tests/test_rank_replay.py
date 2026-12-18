"""Check the public replay boundary for ranked searches."""

import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

import numpy as np

from jev_finder import jev, replay

ROOT = Path(__file__).resolve().parents[1]
LOGO = ROOT / "assets/typesafeLogo.png"


def ranked():
    return {
        "mode": "rank",
        "decision": "verified_rank",
        "max_distance": 4.0,
        "shortlist_size": 3,
        "selected_rank": 2,
        "box_xywh": [12, 24, 32, 32],
        "where": "private location prompt",
        "screen": [
            {
                "box_xywh": [12, 24, 32, 32],
                "rank": 2,
                "score": 0.18,
                "stroke_distance": 2.5,
                "eligible_score": 0.9,
                "constraint": "private location prompt",
            },
            {
                "box_xywh": [72, 24, 32, 32],
                "rank": 1,
                "score": 0.93,
                "stroke_distance": 7.0,
                "eligible_score": 0.0,
            },
        ],
    }


class RankReplayTests(unittest.TestCase):
    def test_replay_orders_by_jev_rank_and_preserves_the_verified_winner(self):
        report = ranked()
        html = replay.render(LOGO, LOGO, report)
        self.assertNotIn("private location prompt", html)
        data, _ = json.JSONDecoder().raw_decode(html.split("const data=", 1)[1])
        first, second = data["screen"]
        self.assertEqual([first["rank"], second["rank"]], [1, 2])
        self.assertEqual(first["eligible_score"], 0.0)
        self.assertEqual(data["selected_rank"], second["rank"])
        self.assertEqual(data["box_xywh"], second["box_xywh"])
        self.assertEqual(second["score"], 0.18)
        self.assertEqual(second["stroke_distance"], 2.5)
        self.assertEqual(data["max_distance"], 4.0)
        self.assertEqual(data["shortlist_size"], 3)
        self.assertEqual(report["screen"][0]["rank"], 2)

    def test_abstentions_preserve_evidence_without_inventing_eligibility(self):
        for decision in ("ambiguous_rank", "no_verified_match"):
            report = dict(ranked(), decision=decision, box_xywh=None)
            del report["selected_rank"]
            for row in report["screen"]:
                del row["eligible_score"]
            data = replay.evidence(report)
            self.assertEqual(data["decision"], decision)
            self.assertIsNone(data["selected_rank"])
            self.assertNotIn("eligible_score", data["screen"][0])

    def test_existing_screen_keeps_proposal_order_and_original_fields(self):
        data = replay.evidence(dict(ranked(), mode="hybrid"))
        self.assertEqual([row["score"] for row in data["screen"]], [0.18, 0.93])
        self.assertNotIn("max_distance", data)
        self.assertNotIn("rank", data["screen"][0])

    def test_rank_replay_preserves_where_routing_context_scores_and_comparative_odds(self):
        report = {
            **ranked(),
            "status": "found",
            "decision": "verified_comparative",
            "model": "jev-1.16.0",
            "context_mode": "visual_context",
            "eligible_count": 1,
            "verified_visual_count": 2,
            "where_routing": {
                "needs_visual": 0.92,
                "needs_position": 0.81,
                "active_gates": ["visual_context", "board_position"],
            },
            "comparative": {
                "accepted": True,
                "selected_index": 0,
                "top_index": 0,
                "finalist_indices": [0, 1],
                "passes": 2,
                "p_best": 0.62,
                "p_second": 0.14,
                "p_none": 0.18,
                "margin_vs_none": 0.44,
                "none_ratio": 3.4444,
                "margin_vs_second": 0.48,
                "p_any_exact": 0.85,
                "grade_mean": 2.4,
                "min_mad_confidence": 0.72,
                "reasons": [],
            },
            "metrics": {"requests": 3, "input_tokens": 4200, "waves": 2},
        }
        report["screen"][0].update(
            {
                "visual_context_score": 0.94,
                "position_score": 0.90,
                "position": "top left",
                "board_position": {
                    "quadrant": "top left",
                    "region": "top left",
                    "x_pct": 12.5,
                    "y_pct": 18.0,
                },
                "context_box_xywh": [0, 0, 64, 64],
            }
        )
        # Default render keeps raw `where` private while exposing all structured routing & comparative data
        html = replay.render(LOGO, LOGO, report)
        self.assertNotIn("private location prompt", html)
        data, _ = json.JSONDecoder().raw_decode(html.split("const data=", 1)[1])
        self.assertEqual(data["epistemic_status"], "verified")
        self.assertEqual(data["context_mode"], "visual_context")
        self.assertEqual(data["eligible_count"], 1)
        self.assertEqual(data["verified_visual_count"], 2)
        self.assertEqual(data["where_routing"]["active_gates"], ["visual_context", "board_position"])
        self.assertEqual(data["comparative"]["margin_vs_none"], 0.44)
        self.assertEqual(data["comparative"]["none_ratio"], 3.4444)
        self.assertEqual(data["comparative"]["selected_index"], 1)
        self.assertEqual(data["comparative"]["top_index"], 1)
        self.assertEqual(data["comparative"]["finalist_indices"], [1, 0])
        self.assertEqual(data["metrics"]["cost_usd"], jev.estimate_cost_usd(4200, model="jev-1.16.0"))
        winner_row = data["screen"][1]
        self.assertEqual(winner_row["visual_context_score"], 0.94)
        self.assertEqual(winner_row["position_score"], 0.90)
        self.assertEqual(winner_row["position"], "top left")
        self.assertEqual(winner_row["board_position"]["quadrant"], "top left")
        self.assertEqual(winner_row["context_box_xywh"], [0, 0, 64, 64])
        # Explicit opt-in includes `where`
        opt_in = replay.evidence(report, include_where=True)
        self.assertEqual(opt_in["where"], "private location prompt")

    def test_toys_batch_zero_hit_category_clears_mask_and_never_leaks_winner_proof_in_node_dom(self):
        node = shutil.which("node")
        self.assertIsNotNone(node, "Node.js is required to execute replay DOM regression tests")
        assert node is not None

        toys = json.loads((ROOT / "example/toys_batch.json").read_bytes())
        w, h = toys["size_wh"]
        board = np.zeros((h, w, 3), dtype=np.uint8)
        html = replay.render(board, None, toys)

        script_match = re.search(r"<script>(.*)</script>", html, re.DOTALL)
        self.assertIsNotNone(script_match)
        assert script_match is not None
        replay_js = script_match.group(1)

        harness = r"""
const fs = require('fs');
const vm = require('vm');
const replayCode = fs.readFileSync(0, 'utf8');

class ClassList {
  constructor() { this.set = new Set(); }
  toggle(cls, force) {
    if (force === undefined) {
      if (this.set.has(cls)) { this.set.delete(cls); return false; }
      this.set.add(cls); return true;
    }
    if (force) this.set.add(cls); else this.set.delete(cls);
    return Boolean(force);
  }
  contains(cls) { return this.set.has(cls); }
}

class FakeNode {
  constructor(tag, id = null, ns = null) {
    this.tagName = tag.toUpperCase();
    this.id = id;
    this.namespaceURI = ns;
    this.children = [];
    this.parentElement = null;
    this.attrs = {};
    this.style = {};
    this.classList = new ClassList();
    this.className = '';
    this.hidden = false;
    this.disabled = false;
    this.onclick = null;
    this.onpointermove = null;
    this.onpointerleave = null;
    this.onload = null;
    this.complete = true;
    this.naturalWidth = 100;
    this.naturalHeight = 100;
    this.width = 384;
    this.height = 384;
    this.offsetLeft = 0;
    this.scrollLeft = 0;
    this.value = 0;
    this._text = '';
    this._parts = [];
  }
  set textContent(v) {
    this._text = String(v ?? '');
    this._parts = [this._text];
    this.children = [];
  }
  get textContent() {
    if (this._parts.length) return this._parts.join('');
    return this._text;
  }
  appendChild(child) {
    child.parentElement = this;
    this.children.push(child);
    this._parts.push(child);
    return child;
  }
  append(...items) {
    for (const item of items) {
      if (typeof item === 'string' || typeof item === 'number') {
        this._parts.push(String(item));
      } else if (item) {
        this.appendChild(item);
      }
    }
  }
  replaceChildren(...items) {
    this.children = [];
    this._parts = [];
    this._text = '';
    this.append(...items);
  }
  replaceWith(node) {
    if (!this.parentElement) return;
    const p = this.parentElement;
    const idx = p.children.indexOf(this);
    if (idx >= 0) {
      node.parentElement = p;
      p.children[idx] = node;
    }
  }
  remove() {
    if (!this.parentElement) return;
    const p = this.parentElement;
    const idx = p.children.indexOf(this);
    if (idx >= 0) p.children.splice(idx, 1);
  }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
  querySelector(sel) {
    return this.children.find(c => c.tagName.toLowerCase() === sel.toLowerCase()) || new FakeNode(sel);
  }
  getBoundingClientRect() { return { left: 0, top: 0, width: 1000, height: 1000 }; }
  getContext() {
    return {
      clearRect() {},
      save() {},
      restore() {},
      beginPath() {},
      rect() {},
      clip() {},
      drawImage() {},
      fillRect() {},
      imageSmoothingEnabled: true,
      fillStyle: '',
    };
  }
}

function collectText(node) {
  if (typeof node === 'string') return node;
  if (!node) return '';
  if (node._parts && node._parts.length) {
    return node._parts.map(collectText).join(' ');
  }
  if (node.children && node.children.length) {
    return node.children.map(collectText).join(' ');
  }
  return node._text || '';
}

const byId = new Map();
function makeEl(tag, id, ns = null) {
  const el = new FakeNode(tag, id, ns);
  if (id) byId.set(id, el);
  return el;
}

const fig = makeEl('figure', null);
const refImg = makeEl('img', 'ref');
const figCap = makeEl('figcaption', null);
fig.appendChild(refImg);
fig.appendChild(figCap);

makeEl('img', 'source');
makeEl('svg', 'overlay', 'http://www.w3.org/2000/svg');
makeEl('small', 'model');
makeEl('h1', 'headline');
makeEl('div', 'metrics');
makeEl('div', 'banner');
makeEl('div', 'steps');
makeEl('button', 'prev');
makeEl('button', 'next');
makeEl('div', 'catbar');
makeEl('span', 'dimensions');
makeEl('span', 'cursor');
makeEl('small', 'stage');
makeEl('canvas', 'zoom');
makeEl('figcaption', 'zoomLabel');
makeEl('div', 'detail');
makeEl('button', 'hide');
makeEl('p', 'explain');
makeEl('div', 'receipts');
makeEl('div', 'strip');
makeEl('span', 'footerNote');

const sandbox = {
  console,
  setTimeout,
  clearTimeout,
  window: { requestAnimationFrame: fn => fn() },
  Image: class FakeImage {
    constructor() { this.complete = true; this.naturalWidth = 64; this.naturalHeight = 64; }
  },
  document: {
    getElementById(id) {
      if (byId.has(id)) return byId.get(id);
      for (const node of byId.values()) {
        const hit = node.children.find(c => c.id === id);
        if (hit) return hit;
      }
      return null;
    },
    createElement(tag) { return new FakeNode(tag); },
    createElementNS(ns, tag) { return new FakeNode(tag, null, ns); },
    addEventListener() {},
  },
};

vm.runInNewContext(replayCode, sandbox);

const catbar = byId.get('catbar');
const hideBtn = byId.get('hide');
const receiptsEl = byId.get('receipts');
const explainEl = byId.get('explain');

const initialReceipts = collectText(receiptsEl);
const initialHideHidden = hideBtn.hidden;
const initialHideDisabled = hideBtn.disabled;

const busBtn = catbar.children.find(b => collectText(b).includes('bright yellow school bus'));
if (!busBtn) throw new Error('Could not find bright yellow school bus category button');
busBtn.onclick();

const busState = {
  hideHidden: hideBtn.hidden,
  hideDisabled: hideBtn.disabled,
  hideOnclickNull: hideBtn.onclick === null,
  hideAriaPressed: hideBtn.getAttribute('aria-pressed'),
  explain: collectText(explainEl),
  receipts: collectText(receiptsEl),
  stripCount: byId.get('strip').children.length,
};

const octoBtn = catbar.children.find(b => collectText(b).includes('octopus'));
if (!octoBtn) throw new Error('Could not find octopus category button');
octoBtn.onclick();

const octoState = {
  hideHidden: hideBtn.hidden,
  hideDisabled: hideBtn.disabled,
  receipts: collectText(receiptsEl),
};

console.log(JSON.stringify({ initialReceipts, initialHideHidden, initialHideDisabled, busState, octoState }));
"""
        proc = subprocess.run(
            [node, "-e", harness],
            input=replay_js,
            text=True,
            encoding="utf-8",
            capture_output=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = json.loads(proc.stdout)

        # Initial ALL view shows octopus primary winner with mask enabled.
        self.assertFalse(out["initialHideHidden"])
        self.assertFalse(out["initialHideDisabled"])
        self.assertIn("0.92", out["initialReceipts"])

        # Zero-hit category ("bright yellow school bus") MUST clear mask & NEVER leak octopus proof!
        bus = out["busState"]
        self.assertTrue(bus["hideHidden"])
        self.assertTrue(bus["hideDisabled"])
        self.assertTrue(bus["hideOnclickNull"])
        self.assertEqual(bus["hideAriaPressed"], "false")
        self.assertEqual(bus["stripCount"], 0)
        self.assertEqual(bus["explain"], "No verified matches for this category.")
        self.assertIn("bright yellow school bus", bus["receipts"])
        self.assertIn("no_match", bus["receipts"])
        self.assertIn("0.18", bus["receipts"])
        for leaked in ("0.92", "0.02", "0.9", "Visible", "Hidden", "Causal drop", "All categories causally verified"):
            self.assertNotIn(leaked, bus["receipts"], f"Leaked winner receipt token {leaked!r}: {bus['receipts']}")

        # Selecting octopus afterwards restores its causal proof and mask control cleanly.
        octo = out["octoState"]
        self.assertFalse(octo["hideHidden"])
        self.assertFalse(octo["hideDisabled"])
        self.assertIn("0.92", octo["receipts"])
        self.assertIn("0.02", octo["receipts"])
        self.assertIn("0.9", octo["receipts"])

    def test_replay_dom_displays_paired_shifted_view_relocation_evidence(self):
        node = shutil.which("node")
        self.assertIsNotNone(node, "Node.js is required to execute replay DOM regression tests")
        assert node is not None

        reloc_records = [
            {
                "region": [10, 20, 120, 120],
                "proposal": [40, 50, 32, 32],
                "overlap": 0.72,
                "show": 0.91,
                "hide": 0.04,
                "detail": 0.86,
            },
            {
                "region": [18, 28, 120, 120],
                "proposal": [41, 49, 32, 32],
                "overlap": 0.68,
                "show": 0.88,
                "hide": 0.05,
                "detail": 0.81,
            },
        ]
        board = np.zeros((256, 256, 3), dtype=np.uint8)
        report = {
            "mode": "find",
            "find_query": "target badge",
            "status": "found",
            "decision": "causal_verified",
            "size_wh": [256, 256],
            "box_xywh": [40, 50, 32, 32],
            "matches": [
                {
                    "box_xywh": [40, 50, 32, 32],
                    "score": 0.91,
                    "hidden": 0.04,
                    "causal_drop": 0.87,
                    "overlap": 0.72,
                    "verification_method": "relocated",
                    "relocations": reloc_records,
                }
            ],
            "checks": [
                {
                    "box_xywh": [10, 20, 120, 120],
                    "coarse": [38, 48, 36, 36],
                    "proposal": [40, 50, 32, 32],
                    "estimate": [40, 50, 32, 32],
                    "score": 0.91,
                    "hidden": 0.04,
                    "causal_drop": 0.87,
                    "overlap": 0.72,
                    "accepted": True,
                    "verification_method": "relocated",
                    "relocations": reloc_records,
                }
            ],
        }
        html = replay.render(board, None, report)
        script_match = re.search(r"<script>(.*)</script>", html, re.DOTALL)
        self.assertIsNotNone(script_match)
        assert script_match is not None

        harness = r"""
const fs = require('fs');
const vm = require('vm');
const replayCode = fs.readFileSync(0, 'utf8');
class ClassList { constructor(){this.s=new Set();} toggle(c,f){f===undefined?(this.s.has(c)?this.s.delete(c):this.s.add(c)):(f?this.s.add(c):this.s.delete(c));} }
class FakeNode {
  constructor(tag, id=null, ns=null){
    this.tagName=tag.toUpperCase(); this.id=id; this.namespaceURI=ns;
    this.children=[]; this.parentElement=null; this.attrs={}; this.style={};
    this.classList=new ClassList(); this.className=''; this.hidden=false; this.disabled=false;
    this.complete=true; this.naturalWidth=256; this.naturalHeight=256; this.width=384; this.height=384;
    this.offsetLeft=0; this.scrollLeft=0; this._parts=[]; this._text='';
  }
  set textContent(v){ this._text=String(v??''); this._parts=[this._text]; this.children=[]; }
  get textContent(){ return this._parts.length ? this._parts.join('') : this._text; }
  appendChild(c){ c.parentElement=this; this.children.push(c); this._parts.push(c); return c; }
  append(...xs){ for(const x of xs){ if(typeof x==='string'||typeof x==='number') this._parts.push(String(x)); else if(x) this.appendChild(x); } }
  replaceChildren(...xs){ this.children=[]; this._parts=[]; this._text=''; this.append(...xs); }
  replaceWith(n){ if(!this.parentElement) return; const i=this.parentElement.children.indexOf(this); if(i>=0){ n.parentElement=this.parentElement; this.parentElement.children[i]=n; } }
  remove(){ if(!this.parentElement) return; const i=this.parentElement.children.indexOf(this); if(i>=0) this.parentElement.children.splice(i,1); }
  setAttribute(k,v){ this.attrs[k]=String(v); }
  getAttribute(k){ return k in this.attrs ? this.attrs[k] : null; }
  querySelector(s){ return this.children.find(c=>c.tagName.toLowerCase()===s.toLowerCase()) || new FakeNode(s); }
  getContext(){ return { clearRect(){}, save(){}, restore(){}, beginPath(){}, rect(){}, clip(){}, drawImage(){}, fillRect(){} }; }
}
const collect = n => typeof n==='string' ? n : !n ? '' : n._parts.length ? n._parts.map(collect).join(' ') : n._text;
const byId = new Map();
const mk = (t,id,ns=null) => { const e=new FakeNode(t,id,ns); if(id) byId.set(id,e); return e; };
const fig=mk('figure',null); fig.appendChild(mk('img','ref')); fig.appendChild(mk('figcaption',null));
for(const [t,id,ns] of [['img','source'],['svg','overlay','http://www.w3.org/2000/svg'],['small','model'],['h1','headline'],['div','metrics'],['div','banner'],['div','steps'],['button','prev'],['button','next'],['div','catbar'],['span','dimensions'],['span','cursor'],['small','stage'],['canvas','zoom'],['figcaption','zoomLabel'],['div','detail'],['button','hide'],['p','explain'],['div','receipts'],['div','strip'],['span','footerNote']]) mk(t,id,ns);
vm.runInNewContext(replayCode, {
  console, setTimeout, clearTimeout, window:{requestAnimationFrame:fn=>fn()},
  Image: class { constructor(){ this.complete=true; this.naturalWidth=64; this.naturalHeight=64; } },
  document: { getElementById:id=>byId.get(id)||null, createElement:t=>new FakeNode(t), createElementNS:(ns,t)=>new FakeNode(t,null,ns), addEventListener(){} },
});
console.log(collect(byId.get('receipts')));
"""
        proc = subprocess.run(
            [node, "-e", harness],
            input=script_match.group(1),
            text=True,
            encoding="utf-8",
            capture_output=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        receipts_text = proc.stdout
        self.assertIn("Shifted view #1", receipts_text)
        self.assertIn("[10,20,120,120]", receipts_text)
        self.assertIn("show 0.91 -> hide 0.04", receipts_text)
        self.assertIn("detail 0.86", receipts_text)
        self.assertIn("IoU 0.72", receipts_text)
        self.assertIn("Shifted view #2", receipts_text)
        self.assertIn("[18,28,120,120]", receipts_text)
        self.assertIn("show 0.88 -> hide 0.05", receipts_text)
        self.assertIn("detail 0.81", receipts_text)

    def test_sparse_rank_replay_null_score_and_missing_stroke_distance_safe_in_node_dom(self):
        node = shutil.which("node")
        self.assertIsNotNone(node, "Node.js is required to execute replay DOM regression tests")
        assert node is not None

        harness = r"""
const fs = require('fs');
const vm = require('vm');
const replayCode = fs.readFileSync(0, 'utf8');
class ClassList { constructor(){this.s=new Set();} toggle(c,f){f===undefined?(this.s.has(c)?this.s.delete(c):this.s.add(c)):(f?this.s.add(c):this.s.delete(c));} }
class FakeNode {
  constructor(tag, id=null, ns=null){
    this.tagName=tag.toUpperCase(); this.id=id; this.namespaceURI=ns;
    this.children=[]; this.parentElement=null; this.attrs={}; this.style={};
    this.classList=new ClassList(); this.className=''; this.hidden=false; this.disabled=false;
    this.complete=true; this.naturalWidth=128; this.naturalHeight=128; this.width=384; this.height=384;
    this.offsetLeft=0; this.scrollLeft=0; this._parts=[]; this._text='';
  }
  set textContent(v){ this._text=String(v??''); this._parts=[this._text]; this.children=[]; }
  get textContent(){ return this._parts.length ? this._parts.join('') : this._text; }
  appendChild(c){ c.parentElement=this; this.children.push(c); this._parts.push(c); return c; }
  append(...xs){ for(const x of xs){ if(typeof x==='string'||typeof x==='number') this._parts.push(String(x)); else if(x) this.appendChild(x); } }
  replaceChildren(...xs){ this.children=[]; this._parts=[]; this._text=''; this.append(...xs); }
  replaceWith(n){ if(!this.parentElement) return; const i=this.parentElement.children.indexOf(this); if(i>=0){ n.parentElement=this.parentElement; this.parentElement.children[i]=n; } }
  remove(){ if(!this.parentElement) return; const i=this.parentElement.children.indexOf(this); if(i>=0) this.parentElement.children.splice(i,1); }
  setAttribute(k,v){ this.attrs[k]=String(v); }
  getAttribute(k){ return k in this.attrs ? this.attrs[k] : null; }
  querySelector(s){ return this.children.find(c=>c.tagName.toLowerCase()===s.toLowerCase()) || new FakeNode(s); }
  getContext(){ return { clearRect(){}, save(){}, restore(){}, beginPath(){}, rect(){}, clip(){}, drawImage(){}, fillRect(){} }; }
}
const collect = n => typeof n==='string' ? n : !n ? '' : n._parts.length ? n._parts.map(collect).join(' ') : n._text;
const byId = new Map();
const mk = (t,id,ns=null) => { const e=new FakeNode(t,id,ns); if(id) byId.set(id,e); return e; };
const fig=mk('figure',null); fig.appendChild(mk('img','ref')); fig.appendChild(mk('figcaption',null));
for(const [t,id,ns] of [['img','source'],['svg','overlay','http://www.w3.org/2000/svg'],['small','model'],['h1','headline'],['div','metrics'],['div','banner'],['div','steps'],['button','prev'],['button','next'],['div','catbar'],['span','dimensions'],['span','cursor'],['small','stage'],['canvas','zoom'],['figcaption','zoomLabel'],['div','detail'],['button','hide'],['p','explain'],['div','receipts'],['div','strip'],['span','footerNote']]) mk(t,id,ns);
vm.runInNewContext(replayCode, {
  console, setTimeout, clearTimeout, window:{requestAnimationFrame:fn=>fn()},
  Image: class { constructor(){ this.complete=true; this.naturalWidth=64; this.naturalHeight=64; } },
  document: { getElementById:id=>byId.get(id)||null, createElement:t=>new FakeNode(t), createElementNS:(ns,t)=>new FakeNode(t,null,ns), addEventListener(){} },
});
console.log(JSON.stringify({
  receipts: collect(byId.get('receipts')),
  explain: collect(byId.get('explain')),
  headline: collect(byId.get('headline')),
}));
"""

        board = np.zeros((128, 128, 3), dtype=np.uint8)

        # Case 1: score is null, stroke_distance omitted, max_distance omitted, shortlist_size omitted
        sparse_null_score = {
            "mode": "rank",
            "status": "found",
            "decision": "verified_rank",
            "match_kind": "rank",
            "size_wh": [128, 128],
            "box_xywh": [16, 20, 32, 32],
            "selected_rank": 1,
            "screen": [
                {
                    "box_xywh": [16, 20, 32, 32],
                    "rank": 1,
                    "score": None,
                    "match_kind": "rank",
                }
            ],
        }
        html1 = replay.render(board, LOGO, sparse_null_score)
        script1 = re.search(r"<script>(.*)</script>", html1, re.DOTALL)
        self.assertIsNotNone(script1)
        assert script1 is not None
        proc1 = subprocess.run(
            [node, "-e", harness],
            input=script1.group(1),
            text=True,
            encoding="utf-8",
            capture_output=True,
            check=False,
        )
        self.assertEqual(proc1.returncode, 0, proc1.stderr)
        out1 = json.loads(proc1.stdout)
        self.assertIn("Jev rank #1 of 1", out1["receipts"])
        self.assertIn("Similarity (Noul) —", out1["receipts"])
        self.assertNotIn("Stroke mismatch", out1["receipts"])
        self.assertNotIn("null", out1["receipts"].lower())
        self.assertNotIn("null", out1["explain"].lower())

        # Case 2: stroke_distance present, max_distance missing (None)
        missing_max_dist = {
            "mode": "rank",
            "status": "found",
            "decision": "verified_rank",
            "size_wh": [128, 128],
            "box_xywh": [16, 20, 32, 32],
            "selected_rank": 1,
            "screen": [
                {
                    "box_xywh": [16, 20, 32, 32],
                    "rank": 1,
                    "score": 0.74,
                    "stroke_distance": 1.9,
                }
            ],
        }
        html2 = replay.render(board, LOGO, missing_max_dist)
        script2 = re.search(r"<script>(.*)</script>", html2, re.DOTALL)
        self.assertIsNotNone(script2)
        assert script2 is not None
        proc2 = subprocess.run(
            [node, "-e", harness],
            input=script2.group(1),
            text=True,
            encoding="utf-8",
            capture_output=True,
            check=False,
        )
        self.assertEqual(proc2.returncode, 0, proc2.stderr)
        out2 = json.loads(proc2.stdout)
        self.assertIn("Stroke mismatch 1.9 px", out2["receipts"])
        self.assertNotIn("max null", out2["receipts"])
        self.assertNotIn("max —", out2["receipts"])

    def test_legacy_receipt_without_board_sha256_renders_unverified_notice_in_node_dom(self):
        node = shutil.which("node")
        self.assertIsNotNone(node, "Node.js is required to execute replay DOM regression tests")
        assert node is not None

        board = np.zeros((128, 128, 3), dtype=np.uint8)
        legacy = {
            "mode": "rank",
            "status": "found",
            "decision": "verified_rank",
            "size_wh": [128, 128],
            "box_xywh": [16, 20, 32, 32],
            "selected_rank": 1,
            "screen": [
                {
                    "box_xywh": [16, 20, 32, 32],
                    "rank": 1,
                    "score": 0.81,
                    "stroke_distance": 1.8,
                }
            ],
        }
        html = replay.render(board, LOGO, legacy)
        data, _ = json.JSONDecoder().raw_decode(html.split("const data=", 1)[1])
        self.assertIsNone(data["board_sha256"])
        self.assertFalse(data["board_sha256_verified"])
        self.assertTrue(data["observed_board_sha256"])

        script_match = re.search(r"<script>(.*)</script>", html, re.DOTALL)
        self.assertIsNotNone(script_match)
        assert script_match is not None

        harness = r"""
const fs = require('fs');
const vm = require('vm');
const replayCode = fs.readFileSync(0, 'utf8');
class ClassList { constructor(){this.s=new Set();} toggle(c,f){f===undefined?(this.s.has(c)?this.s.delete(c):this.s.add(c)):(f?this.s.add(c):this.s.delete(c));} }
class FakeNode {
  constructor(tag, id=null, ns=null){
    this.tagName=tag.toUpperCase(); this.id=id; this.namespaceURI=ns;
    this.children=[]; this.parentElement=null; this.attrs={}; this.style={};
    this.classList=new ClassList(); this.className=''; this.hidden=true; this.disabled=false;
    this.complete=true; this.naturalWidth=128; this.naturalHeight=128; this.width=384; this.height=384;
    this.offsetLeft=0; this.scrollLeft=0; this._parts=[]; this._text='';
  }
  set textContent(v){ this._text=String(v??''); this._parts=[this._text]; this.children=[]; }
  get textContent(){ return this._parts.length ? this._parts.join('') : this._text; }
  appendChild(c){ c.parentElement=this; this.children.push(c); this._parts.push(c); return c; }
  append(...xs){ for(const x of xs){ if(typeof x==='string'||typeof x==='number') this._parts.push(String(x)); else if(x) this.appendChild(x); } }
  replaceChildren(...xs){ this.children=[]; this._parts=[]; this._text=''; this.append(...xs); }
  replaceWith(n){ if(!this.parentElement) return; const i=this.parentElement.children.indexOf(this); if(i>=0){ n.parentElement=this.parentElement; this.parentElement.children[i]=n; } }
  remove(){ if(!this.parentElement) return; const i=this.parentElement.children.indexOf(this); if(i>=0) this.parentElement.children.splice(i,1); }
  setAttribute(k,v){ this.attrs[k]=String(v); }
  getAttribute(k){ return k in this.attrs ? this.attrs[k] : null; }
  querySelector(s){ return this.children.find(c=>c.tagName.toLowerCase()===s.toLowerCase()) || new FakeNode(s); }
  getContext(){ return { clearRect(){}, save(){}, restore(){}, beginPath(){}, rect(){}, clip(){}, drawImage(){}, fillRect(){} }; }
}
const collect = n => typeof n==='string' ? n : !n ? '' : n._parts.length ? n._parts.map(collect).join(' ') : n._text;
const byId = new Map();
const mk = (t,id,ns=null) => { const e=new FakeNode(t,id,ns); if(id) byId.set(id,e); return e; };
const fig=mk('figure',null); fig.appendChild(mk('img','ref')); fig.appendChild(mk('figcaption',null));
for(const [t,id,ns] of [['img','source'],['svg','overlay','http://www.w3.org/2000/svg'],['small','model'],['h1','headline'],['div','metrics'],['div','banner'],['div','steps'],['button','prev'],['button','next'],['div','catbar'],['span','dimensions'],['span','cursor'],['small','stage'],['canvas','zoom'],['figcaption','zoomLabel'],['div','detail'],['button','hide'],['p','explain'],['div','receipts'],['div','strip'],['span','footerNote']]) mk(t,id,ns);
vm.runInNewContext(replayCode, {
  console, setTimeout, clearTimeout, window:{requestAnimationFrame:fn=>fn()},
  Image: class { constructor(){ this.complete=true; this.naturalWidth=64; this.naturalHeight=64; } },
  document: { getElementById:id=>byId.get(id)||null, createElement:t=>new FakeNode(t), createElementNS:(ns,t)=>new FakeNode(t,null,ns), addEventListener(){} },
});
const bannerEl = byId.get('banner');
const stepsEl = byId.get('steps');
// Navigate to step 0 (Source) to inspect Board SHA-256 receipt as well.
stepsEl.children[0].onclick();
console.log(JSON.stringify({
  bannerHidden: bannerEl.hidden,
  bannerText: collect(bannerEl),
  sourceReceipts: collect(byId.get('receipts')),
}));
"""
        proc = subprocess.run(
            [node, "-e", harness],
            input=script_match.group(1),
            text=True,
            encoding="utf-8",
            capture_output=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = json.loads(proc.stdout)
        self.assertFalse(out["bannerHidden"])
        self.assertIn("Unverified legacy receipt (no recorded board SHA-256)", out["bannerText"])
        self.assertIn("Unverified legacy receipt (no recorded board SHA-256)", out["sourceReceipts"])

    def test_replay_dom_picks_canonical_winning_check_metrics_and_mask(self):
        node = shutil.which("node")
        self.assertIsNotNone(node, "Node.js is required to execute replay DOM regression tests")
        assert node is not None

        harness = r"""
const fs = require('fs');
const vm = require('vm');
const replayCode = fs.readFileSync(0, 'utf8');
class ClassList { constructor(){this.s=new Set();} toggle(c,f){f===undefined?(this.s.has(c)?this.s.delete(c):this.s.add(c)):(f?this.s.add(c):this.s.delete(c));} }
const byId = new Map();
class FakeNode {
  constructor(tag, id=null, ns=null){
    this.tagName=tag.toUpperCase(); this.id=id; this.namespaceURI=ns;
    this.children=[]; this.parentElement=null; this.attrs={}; this.style={};
    this.classList=new ClassList(); this.className=''; this.hidden=false; this.disabled=false;
    this.complete=true; this.naturalWidth=256; this.naturalHeight=256; this.width=384; this.height=384;
    this.offsetLeft=0; this.scrollLeft=0; this._parts=[]; this._text='';
  }
  set textContent(v){ this._text=String(v??''); this._parts=[this._text]; this.children=[]; }
  get textContent(){ return this._parts.length ? this._parts.join('') : this._text; }
  appendChild(c){ c.parentElement=this; this.children.push(c); this._parts.push(c); return c; }
  append(...xs){ for(const x of xs){ if(typeof x==='string'||typeof x==='number') this._parts.push(String(x)); else if(x) this.appendChild(x); } }
  replaceChildren(...xs){ for(const c of this.children){ if(c && c.attrs && c.attrs.id) byId.delete(c.attrs.id); } this.children=[]; this._parts=[]; this._text=''; this.append(...xs); }
  replaceWith(n){ if(!this.parentElement) return; const i=this.parentElement.children.indexOf(this); if(i>=0){ n.parentElement=this.parentElement; this.parentElement.children[i]=n; } }
  remove(){ if(this.attrs && this.attrs.id) byId.delete(this.attrs.id); if(!this.parentElement) return; const i=this.parentElement.children.indexOf(this); if(i>=0) this.parentElement.children.splice(i,1); }
  setAttribute(k,v){ this.attrs[k]=String(v); if(k==='id'){ this.id=String(v); byId.set(this.id, this); } }
  getAttribute(k){ return k in this.attrs ? this.attrs[k] : null; }
  querySelector(s){ return this.children.find(c=>c.tagName.toLowerCase()===s.toLowerCase()) || new FakeNode(s); }
  getContext(){ return { clearRect(){}, save(){}, restore(){}, beginPath(){}, rect(){}, clip(){}, drawImage(){}, fillRect(){} }; }
}
const collect = n => typeof n==='string' ? n : !n ? '' : n._parts.length ? n._parts.map(collect).join(' ') : n._text;
const mk = (t,id,ns=null) => { const e=new FakeNode(t,id,ns); if(id) byId.set(id,e); return e; };
const fig=mk('figure',null); fig.appendChild(mk('img','ref')); fig.appendChild(mk('figcaption',null));
for(const [t,id,ns] of [['img','source'],['svg','overlay','http://www.w3.org/2000/svg'],['small','model'],['h1','headline'],['div','metrics'],['div','banner'],['div','steps'],['button','prev'],['button','next'],['div','catbar'],['span','dimensions'],['span','cursor'],['small','stage'],['canvas','zoom'],['figcaption','zoomLabel'],['div','detail'],['button','hide'],['p','explain'],['div','receipts'],['div','strip'],['span','footerNote']]) mk(t,id,ns);
vm.runInNewContext(replayCode, {
  console, setTimeout, clearTimeout, window:{requestAnimationFrame:fn=>fn()},
  Image: class { constructor(){ this.complete=true; this.naturalWidth=64; this.naturalHeight=64; } },
  document: { getElementById:id=>byId.get(id)||null, createElement:t=>new FakeNode(t), createElementNS:(ns,t)=>new FakeNode(t,null,ns), addEventListener(){} },
});
const hideBtn = byId.get('hide');
hideBtn.onclick();
const maskEl = byId.get('overlay').children.find(c => c.attrs && c.attrs.id === 'mask') || null;
console.log(JSON.stringify({
  receipts: collect(byId.get('receipts')),
  maskBox: maskEl ? [Number(maskEl.attrs.x), Number(maskEl.attrs.y), Number(maskEl.attrs.width), Number(maskEl.attrs.height)] : null,
}));
"""

        board = np.zeros((256, 256, 3), dtype=np.uint8)

        def _run_dom(report):
            html = replay.render(board, LOGO, report)
            script_match = re.search(r"<script>(.*)</script>", html, re.DOTALL)
            self.assertIsNotNone(script_match)
            assert script_match is not None
            proc = subprocess.run(
                [node, "-e", harness],
                input=script_match.group(1),
                text=True,
                encoding="utf-8",
                capture_output=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            return json.loads(proc.stdout)

        # Case 1 & 2: Two accepted checks refining to [124, 124, 64, 64] with distinct coarse boxes,
        # tested both with explicit winner=True and with winner omitted (legacy receipt).
        for variant, include_winner in (("stamped_winner", True), ("legacy_no_winner_flag", False)):
            with self.subTest(variant=variant):
                winner_check = {
                    "box_xywh": [88, 88, 128, 128],
                    "coarse": [120, 120, 64, 64],
                    "proposal": [124, 124, 64, 64],
                    "estimate": [124, 124, 64, 64],
                    "score": 0.97,
                    "hidden": 0.20,
                    "causal_drop": 0.77,
                    "overlap": 0.88,
                    "accepted": True,
                }
                if include_winner:
                    winner_check["winner"] = True
                report = {
                    "mode": "pure",
                    "status": "found",
                    "decision": "causal_verified",
                    "size_wh": [256, 256],
                    "box_xywh": [124, 124, 64, 64],
                    "presence": 0.97,
                    "hidden": 0.20,
                    "causal_drop": 0.77,
                    "checks": [
                        {
                            "box_xywh": [80, 80, 120, 120],
                            "coarse": [110, 110, 60, 60],
                            "proposal": [124, 124, 64, 64],
                            "estimate": [124, 124, 64, 64],
                            "score": 0.86,
                            "hidden": 0.31,
                            "causal_drop": 0.55,
                            "overlap": 0.72,
                            "accepted": True,
                        },
                        winner_check,
                    ],
                }
                out = _run_dom(report)
                receipts = " ".join(out["receipts"].split())
                self.assertIn("Visible 0.97", receipts)
                self.assertIn("Hidden 0.2", receipts)
                self.assertIn("Causal drop (show - hide) 0.77", receipts)
                self.assertNotIn("0.86", receipts)
                self.assertNotIn("0.31", receipts)
                self.assertNotIn("0.55", receipts)
                self.assertEqual(out["maskBox"], [120, 120, 64, 64])

        # Case 3: Equal-drop tie (0.875/0.125 vs 1.0/0.25) in replay picks 1 / 0.25 / 0.75 & winner coarse box.
        tie_report = {
            "mode": "pure",
            "status": "found",
            "decision": "causal_verified",
            "size_wh": [256, 256],
            "box_xywh": [124, 124, 64, 64],
            "checks": [
                {
                    "box_xywh": [80, 80, 120, 120],
                    "coarse": [110, 110, 60, 60],
                    "proposal": [124, 124, 64, 64],
                    "estimate": [124, 124, 64, 64],
                    "score": 0.875,
                    "hidden": 0.125,
                    "causal_drop": 0.75,
                    "overlap": 0.8,
                    "accepted": True,
                },
                {
                    "box_xywh": [88, 88, 128, 128],
                    "coarse": [120, 120, 64, 64],
                    "proposal": [124, 124, 64, 64],
                    "estimate": [124, 124, 64, 64],
                    "score": 1.0,
                    "hidden": 0.25,
                    "causal_drop": 0.75,
                    "overlap": 0.9,
                    "accepted": True,
                },
            ],
        }
        tie_out = _run_dom(tie_report)
        tie_receipts = " ".join(tie_out["receipts"].split())
        self.assertIn("Visible 1", tie_receipts)
        self.assertIn("Hidden 0.25", tie_receipts)
        self.assertIn("Causal drop (show - hide) 0.75", tie_receipts)
        self.assertNotIn("0.875", tie_receipts)
        self.assertNotIn("0.125", tie_receipts)
        self.assertEqual(tie_out["maskBox"], [120, 120, 64, 64])

    def test_legacy_initial_pair_rank_cleanup_strips_hidden_and_causal_drop(self):
        direct_rank = replay.evidence(
            {
                "mode": "rank",
                "status": "found",
                "decision": "verified_rank",
                "box_xywh": [16, 20, 32, 32],
                "initial_pair": [
                    {
                        "box_xywh": [16, 20, 32, 32],
                        "score": 0.84,
                        "hidden": 0.0,
                        "causal_drop": 0.84,
                    },
                    {
                        "box_xywh": [72, 20, 32, 32],
                        "score": 0.21,
                        "hidden": 0.0,
                        "causal_drop": 0.21,
                    },
                ],
            }
        )
        for row in direct_rank["initial_pair"]:
            self.assertIsNone(row["hidden"])
            self.assertIsNone(row["causal_drop"])
            self.assertEqual(row["match_kind"], "rank")

        fallback_rank = replay.evidence(
            {
                "mode": "pure",
                "status": "found",
                "box_xywh": [16, 20, 32, 32],
                "fallback_from": {
                    "mode": "rank",
                    "decision": "ambiguous_rank",
                    "initial_pair": [
                        {
                            "box_xywh": [16, 20, 32, 32],
                            "score": 0.78,
                            "hidden": 0.0,
                            "causal_drop": 0.78,
                        }
                    ],
                },
            }
        )
        self.assertIsNone(fallback_rank["initial_pair"][0]["hidden"])
        self.assertIsNone(fallback_rank["initial_pair"][0]["causal_drop"])
        self.assertEqual(fallback_rank["initial_pair"][0]["match_kind"], "rank")
