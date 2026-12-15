"""Build an offline, script-free comparison of two recorded location requests."""

import base64
import json
import sys
from html import escape
from pathlib import Path

import cv2 as cv

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from jev_finder.imaging import read_image


def png(image):
    return (
        "data:image/png;base64,"
        + base64.b64encode(cv.imencode(".png", image)[1]).decode()
    )


def panel(record, width, height):
    if record["size_wh"] != [2 * width, height] or record["mode"] != "rank":
        raise ValueError("Expected a rank search on the doubled board")
    limit = record["max_distance"]
    rows = sorted(
        (r for r in record["screen"] if r["stroke_distance"] <= limit),
        key=lambda r: r["box_xywh"][0],
    )
    boxes = [r["box_xywh"] for r in rows]
    if len(boxes) != 2 or boxes[1] != [boxes[0][0] + width, *boxes[0][1:]]:
        raise ValueError("Expected two corresponding stroke matches")
    if record["status"] != "found" or record["box_xywh"] not in boxes:
        raise ValueError("No selected copy in this recording")
    marks, cards = [], []
    for side, row in zip(("Left", "Right"), rows, strict=True):
        x, y, w, h = row["box_xywh"]
        selected = row["box_xywh"] == record["box_xywh"]
        cls = "selected" if selected else "other"
        cx, cy = x + w / 2, y + h / 2
        marks.append(
            f'<i class="{cls}" style="left:{x / (2 * width):%};top:{y / height:%};'
            f'width:{w / (2 * width):%};height:{h / height:%}"></i>'
        )
        # CSS percentages position a crop within the remaining scrollable distance.
        span = 2 * max(w, h)
        u = (cx % width - span / 2) / (width - span)
        v = (cy - span / 2) / (height - span)
        location = row["eligible_score"]
        cards.append(f"""
        <article class="{cls}">
          <h2>{side} copy <small>{"Selected" if selected else "Excluded"}</small></h2>
          <div class="detail">
            <div class="zoom" role="img" aria-label="Enlarged {side.lower()} crop"
             style="background-size:{width / span:%};background-position:{u:%} {v:%}"></div>
            <div>
              <div>Stroke gap <b>{row["stroke_distance"]:.2f} px</b></div>
              <div>Visual match <b>{row["score"]:.2f}</b></div>
              <div>Location <b>{location:.2f}</b></div>
              <div class="bar" style="--score:{location:%}"></div>
            </div>
          </div>
        </article>""")
    m = record["metrics"]
    center = ", ".join(map(str, map(int, record["center_xy"])))
    return f"""
    <section>
      <div class="map" role="img" aria-label="Repeated board with the match at {center}">
        {"".join(marks)}
      </div>
      <div class="pair">{"".join(cards)}</div>
      <footer><strong>Found at ({center})</strong>
        <span>{escape(record["model"])} · {m["requests"]:d} HTTP call ·
        {m["input_tokens"]:,d} input tokens · {record["search_ms"]:.1f} ms</span>
      </footer>
    </section>"""


def build():
    image = read_image(ROOT / "assets/HZicDELakAAsa1W.jpg")
    height, width = image.shape[:2]
    panels = []
    for side in ("left", "right"):
        record = json.loads((ROOT / f"example/{side}.json").read_bytes())
        panels.append(panel(record, width, height))
    logo = png(read_image(ROOT / "assets/typesafeLogo.png"))
    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
<title>Two copies, one request · TypeSafe logo finder</title>
<style>{CSS}
.map,.zoom{{background-image:url({png(image)})}}
</style>
<main style="--ratio:{width * 2}/{height}">
  <header><img src="{logo}" alt="TypeSafe reference logo" width="56" height="56">
    <small>TypeSafe logo finder &nbsp; / &nbsp; Recorded searches</small>
    <h1>Same pixels. Which copy?</h1>
  </header>
  <fieldset>
    <legend>Choose a location request</legend>
    <input id="left" type="radio" name="where" checked><label for="left">only the left copy</label>
    <input id="right" type="radio" name="where"><label for="right">in the right half of the board</label>
    {"".join(panels)}
  </fieldset>
  <p>Both copies pass the stroke check. Jev scores each crop and interprets the requested
  location in parallel. Only locations above 0.50 qualify. The stroke gap measures the
  largest mismatch after fitting each shape to 64 × 64 pixels.</p>
  <p>Two saved runs on one doubled board. Switching views works offline.</p>
</main></html>"""


CSS = """
*{box-sizing:border-box}
body{margin:0;background:#f8f7f3;color:#201d21;font:16px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1040px;padding:clamp(16px,4vw,44px);margin:auto}
header img{float:right;border-radius:12px}
small,legend{font:600 11px/1.5 ui-monospace,monospace;letter-spacing:.09em;text-transform:uppercase}
header small{color:#952359;display:block;padding-right:68px}
h1{font:600 clamp(26px,5.3vw,54px)/1.1 Georgia,serif;letter-spacing:-.04em;margin:6px 0 24px}
fieldset{border:0;margin:0;padding:0;min-width:0}
legend{padding:0 0 8px;color:#615d61}
input{position:absolute;opacity:0}
label{display:inline-block;cursor:pointer;border:1px solid #c7c4c0;padding:9px 16px;border-radius:24px;font-weight:550}
input:checked+label{background:#201d21;color:white;border-color:#201d21}
input:focus-visible+label{outline:3px solid #bc2265;outline-offset:2px}
section{display:none;margin-top:20px}
#left:checked~section:first-of-type,#right:checked~section:last-of-type{display:block}
.map,.zoom{position:relative;border-radius:10px}
.map{background-size:50% 100%;aspect-ratio:var(--ratio);background-color:#0005;background-blend-mode:multiply}
i{position:absolute;outline:2px solid white;outline-offset:1px}
i:after{content:"";position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);
width:clamp(18px,4vw,46px);aspect-ratio:1;border-radius:50%;border:2px dashed white;box-shadow:0 0 0 2px #0008}
i.selected:after{border:4px solid #74ffce;box-shadow:0 0 0 2px #081a13,0 0 0 8px #74ffce50}
.pair,footer,h2,.detail>div>div{display:flex;justify-content:space-between;align-items:center;gap:10px}
article{flex:1;min-width:0;margin:16px 0;border-top:3px solid #c7c4c0}
article.selected{border-color:#087250;color:#07513c}
h2{margin:10px 0;font-size:18px}
.detail{display:grid;gap:14px;grid-template-columns:26% auto;align-items:center;padding-right:6px}
.zoom{aspect-ratio:1;image-rendering:pixelated}
.bar{height:6px;margin-top:6px;background:linear-gradient(to right,currentColor var(--score),#dedbd6 var(--score));position:relative}
.bar:after{content:"";position:absolute;left:50%;height:12px;border-left:1px solid #252125}
footer{border-block:1px solid #d7d4cf;padding:12px 0;font-size:14px}
p{font-size:14px;color:#555056;max-width:84ch}
@media(max-width:680px){
  label{display:block;text-align:center;margin:6px 0;font-size:15px}
  header img{width:42px;height:42px}
  .detail{display:block;padding:0;font-size:13px}
  .zoom{width:100%;margin-bottom:8px}
  h2,footer{flex-direction:column;align-items:start;gap:2px;font-size:15px}
  footer span{font-size:12px}
  .detail>div>div{gap:2px}
}
"""


if __name__ == "__main__":
    output = ROOT / "results/intent.html"
    output.parent.mkdir(exist_ok=True)
    output.write_text(build(), encoding="utf-8")
    print(output)
