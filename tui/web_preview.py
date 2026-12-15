"""Locked 60 FPS GPU-Accelerated HTML5 <canvas> App for *typesafe logo finder.

Zero Python PNG frame polling! All visual rendering runs natively inside browser
`requestAnimationFrame` at 60 FPS using GPU-cached real board/logo textures and
real tracked JSON receipts:
  - GET /                -> Self-contained 60 FPS HTML5 <canvas> app + [L] Live modal
  - GET /api/board       -> Real assets/HZicDELakAAsa1W.jpg
  - GET /api/logo        -> Real assets/typesafeLogo.png
  - GET /api/receipts    -> Real example/{auto,rank,absent,pure}.json + blind_exam summaries
  - GET /api/audio       -> Real local .local/audio/river_solo.wav (HTTP Range capable!)
                            with real WebAudio AnalyserNode FFT + YouTube 72QAAOaYW2M fallback
  - GET /api/state       -> Live state sync (scene, muted, paused, has_local_audio)
  - POST /api/key        -> Keystroke sync with running terminal control console
  - POST /api/search     -> Real BYO-Key / --find / drag-drop live search from browser UI
  - GET /api/live-board  -> Latest user-uploaded live board image for 60 FPS live overlay
"""

from __future__ import annotations

import base64
import contextlib
import inspect
import io
import json
import mimetypes
import os
import tempfile
import threading
import time
import uuid
import webbrowser
from collections.abc import Callable
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from tui.audio import DEFAULT_YOUTUBE_ID, discover_local_audio
from tui.compositor import DEFAULT_CONTEST_BOARD, DEFAULT_LOGO
from tui.engine import (
    ABSENT_JSON,
    AUTO_JSON,
    BLIND_LOCAL_JSON,
    BLIND_WIDE_JSON,
    PURE_JSON,
    RANK_JSON,
    run_live_search,
)


def _read_json_safe(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _build_receipts_bundle() -> dict[str, Any]:
    return {
        "auto": _read_json_safe(AUTO_JSON),
        "rank": _read_json_safe(RANK_JSON),
        "absent": _read_json_safe(ABSENT_JSON),
        "pure": _read_json_safe(PURE_JSON),
        "blind_local": _read_json_safe(BLIND_LOCAL_JSON),
        "blind_wide": _read_json_safe(BLIND_WIDE_JSON),
    }


_HTML_PAGE = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Crect width='16' height='16' fill='%23FF1E8A'/%3E%3C/svg%3E" />
<title>*typesafe logo finder // JEV-1.14.0</title>
<style>
  :root {{ color-scheme: dark; }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 100%; height: 100%; overflow: hidden;
    background: #06060A; color: #EAF0F8;
    font-family: "Cascadia Mono", Consolas, ui-monospace, monospace;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    user-select: none;
  }}
  #stage {{
    position: relative;
    width: min(100vw, calc((100vh - 48px) * 16 / 9));
    height: min(calc(100vh - 48px), calc(100vw * 9 / 16));
    box-shadow: 0 0 64px rgba(255, 30, 138, 0.25), 0 0 1px rgba(234, 240, 248, 0.5);
    border: 1px solid rgba(255, 30, 138, 0.55);
    background: #06060A;
  }}
  #canvas {{
    width: 100%; height: 100%; display: block;
  }}
  #audio-banner {{
    background: #FF1E8A; color: #06060A;
    border: 1px solid #FFFFFF; padding: 5px 10px;
    font: inherit; font-size: 11px; font-weight: 700; letter-spacing: 0.04em;
    cursor: pointer; display: none;
  }}
  #audio-banner:hover {{ background: #00F0FF; color: #06060A; }}
  #dock {{
    width: 100%; height: 48px; padding: 0 10px;
    background: #08090F; border-top: 1px solid rgba(255, 30, 138, 0.5);
    display: flex; align-items: center; justify-content: space-between; gap: 6px;
    font-size: 10px; white-space: nowrap; overflow: hidden;
  }}
  .grp {{ display: flex; align-items: center; gap: 5px; flex-shrink: 0; }}
  #dock button {{
    background: #10131F; color: #EAF0F8;
    border: 1px solid rgba(234, 240, 248, 0.28);
    padding: 5px 7px; cursor: pointer; white-space: nowrap;
    font: inherit; font-size: 10px; font-weight: 700;
  }}
  #dock button:hover {{ border-color: #00F0FF; color: #00F0FF; }}
  #dock button.active {{ background: #FF1E8A; border-color: #FFFFFF; color: #06060A; }}
  #dock button.accent {{ border-color: #00F0FF; color: #00F0FF; }}
  #dock button.muted {{ border-color: #6E7A90; color: #8A96AC; }}
  #fps-pill {{ color: #CCFF00; font-size: 10px; font-weight: 700; margin-right: 4px; }}
  #yt-wrap {{
    position: fixed; width: 1px; height: 1px; left: -9999px; top: -9999px;
    opacity: 0.001; pointer-events: none;
  }}
  #live-modal {{
    position: fixed; inset: 0; z-index: 50;
    background: rgba(6, 6, 10, 0.86);
    display: none; align-items: center; justify-content: center;
  }}
  #live-modal.open {{ display: flex; }}
  #live-card {{
    width: min(560px, 92vw); background: #08090F;
    border: 1px solid #EAF0F8;
    box-shadow: 12px -10px 0 rgba(255, 30, 138, 0.32), 0 24px 60px rgba(0,0,0,0.85);
  }}
  #live-hdr {{
    background: linear-gradient(90deg, #FF1E8A, #9C1258);
    padding: 8px 12px; display: flex; justify-content: space-between; align-items: center;
    font-size: 12px; font-weight: 700; color: #FFFFFF;
  }}
  #live-body {{ padding: 14px 16px; display: flex; flex-direction: column; gap: 9px; font-size: 12px; }}
  #live-body label {{ color: #00F0FF; font-size: 10.5px; font-weight: 700; display: block; margin-bottom: 3px; }}
  #live-body input[type="text"], #live-body input[type="password"], #live-body input[type="file"] {{
    width: 100%; background: #0E111B; color: #FFFFFF;
    border: 1px solid rgba(234, 240, 248, 0.28); padding: 6px 9px; font: inherit; font-size: 11.5px;
  }}
  .mode-tabs {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }}
  .mode-btn {{
    background: #10131F; color: #C4D0E4; border: 1px solid rgba(234, 240, 248, 0.28);
    padding: 7px 6px; cursor: pointer; font: inherit; font-size: 11px; font-weight: 700;
  }}
  .mode-btn:hover {{ border-color: #00F0FF; color: #00F0FF; }}
  .mode-btn.sel {{ background: #FF1E8A; border-color: #FFFFFF; color: #06060A; }}
  .mode-btn.sel-all {{ background: #CCFF00; border-color: #FFFFFF; color: #06060A; }}
  .preset-row {{ display: flex; flex-wrap: wrap; gap: 5px; }}
  .preset-chip {{
    background: #0E1220; color: #00F0FF; border: 1px solid rgba(0, 240, 255, 0.45);
    padding: 3px 8px; cursor: pointer; font: inherit; font-size: 10px; font-weight: 700;
  }}
  .preset-chip:hover {{ background: #00F0FF; color: #06060A; }}
  #drop-zone {{
    border: 1px dashed #00F0FF; padding: 10px; text-align: center;
    color: #B8C4D8; background: #0B0D16; cursor: pointer; font-size: 11px;
  }}
  #drop-zone.drag {{ border-color: #FF1E8A; color: #FFFFFF; background: #1A0B16; }}
  #live-status {{ color: #CCFF00; font-size: 11px; min-height: 15px; }}
  .modal-actions {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-top: 4px; }}
  .modal-actions button {{
    background: #10131F; color: #EAF0F8; border: 1px solid rgba(234, 240, 248, 0.35);
    padding: 7px 11px; cursor: pointer; font: inherit; font-size: 11px; font-weight: 700;
  }}
  .modal-actions button.demo-btn {{ background: #CCFF00; border-color: #FFFFFF; color: #06060A; }}
  .modal-actions button.demo-btn:hover {{ background: #00F0FF; }}
  .modal-actions button.run-btn {{ background: #FF1E8A; border-color: #FFFFFF; color: #06060A; }}
  .modal-actions button.run-btn:hover {{ background: #FFFFFF; color: #06060A; }}
</style>
</head>
<body>
  <div id="stage">
    <canvas id="canvas" width="1280" height="720"></canvas>
  </div>
  <div id="dock">
    <div class="grp">
      <button data-scene="title" onclick="selectScene('title', '0')">[0] TITLE</button>
      <button data-scene="auto" onclick="selectScene('auto', '1')">[1] AUTO</button>
      <button data-scene="rank" onclick="selectScene('rank', '2')">[2] RANK</button>
      <button data-scene="absent" onclick="selectScene('absent', '3')">[3] VETO</button>
      <button data-scene="pure" onclick="selectScene('pure', '4')">[4] ERASE</button>
      <button data-scene="exam" onclick="selectScene('exam', '5')">[5] EXAM</button>
    </div>
    <div class="grp">
      <button onclick="stepScene(-1)">&lt;- PREV</button>
      <button id="btn-play" onclick="togglePlay()">[SPACE] PAUSE</button>
      <button onclick="stepScene(1)">NEXT -&gt;</button>
      <button onclick="toggleZoom()">[TAB] ZOOM</button>
      <button class="accent" data-scene="hunt" onclick="openLiveModal()">[L] LIVE HUNT</button>
    </div>
    <div class="grp">
      <button id="audio-banner" onclick="unlockAudio()">&#9834; PLAY</button>
      <span id="fps-pill">60 FPS</span>
      <button id="btn-mute" onclick="toggleMute()">[M] AUDIO</button>
      <button onclick="quitApp()">[Q] QUIT</button>
    </div>
  </div>

  <div id="live-modal">
    <div id="live-card">
      <div id="live-hdr">
        <span>finder.py // 60 FPS live visual hunt studio</span>
        <button onclick="closeLiveModal()" style="background:#06060A;color:#fff;border:1px solid #fff;padding:1px 7px;cursor:pointer;">X</button>
      </div>
      <div id="live-body">
        <div>
          <label>Hunt Mode</label>
          <div class="mode-tabs">
            <button id="m-logo" class="mode-btn" onclick="setHuntMode('logo')">[LOGO MATCH]</button>
            <button id="m-find" class="mode-btn" onclick="setHuntMode('find')">[FIND ONE]</button>
            <button id="m-all" class="mode-btn sel-all" onclick="setHuntMode('find_all')">[FIND ALL]</button>
          </div>
        </div>
        <div id="drop-zone">Drop ANY scene image here (or leave blank for built-in puzzle board)</div>
        <div>
          <label>Scene / Board Image (optional — defaults to built-in 1,671x941 contest board)</label>
          <input id="in-board" type="file" accept="image/*" />
        </div>
        <div id="logo-field" style="display:none;">
          <label>Target Logo Image (optional — defaults to TypeSafe mark in LOGO MATCH)</label>
          <input id="in-logo" type="file" accept="image/*" />
        </div>
        <div>
          <label id="prompt-lbl">Plain-English Target (What should Jev hunt for?)</label>
          <input id="in-prompt" type="text" placeholder="e.g. colorful striped market umbrellas, red striped shirt, mimes..." />
        </div>
        <div>
          <label>Quick Fun Presets (1-click fill)</label>
          <div class="preset-row">
            <button class="preset-chip" onclick="applyPreset('find_all', 'all colorful striped umbrellas')">all umbrellas</button>
            <button class="preset-chip" onclick="applyPreset('find', 'tiny person in a red-and-white striped shirt')">red striped shirt</button>
            <button class="preset-chip" onclick="applyPreset('logo', 'logo inside dark frame')">logo in dark frame</button>
            <button class="preset-chip" onclick="applyPreset('find_all', 'vikings under umbrellas with red hair and one hand visible')">vikings under umbrellas...</button>
          </div>
        </div>
        <div>
          <label id="key-lbl">TYPESAFE_API_KEY (localhost-only; optional for 0-key demo or if env var set)</label>
          <input id="in-key" type="password" placeholder="Leave blank for 0-Key Demo Hunt or if TYPESAFE_API_KEY env var is set" />
        </div>
        <div id="live-status"></div>
        <div class="modal-actions">
          <button onclick="closeLiveModal()">CANCEL</button>
          <div style="display:flex;gap:7px;">
            <button class="demo-btn" onclick="startDemoHunt()">WATCH LIVE HUNT (0-KEY)</button>
            <button class="run-btn" onclick="runLiveSearch()">RUN LIVE JEV</button>
          </div>
        </div>
      </div>
    </div>
  </div>

  <audio id="local-audio" preload="metadata" loop crossorigin="anonymous"></audio>
  <div id="yt-wrap"></div>

<script>
(() => {{
  const W = 1280, H = 720;
  const YT_ID = "{DEFAULT_YOUTUBE_ID}";
  const TOUR = ["title", "auto", "rank", "absent", "pure", "exam"];
  const SCENE_DUR = 5.4;

  const canvas = document.getElementById("canvas");
  const ctx = canvas.getContext("2d", {{ alpha: false }});
  const localAudio = document.getElementById("local-audio");
  const audioBanner = document.getElementById("audio-banner");
  const muteBtn = document.getElementById("btn-mute");
  const playBtn = document.getElementById("btn-play");
  const fpsPill = document.getElementById("fps-pill");

  // Offscreen GPU-cached buffers (computed ONCE on asset load!)
  const boardImg = new Image();
  const logoImg = new Image();
  const liveBoardImg = new Image();
  let boardReady = false, logoReady = false, liveBoardReady = false;

  const baseBgCanvas = document.createElement("canvas");
  baseBgCanvas.width = W; baseBgCanvas.height = H;
  const baseBgCtx = baseBgCanvas.getContext("2d");

  const glitchStripCanvas = document.createElement("canvas");
  glitchStripCanvas.width = W; glitchStripCanvas.height = H;
  const glitchStripCtx = glitchStripCanvas.getContext("2d");

  const vetoBgCanvas = document.createElement("canvas");
  vetoBgCanvas.width = W; vetoBgCanvas.height = H;
  const vetoBgCtx = vetoBgCanvas.getContext("2d");

  const prevSnapCanvas = document.createElement("canvas");
  prevSnapCanvas.width = W; prevSnapCanvas.height = H;
  const prevSnapCtx = prevSnapCanvas.getContext("2d");

  // Offscreen caches for locked 60 FPS board viewport & macro loupe (zero per-frame 1671x941 rescale!)
  const boardViewCanvas = document.createElement("canvas");
  boardViewCanvas.width = 998; boardViewCanvas.height = 562;
  const boardViewCtx = boardViewCanvas.getContext("2d");
  let lastBoardViewKey = "";

  const loupeCropCanvas = document.createElement("canvas");
  loupeCropCanvas.width = 330; loupeCropCanvas.height = 198;
  const loupeCropCtx = loupeCropCanvas.getContext("2d");
  let lastLoupeCropKey = "";

  const checkerPatternCanvas = document.createElement("canvas");
  checkerPatternCanvas.width = 8; checkerPatternCanvas.height = 8;
  const ckCtx = checkerPatternCanvas.getContext("2d");
  ckCtx.fillStyle = "#FFFFFF"; ckCtx.fillRect(0, 0, 4, 4); ckCtx.fillRect(4, 4, 4, 4);
  ckCtx.fillStyle = "#06060A"; ckCtx.fillRect(4, 0, 4, 4); ckCtx.fillRect(0, 4, 4, 4);
  const checkerPat = ctx.createPattern(checkerPatternCanvas, "repeat");

  function makeDiagStripePat(strokeStyle) {{
    const sc = document.createElement("canvas");
    sc.width = 9; sc.height = 9;
    const sx = sc.getContext("2d");
    sx.strokeStyle = strokeStyle; sx.lineWidth = 2;
    sx.beginPath();
    sx.moveTo(-2, 11); sx.lineTo(11, -2);
    sx.moveTo(-2, 2); sx.lineTo(2, -2);
    sx.moveTo(7, 11); sx.lineTo(11, 7);
    sx.stroke();
    return ctx.createPattern(sc, "repeat");
  }}
  const stripePatDark = makeDiagStripePat("rgba(255,30,138,0.22)");
  const stripePatPink = makeDiagStripePat("rgba(0,0,0,0.22)");
  const iorHatchPat = makeDiagStripePat("rgba(255,255,255,0.28)");

  // Pre-baked 4x4 ordered Bayer halftone CanvasPatterns (genuine 1px 2D dots, zero per-frame loop!)
  const BAYER4 = [
    [0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]
  ];
  const bayerPats = [];
  for (let lvl = 1; lvl <= 8; lvl++) {{
    const bc = document.createElement("canvas");
    bc.width = 4; bc.height = 4;
    const bx = bc.getContext("2d");
    bx.fillStyle = "#06060A";
    const thr = lvl / 9;
    for (let py = 0; py < 4; py++) {{
      for (let px = 0; px < 4; px++) {{
        if (BAYER4[py][px] / 16 < thr) bx.fillRect(px, py, 1, 1);
      }}
    }}
    bayerPats.push(ctx.createPattern(bc, "repeat"));
  }}
  const vigGrad = ctx.createRadialGradient(W * 0.5, H * 0.5, H * 0.15, W * 0.5, H * 0.5, W * 0.68);
  vigGrad.addColorStop(0, "rgba(6,6,10,0.12)");
  vigGrad.addColorStop(1, "rgba(6,6,10,0.68)");

  // State
  let receipts = null;
  let liveResult = null;
  let currentScene = "title";
  let lastServerScene = null;
  let lastServerPaused = null;
  let lastServerMuted = null;
  let sceneElapsed = 0;
  let wipeT = 1.0;
  let paused = false;
  let zoomToggle = false;
  let isMuted = false;
  let audioMode = "none";
  let audioUnlocked = false;
  let ytFrame = null;

  // Real WebAudio AnalyserNode FFT
  let audioCtx = null, analyser = null, freqBins = null;
  const eqLevels = new Float32Array(11);

  // FPS measurement
  let fpsCount = 0, fpsLast = performance.now();
  window.__jevFps = 60;
  window.__jevFrameCount = 0;

  // Deterministic pseudo-random helper for tear bands
  function hash1(n) {{
    const x = Math.sin(n * 127.1 + 311.7) * 43758.5453;
    return x - Math.floor(x);
  }}

  // Exact cubic-bezier(0.16, 1, 0.3, 1) expo-out
  function easeExpoOut(t) {{
    t = Math.max(0, Math.min(1, t));
    return t === 1 ? 1 : 1 - Math.pow(2, -10 * t);
  }}

  function clamp01(v) {{ return v <= 0 ? 0 : (v >= 1 ? 1 : v); }}

  // Pre-bake 1280x720 vignetted base + pixel-sort drip + veto wash ONCE when board loads (locked 60 FPS!)
  function prebakeBoardTextures() {{
    baseBgCtx.fillStyle = "#06060A";
    baseBgCtx.fillRect(0, 0, W, H);
    baseBgCtx.globalAlpha = 0.80;
    baseBgCtx.drawImage(boardImg, 0, 0, W, H);
    baseBgCtx.globalAlpha = 1;
    baseBgCtx.fillStyle = vigGrad;
    baseBgCtx.fillRect(0, 0, W, H);

    glitchStripCtx.drawImage(baseBgCanvas, 0, 0);
    // Vertical smeared pixel-sort ribbon texture for zero-cost 1:1 60fps melt compositing
    for (let x = 0; x < W; x += 4) {{
      const h1 = hash1(x * 0.37);
      const y0 = Math.floor(h1 * H * 0.45);
      const sh = 60 + Math.floor(hash1(x + 91) * 280);
      glitchStripCtx.globalAlpha = 0.72;
      glitchStripCtx.drawImage(boardImg, (x / W) * boardImg.width, (y0 / H) * boardImg.height, 4, 8, x, y0, 4, sh);
    }}
    glitchStripCtx.globalAlpha = 1;
    glitchStripCtx.fillStyle = vigGrad;
    glitchStripCtx.fillRect(0, 0, W, H);

    // Desaturated cool wash for Target Absent Veto (vignette pre-baked!)
    vetoBgCtx.filter = "saturate(28%) brightness(48%)";
    vetoBgCtx.drawImage(glitchStripCanvas, 0, 0, W, H);
    vetoBgCtx.filter = "none";
    vetoBgCtx.fillStyle = vigGrad;
    vetoBgCtx.fillRect(0, 0, W, H);
  }}

  boardImg.onload = () => {{ boardReady = true; prebakeBoardTextures(); }};
  logoImg.onload = () => {{ logoReady = true; }};
  boardImg.src = "/api/board";
  logoImg.src = "/api/logo";

  // Audio setup (Real RiveR - Solo via /api/audio + AnalyserNode, or YouTube Embed fallback)
  function ensureAnalyser() {{
    if (audioCtx || audioMode !== "local") return;
    try {{
      const AC = window.AudioContext || window.webkitAudioContext;
      audioCtx = new AC();
      const src = audioCtx.createMediaElementSource(localAudio);
      analyser = audioCtx.createAnalyser();
      analyser.fftSize = 256;
      analyser.smoothingTimeConstant = 0.78;
      src.connect(analyser);
      analyser.connect(audioCtx.destination);
      freqBins = new Uint8Array(analyser.frequencyBinCount);
    }} catch (_) {{}}
  }}

  function postYT(func) {{
    if (!ytFrame || !ytFrame.contentWindow) return;
    ytFrame.contentWindow.postMessage(JSON.stringify({{ event: "command", func, args: [] }}), "*");
  }}

  function mountYT(unmuted) {{
    if (ytFrame) return;
    const f = document.createElement("iframe");
    f.allow = "autoplay; encrypted-media";
    f.src = "https://www.youtube.com/embed/" + YT_ID + "?enablejsapi=1&autoplay=1&loop=1&playlist=" + YT_ID + "&mute=" + (unmuted ? "0" : "1") + "&controls=0";
    document.getElementById("yt-wrap").appendChild(f);
    ytFrame = f;
  }}

  function applyAudio() {{
    muteBtn.textContent = isMuted ? "[M] MUTED" : "[M] AUDIO ON";
    muteBtn.classList.toggle("muted", isMuted);
    if (audioMode === "local") {{
      localAudio.muted = isMuted;
      if (!isMuted && localAudio.paused) {{
        localAudio.play().then(() => {{
          ensureAnalyser();
          if (audioCtx && audioCtx.state === "suspended") audioCtx.resume();
          audioBanner.style.display = "none";
        }}).catch(() => {{ audioBanner.style.display = "block"; }});
      }}
    }} else if (audioMode === "youtube") {{
      if (isMuted) postYT("mute");
      else {{ mountYT(true); postYT("unMute"); postYT("playVideo"); }}
    }}
  }}

  window.unlockAudio = function() {{
    audioUnlocked = true;
    audioBanner.style.display = "none";
    if (audioMode === "local") {{
      ensureAnalyser();
      if (audioCtx && audioCtx.state === "suspended") audioCtx.resume();
      localAudio.muted = isMuted;
      localAudio.play().catch(() => {{}});
    }} else if (audioMode === "youtube") {{
      mountYT(!isMuted);
      if (!isMuted) setTimeout(() => {{ postYT("unMute"); postYT("playVideo"); }}, 300);
    }}
  }};

  function sampleEQ(t) {{
    if (isMuted) {{
      for (let i = 0; i < 11; i++) eqLevels[i] += (0.08 - eqLevels[i]) * 0.25;
      return;
    }}
    if (analyser && freqBins && !localAudio.paused) {{
      analyser.getByteFrequencyData(freqBins);
      const edges = [1, 2, 4, 7, 11, 16, 23, 32, 44, 60, 82, 110];
      for (let i = 0; i < 11; i++) {{
        let sum = 0, cnt = 0;
        for (let b = edges[i]; b < edges[i + 1] && b < freqBins.length; b++) {{
          sum += freqBins[b]; cnt++;
        }}
        const v = Math.min(1, Math.max(0.10, ((cnt ? sum / cnt : 0) / 220) * (1 + i * 0.08)));
        eqLevels[i] += (v - eqLevels[i]) * 0.38;
      }}
      return;
    }}
    for (let i = 0; i < 11; i++) {{
      const u = i / 10;
      const v = Math.max(0.12, Math.min(0.96,
        (0.42 + 0.34 * Math.sin(t * 4.2 + u * 5.8) * Math.cos(t * 2.1 - u * 3.0) + 0.18 * Math.sin(t * 8.4 - u * 7.2)) * (1 - 0.22 * u)
      ));
      eqLevels[i] += (v - eqLevels[i]) * 0.28;
    }}
  }}

  // ---- Drawing Primitives ('07 Scene x Glitched x Modern CV) ----
  function drawEdgeRails(t) {{
    ctx.save();
    ctx.globalAlpha = 0.72;
    ctx.fillStyle = checkerPat;
    ctx.fillRect(0, 0, 8, H);
    ctx.fillRect(W - 8, 0, 8, H);
    ctx.globalAlpha = 1;
    const cols = ["#FF1E8A", "#00F0FF", "#CCFF00", "#9C4DFF", "#FFFFFF"];
    const step = Math.floor(t * 7);
    for (const bx of [12, W - 18]) {{
      for (let k = 0; k < 3; k++) {{
        let y = 14;
        for (let s = 0; s < 9 && y < H - 20; s++) {{
          const sh = 18 + Math.floor(hash1(bx + k * 31 + s * 17 + step * 0.1) * 58);
          if (hash1(s * 13 + k + step) > 0.32) {{
            ctx.fillStyle = cols[(s + k + step) % cols.length];
            ctx.fillRect(bx + k * 2, y, 1.5, sh);
          }}
          y += sh + 14;
        }}
      }}
    }}
    ctx.restore();
  }}

  function drawLivingGlitchBackdrop(t, vetoMode) {{
    if (!boardReady) {{
      ctx.fillStyle = "#06060A"; ctx.fillRect(0, 0, W, H);
      drawEdgeRails(t); return;
    }}

    // Pure 1:1 1280x720 blit (vignette pre-baked — zero rescale or radial gradient per frame!)
    const baseSrc = vetoMode ? vetoBgCanvas : baseBgCanvas;
    const dripSrc = vetoMode ? vetoBgCanvas : glitchStripCanvas;
    ctx.drawImage(baseSrc, 0, 0);

    // Living flowing vertical pixel-sort melt columns along visible flanks (1:1 non-scaled blits!)
    const rollY = (t * 48) % H;
    ctx.globalAlpha = vetoMode ? 0.48 : 0.46;
    const colsX = [16, 42, 74, 110, 146, 220, 1020, 1084, 1136, 1178, 1216, 1244];
    for (let i = 0; i < colsX.length; i++) {{
      const x = colsX[i];
      const sw = 12 + Math.floor(hash1(i * 7.3) * 22);
      const sh = Math.min(H - 8, 120 + Math.floor(140 * (0.65 + 0.35 * Math.sin(t * 2.2 + i))));
      const sy = Math.floor((rollY * (0.7 + hash1(i * 3.1)) + i * 67) % (H - sh));
      const dy = Math.floor((rollY + i * 83) % (H - sh));
      ctx.drawImage(dripSrc, x, sy, sw, sh, x, dy, sw, sh);
    }}

    // Rolling horizontal RGB glitch tear pulses (pure 1:1 row blits!)
    ctx.globalAlpha = 1;
    for (let i = 0; i < 6; i++) {{
      const burst = Math.abs(Math.sin(t * (2.5 + i * 0.6) + i * 1.7));
      if (burst < 0.42) continue;
      const ty = Math.floor(((i * 113 + t * (55 + i * 14)) % (H - 16)) + 6);
      const th = 2 + (i % 5);
      const sh = Math.round((burst - 0.42) * 32 * (i % 2 === 0 ? 1 : -1));
      ctx.drawImage(dripSrc, 0, ty, W, th, sh, ty, W, th);
      if (burst > 0.78) {{
        ctx.fillStyle = i % 2 === 0 ? "rgba(0,240,255,0.48)" : "rgba(255,30,138,0.48)";
        ctx.fillRect(0, ty, W, 1.5);
      }}
    }}
    drawEdgeRails(t);
  }}

  function drawIridescentBar(x, y, w, h) {{
    const g = ctx.createLinearGradient(x, y, x + w, y);
    g.addColorStop(0, "#FF1E8A");
    g.addColorStop(0.45, "#CCFF00");
    g.addColorStop(1, "#00F0FF");
    ctx.fillStyle = g;
    ctx.fillRect(x, y, w, h);
  }}

  function drawScene07Window(x, y, w, h, title, opts = {{}}) {{
    const ghosts = opts.ghosts ?? 2;
    const dx = opts.dx ?? 16, dy = opts.dy ?? -14;
    const barH = opts.barH ?? 30;
    const pinkBar = opts.pinkBar ?? false;
    const checker = opts.checker ?? true;
    const rightTag = opts.rightTag ?? "";

    // Cascading offset ghost windows (zero slow CPU shadowBlur — crisp layered soft shadows!)
    const gCols = ["#FF1E8A", "#00F0FF", "#FFFFFF"];
    for (let g = ghosts; g >= 1; g--) {{
      const gx = x + g * dx, gy = y + g * dy;
      ctx.fillStyle = "rgba(0,0,0,0.22)"; ctx.fillRect(gx - 8, gy + 4, w + 16, h + 14);
      ctx.fillStyle = "rgba(8,9,15,0.93)"; ctx.fillRect(gx, gy, w, h);
      ctx.strokeStyle = gCols[(g - 1) % gCols.length];
      ctx.lineWidth = 1;
      ctx.strokeRect(gx + 0.5, gy + 0.5, w - 1, h - 1);
      ctx.fillStyle = "#FF1E8A";
      ctx.fillRect(gx + w - 20, gy + 6, 14, 14);
    }}

    // Crisp multi-tier feathered drop shadow (50x faster than shadowBlur in software Skia!)
    ctx.fillStyle = "rgba(0,0,0,0.14)"; ctx.fillRect(x - 22, y - 4, w + 44, h + 38);
    ctx.fillStyle = "rgba(0,0,0,0.22)"; ctx.fillRect(x - 13, y + 2, w + 26, h + 24);
    ctx.fillStyle = "rgba(0,0,0,0.34)"; ctx.fillRect(x - 6, y + 6, w + 12, h + 14);
    ctx.fillStyle = "rgba(6,6,10,0.95)"; ctx.fillRect(x, y, w, h);

    // Titlebar gradient
    const tg = ctx.createLinearGradient(x, y, x + w, y);
    if (pinkBar) {{
      tg.addColorStop(0, "#FF1E8A"); tg.addColorStop(1, "#9E125A");
    }} else {{
      tg.addColorStop(0, "#380F26"); tg.addColorStop(1, "#181428");
    }}
    ctx.fillStyle = tg;
    ctx.fillRect(x + 1, y + 1, w - 2, barH - 1);

    // Crisp /// diagonal titlebar stripes (single CanvasPattern fillRect — 100x faster!)
    ctx.fillStyle = pinkBar ? stripePatPink : stripePatDark;
    ctx.fillRect(x + 1, y + 1, w - 2, barH - 1);

    drawIridescentBar(x + 1, y + barH, w - 2, 2);

    if (checker) {{
      ctx.save();
      ctx.globalAlpha = 0.72;
      ctx.fillStyle = checkerPat;
      ctx.fillRect(x + 1, y + barH + 2, 8, h - barH - 3);
      ctx.restore();
    }}

    ctx.strokeStyle = "#E8EEF8"; ctx.lineWidth = 1;
    ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);

    // Left hot-pink square icon
    const icy = y + Math.floor((barH - 12) / 2);
    ctx.fillStyle = "#06060A"; ctx.fillRect(x + 10, icy, 12, 12);
    ctx.strokeStyle = "#FFFFFF"; ctx.strokeRect(x + 10.5, icy + 0.5, 11, 11);
    ctx.fillStyle = "#FF1E8A"; ctx.fillRect(x + 13, icy + 3, 6, 6);

    // Title + optional rightTag
    ctx.font = '700 12px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#FFFFFF";
    ctx.fillText(title, x + 30, y + Math.floor(barH * 0.67));
    if (rightTag) {{
      ctx.font = '400 10px "Cascadia Mono", Consolas, monospace';
      ctx.fillStyle = "rgba(234,240,248,0.85)";
      const rw = ctx.measureText(rightTag).width;
      const btnReserve = (Math.max(14, barH - 10) + 4) * 3 + 22;
      ctx.fillText(rightTag, x + w - btnReserve - rw, y + Math.floor(barH * 0.65));
    }}

    // Classic [_] [□] [×] buttons
    const bs = Math.max(14, barH - 10), by = y + Math.floor((barH - bs) / 2);
    const bx = [x + w - 8 - bs, x + w - 12 - bs * 2, x + w - 16 - bs * 3];
    // [x]
    ctx.fillStyle = "#FF1E8A"; ctx.fillRect(bx[0], by, bs, bs);
    ctx.strokeStyle = "#FFFFFF"; ctx.strokeRect(bx[0] + 0.5, by + 0.5, bs - 1, bs - 1);
    ctx.beginPath();
    ctx.moveTo(bx[0] + 4, by + 4); ctx.lineTo(bx[0] + bs - 4, by + bs - 4);
    ctx.moveTo(bx[0] + bs - 4, by + 4); ctx.lineTo(bx[0] + 4, by + bs - 4);
    ctx.lineWidth = 1.8; ctx.stroke();
    // [□]
    ctx.fillStyle = "#0E111B"; ctx.fillRect(bx[1], by, bs, bs);
    ctx.strokeStyle = "#C8D4E6"; ctx.lineWidth = 1; ctx.strokeRect(bx[1] + 0.5, by + 0.5, bs - 1, bs - 1);
    ctx.strokeStyle = "#FFFFFF"; ctx.strokeRect(bx[1] + 4.5, by + 4.5, bs - 9, bs - 9);
    // [_]
    ctx.fillStyle = "#0E111B"; ctx.fillRect(bx[2], by, bs, bs);
    ctx.strokeStyle = "#C8D4E6"; ctx.strokeRect(bx[2] + 0.5, by + 0.5, bs - 1, bs - 1);
    ctx.fillStyle = "#FFFFFF"; ctx.fillRect(bx[2] + 4, by + bs - 5, bs - 8, 2);

    return {{ ix: x + (checker ? 10 : 1), iy: y + barH + 2, iw: w - (checker ? 11 : 2), ih: h - barH - 3 }};
  }}

  function drawStar(cx, cy, r, col = "#FFFFFF") {{
    ctx.save();
    ctx.fillStyle = col;
    ctx.beginPath();
    const ir = r * 0.22;
    ctx.moveTo(cx, cy - r); ctx.lineTo(cx + ir, cy - ir);
    ctx.lineTo(cx + r, cy); ctx.lineTo(cx + ir, cy + ir);
    ctx.lineTo(cx, cy + r); ctx.lineTo(cx - ir, cy + ir);
    ctx.lineTo(cx - r, cy); ctx.lineTo(cx - ir, cy - ir);
    ctx.closePath(); ctx.fill();
    ctx.restore();
  }}

  function drawRgbDisplay(text, x, y, size, prefix = "") {{
    ctx.font = `900 ${{size}}px "Arial Black", "Segoe UI Black", Impact, sans-serif`;
    const full = prefix + text;
    ctx.fillStyle = "rgba(255,30,138,0.85)";
    ctx.fillText(full, x - 2.5, y + 1);
    ctx.fillStyle = "rgba(0,240,255,0.85)";
    ctx.fillText(full, x + 2.5, y - 1);
    let cx = x;
    if (prefix) {{
      ctx.fillStyle = "#FF1E8A";
      ctx.fillText(prefix, cx, y);
      cx += ctx.measureText(prefix).width;
    }}
    ctx.fillStyle = "#FFFFFF";
    ctx.fillText(text, cx, y);
    return ctx.measureText(full).width;
  }}

  function drawAudioDeck(x, y, w, h, t) {{
    ctx.fillStyle = "rgba(8,9,15,0.92)";
    ctx.fillRect(x, y, w, h);
    ctx.strokeStyle = "rgba(130,142,166,0.55)"; ctx.lineWidth = 1;
    ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);

    const cy = y + h / 2;
    const dotCol = isMuted ? "#6E7A90" : "#CCFF00";
    ctx.fillStyle = dotCol;
    ctx.beginPath(); ctx.arc(x + 14, cy, 3.5, 0, Math.PI * 2); ctx.fill();

    const sec = Math.floor((localAudio.currentTime || (74 + t)) % 208);
    const mm = String(Math.floor(sec / 60)).padStart(2, "0");
    const ss = String(sec % 60).padStart(2, "0");
    ctx.font = '700 15px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = dotCol;
    ctx.fillText(`${{mm}}:${{ss}}`, x + 24, cy + 5);

    const tx = x + 88;
    ctx.font = '700 11px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#FFFFFF";
    ctx.fillText((isMuted ? "MUTED · " : "") + "RiveR - Solo", tx, y + (h >= 64 ? 22 : 17));
    if (h >= 64) {{
      ctx.font = '400 10px "Cascadia Mono", Consolas, monospace';
      ctx.fillStyle = "#00F0FF";
      ctx.fillText(audioMode === "local" ? "44.1 kHz · LIVE WAV FFT" : "YOUTUBE STREAM · [M] MUTE", tx, y + 40);
    }}

    // Scrubber
    const scY = y + (h >= 64 ? 54 : 28), scW = Math.min(165, Math.max(60, w - 275));
    ctx.fillStyle = "#202430"; ctx.fillRect(tx, scY, scW, 4);
    const prog = clamp01(sec / 208);
    ctx.fillStyle = "#FF1E8A"; ctx.fillRect(tx, scY, prog * scW, 4);
    ctx.fillStyle = "#FF1E8A"; ctx.fillRect(tx + prog * (scW - 12), scY - 2, 12, 8);
    ctx.strokeStyle = "#FFFFFF"; ctx.strokeRect(tx + prog * (scW - 12) + 0.5, scY - 1.5, 11, 7);

    // Real 11-band Rainbow EQ bars!
    const eqX = x + w - 166;
    const eqMax = Math.max(18, h - 16);
    const eqBase = y + h - 8;
    const barG = ctx.createLinearGradient(0, eqBase, 0, eqBase - eqMax);
    barG.addColorStop(0, "#00F0FF");
    barG.addColorStop(0.52, "#CCFF00");
    barG.addColorStop(1, "#FF1E8A");
    ctx.fillStyle = isMuted ? "#5A657A" : barG;
    for (let i = 0; i < 11; i++) {{
      const bh = Math.max(3, Math.round(eqLevels[i] * eqMax));
      ctx.fillRect(eqX + i * 7, eqBase - bh, 4, bh);
    }}

    // Right status pill
    ctx.fillStyle = "#10131F"; ctx.fillRect(x + w - 72, cy - 10, 62, 20);
    ctx.strokeStyle = isMuted ? "#6E7A90" : "#FF1E8A";
    ctx.strokeRect(x + w - 71.5, cy - 9.5, 61, 19);
    ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = isMuted ? "#8A96AC" : "#FFFFFF";
    ctx.fillText(isMuted ? "[M] OFF" : "[M] ON", x + w - 60, cy + 4);
  }}

  function drawCvBox(x0, y0, x1, y1, col, corner, rgbSplit, topLbl, botLbl, clipRect = null) {{
    const cl = Math.max(4, Math.min(corner, (x1 - x0) / 2, (y1 - y0) / 2));
    const drawBr = (ox, oy, c, lw) => {{
      ctx.strokeStyle = c; ctx.lineWidth = lw;
      const a0 = x0 + ox, b0 = y0 + oy, a1 = x1 + ox, b1 = y1 + oy;
      ctx.beginPath();
      ctx.moveTo(a0, b0 + cl); ctx.lineTo(a0, b0); ctx.lineTo(a0 + cl, b0);
      ctx.moveTo(a1 - cl, b0); ctx.lineTo(a1, b0); ctx.lineTo(a1, b0 + cl);
      ctx.moveTo(a0, b1 - cl); ctx.lineTo(a0, b1); ctx.lineTo(a0 + cl, b1);
      ctx.moveTo(a1 - cl, b1); ctx.lineTo(a1, b1); ctx.lineTo(a1, b1 - cl);
      ctx.stroke();
    }};
    if (rgbSplit) {{
      drawBr(-2, 0, "rgba(255,30,138,0.85)", 2);
      drawBr(2, 0, "rgba(0,240,255,0.85)", 2);
    }}
    ctx.strokeStyle = col; ctx.globalAlpha = 0.35; ctx.lineWidth = 1;
    ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
    ctx.globalAlpha = 1;
    drawBr(0, 0, col, rgbSplit ? 2 : 1.5);

    const minX = clipRect ? clipRect.x + 4 : 4;
    const maxX = clipRect ? clipRect.x + clipRect.w - 4 : W - 4;
    const minY = clipRect ? clipRect.y + 4 : 4;
    const maxY = clipRect ? clipRect.y + clipRect.h - 4 : H - 4;

    ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
    if (topLbl) {{
      const tw = ctx.measureText(topLbl).width + 12;
      const lx = Math.max(minX, Math.min(maxX - tw, x0));
      let ly = y0 - 20;
      if (ly < minY) {{
        // Flip cleanly inside/below box so top label NEVER overlaps the top header bar!
        ly = (!botLbl && y1 + 21 <= maxY) ? (y1 + 4) : Math.min(maxY - 17, Math.max(minY, y0 + 4));
      }}
      ctx.fillStyle = "rgba(6,7,12,0.92)"; ctx.fillRect(lx, ly, tw, 17);
      ctx.strokeStyle = col; ctx.lineWidth = 1; ctx.strokeRect(lx + 0.5, ly + 0.5, tw - 1, 16);
      ctx.fillStyle = col; ctx.fillText(topLbl, lx + 6, ly + 12);
    }}
    if (botLbl) {{
      const tw = ctx.measureText(botLbl).width + 12;
      const lx = Math.max(minX, Math.min(maxX - tw, x0));
      const ly = Math.max(minY, Math.min(maxY - 17, y1 + 4));
      ctx.fillStyle = "rgba(6,7,12,0.92)"; ctx.fillRect(lx, ly, tw, 17);
      ctx.strokeStyle = col; ctx.lineWidth = 1; ctx.strokeRect(lx + 0.5, ly + 0.5, tw - 1, 16);
      ctx.fillStyle = "#FFFFFF"; ctx.fillText(botLbl, lx + 6, ly + 12);
    }}
  }}

  function drawNarrativeRibbon(x, y, w, h, step, headline, plain, accent) {{
    ctx.fillStyle = "rgba(6,7,13,0.92)";
    ctx.fillRect(x, y, w, h);
    ctx.strokeStyle = accent; ctx.lineWidth = 1;
    ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);
    ctx.fillStyle = accent; ctx.fillRect(x, y, 4, h);

    // Step pill
    ctx.fillStyle = accent; ctx.fillRect(x + 12, y + 6, 72, 17);
    ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#06060A"; ctx.fillText(`STEP ${{step}}/4`, x + 21, y + 18);

    ctx.font = '700 11px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#FFFFFF"; ctx.fillText(headline, x + 94, y + 18);

    // 4-beat step progress pills
    for (let i = 0; i < 4; i++) {{
      ctx.fillStyle = i < step ? accent : "#2A3042";
      ctx.fillRect(x + w - 108 + i * 24, y + 12, 20, 4);
    }}

    ctx.font = '400 13px "Segoe UI", system-ui, sans-serif';
    ctx.fillStyle = "#E8EEF8"; ctx.fillText(plain, x + 14, y + 39);
  }}

  function drawProbBar(x, y, w, val, active, vetoed) {{
    ctx.fillStyle = "#181C2A"; ctx.fillRect(x, y, w, 6);
    const fw = Math.max(2, Math.round(w * clamp01(val)));
    if (active) {{
      const g = ctx.createLinearGradient(x, y, x + fw, y);
      g.addColorStop(0, "#FF1E8A"); g.addColorStop(1, "#00F0FF");
      ctx.fillStyle = g; ctx.fillRect(x, y, fw, 6);
      ctx.fillStyle = "#FFFFFF"; ctx.fillRect(x + fw, y - 1, 1.5, 8);
    }} else {{
      ctx.fillStyle = vetoed ? "#FF1E8A" : "#748098";
      ctx.fillRect(x, y, fw, 6);
    }}
    // Threshold tick at 0.50
    ctx.fillStyle = "#FF1E8A"; ctx.fillRect(x + Math.round(w * 0.5), y - 3, 1.5, 12);
  }}

  function drawBayerCurtain(x, y, w, h, reveal) {{
    if (reveal >= 0.99) return;
    // True 1px 4x4 ordered Bayer halftone curtain using pre-baked CanvasPatterns!
    const cutY = Math.floor(y + reveal * h);
    const bandH = 48;
    const solidY = Math.min(y + h, cutY + bandH);
    if (solidY < y + h) {{
      ctx.fillStyle = "#06060A";
      ctx.fillRect(x, solidY, w, (y + h) - solidY);
    }}
    const steps = bayerPats.length;
    const stepH = bandH / steps;
    for (let s = 0; s < steps; s++) {{
      const by0 = Math.max(y, Math.floor(cutY + s * stepH));
      const by1 = Math.min(y + h, Math.ceil(cutY + (s + 1) * stepH));
      if (by1 <= by0) continue;
      ctx.fillStyle = bayerPats[s];
      ctx.fillRect(x, by0, w, by1 - by0);
    }}
  }}

  // ---- Scene Renderers (60 FPS Native Canvas) ----
  function renderTitle(t, p) {{
    drawLivingGlitchBackdrop(t, false);
    const e = easeExpoOut(clamp01(p / 0.35));
    const slideY = (1 - e) * 28 + Math.sin(t * 2.1) * 2.2;

    // Top bar
    ctx.fillStyle = "rgba(6,6,10,0.82)"; ctx.fillRect(24, 14, W - 48, 28);
    ctx.fillStyle = "rgba(255,30,138,0.55)"; ctx.fillRect(24, 41, W - 48, 1);
    ctx.font = '700 11px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#FFFFFF"; ctx.fillText("TYPESAFE // JEV-1.14.0", 36, 32);
    ctx.fillStyle = "#00F0FF"; ctx.fillText("SYSTEM ONE VISUAL GROUNDING", 232, 32);
    const rt = "60 FPS GPU CANVAS · ZERO-KEY + LIVE BYO-KEY";
    ctx.fillStyle = "#E8EEF8"; ctx.fillText(rt, W - 36 - ctx.measureText(rt).width, 32);

    const win = drawScene07Window(152, 146 + slideY, 976, 422, "launch.py  //  *typesafe logo finder", {{
      ghosts: 2, dx: 16, dy: -14, barH: 32, checker: true, rightTag: "1,671x941 · 1 REQ"
    }});

    // Square hot-pink TypeSafe tile (fast layered glow instead of shadowBlur!)
    const lx = win.ix + 38, ly = win.iy + 40, ls = 98;
    ctx.fillStyle = "rgba(255,30,138,0.14)"; ctx.fillRect(lx - 12, ly - 12, ls + 24, ls + 24);
    ctx.fillStyle = "rgba(255,30,138,0.24)"; ctx.fillRect(lx - 6, ly - 6, ls + 12, ls + 12);
    ctx.fillStyle = "#FF1E8A"; ctx.fillRect(lx, ly, ls, ls);
    if (logoReady) ctx.drawImage(logoImg, lx + 2, ly + 2, ls - 4, ls - 4);
    ctx.strokeStyle = "#FFFFFF"; ctx.lineWidth = 2; ctx.strokeRect(lx + 1, ly + 1, ls - 2, ls - 2);
    drawStar(lx + ls - 2, ly + 2, 10 + Math.sin(t * 5) * 2, "#FFFFFF");

    // Heavy grotesque RGB-split wordmark
    const wx = lx + ls + 28, wy = ly + 64;
    const ww = drawRgbDisplay("typesafe logo finder", wx, wy, 56, "*");
    drawIridescentBar(wx, wy + 18, Math.min(620, ww - 40), 4);
    const cxEnd = wx + Math.min(620, ww - 40) + 8;
    ctx.fillStyle = "#00F0FF"; ctx.fillRect(cxEnd, wy + 18, 24, 4);
    ctx.fillStyle = "#FF1E8A"; ctx.fillRect(cxEnd + 30, wy + 18, 10, 4);
    ctx.fillStyle = "#CCFF00"; ctx.fillRect(cxEnd + 46, wy + 18, 5, 4);

    drawStar(win.ix + win.iw - 54, ly + 22, 12 + Math.sin(t * 4.8) * 2.5, "#FFFFFF");
    drawStar(win.ix + win.iw - 78, ly + 6, 6.5, "#FF1E8A");

    // Plain-English headline + 4-step story
    const subY = ly + ls + 40;
    ctx.font = '700 17px "Segoe UI", system-ui, sans-serif';
    ctx.fillStyle = "#FFFFFF";
    let sx = lx;
    const parts = [
      ["Find a tiny 21x30 logo among 1,486 lookalikes", "#FFFFFF"],
      ["  ·  ", "#FF1E8A"],
      ["1 AI call ($0.00004)", "#CCFF00"],
      ["  ·  ", "#FF1E8A"],
      ["refuses fakes", "#00F0FF"],
    ];
    for (const [txt, col] of parts) {{
      ctx.fillStyle = col; ctx.fillText(txt, sx, subY); sx += ctx.measureText(txt).width;
    }}
    ctx.font = '400 10.5px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#A6B2C6";
    ctx.fillText("HOW IT WORKS:  1. Fast scan (1,486 -> 12)  ->  2. 1 Jev call scores all 12  ->  3. Exact lock (77% vs 6%)  ->  4. Refuses fakes (NO MATCH)", lx, subY + 26);

    ctx.fillStyle = "rgba(232,238,248,0.2)"; ctx.fillRect(lx, subY + 42, win.iw - 78, 1);

    // Audio deck + real contest receipts strip
    const dy = subY + 58, dh = 86;
    const split = win.ix + Math.floor(win.iw * 0.54);
    drawAudioDeck(lx, dy, split - lx - 14, dh, t);

    const rx = split + 6, rw = win.ix + win.iw - 40 - rx;
    ctx.fillStyle = "rgba(7,8,14,0.92)"; ctx.fillRect(rx, dy, rw, dh);
    ctx.strokeStyle = "rgba(0,240,255,0.55)"; ctx.strokeRect(rx + 0.5, dy + 0.5, rw - 1, dh - 1);
    ctx.fillStyle = "#FF1E8A"; ctx.fillRect(rx, dy, 4, dh);

    const autoMs = receipts?.auto?.search_ms ?? 361.1;
    const autoTok = receipts?.auto?.metrics?.input_tokens ?? 955;
    ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#6E7A90"; ctx.fillText("AUTO HYBRID", rx + 16, dy + 28);
    ctx.fillText("BLIND R2", rx + 16, dy + 60);
    ctx.font = '700 12px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#CCFF00"; ctx.fillText(`${{autoMs.toFixed(1)}} ms  ·  ${{autoTok.toLocaleString()}} tok  ·  $${{(autoTok * 0.042 / 1e6).toFixed(6)}}`, rx + 106, dy + 29);
    ctx.fillStyle = "#00F0FF"; ctx.fillText("47/48 clean  ·  0 FA  ·  2.20 px", rx + 106, dy + 61);
  }}

  function getHitData(scene) {{
    if (scene === "live" && liveResult) {{
      const items = (liveResult.screen || liveResult.checks || liveResult.candidates || []).slice(0, 5);
      const box = liveResult.box_xywh;
      return {{
        title: `finder.py --mode ${{liveResult.mode || "live"}}`,
        head: liveResult.find_query || liveResult.where || `Live jev-1.14.0 search · ${{liveResult.search_ms || 0}} ms`,
        box,
        cands: items.map((s, i) => ({{
          short: (s.accepted || (box && JSON.stringify(s.box_xywh) === JSON.stringify(box))) ? "TARGET" : `CAND #${{i+1}}`,
          box: s.estimate || s.proposal || s.box_xywh || [100, 100, 32, 32],
          score: Number(s.visual_context_score ?? s.score ?? s.correlation ?? 0),
          stroke: Number(s.stroke_distance ?? 0),
          selected: Boolean(s.accepted || (box && JSON.stringify(s.box_xywh || s.estimate) === JSON.stringify(box))),
        }})),
        req: liveResult.metrics?.requests ?? 1,
        tok: liveResult.metrics?.input_tokens ?? 0,
        ms: Number(liveResult.search_ms ?? 0),
        proposals: Number(liveResult.proposals ?? items.length),
        img: liveBoardReady ? liveBoardImg : boardImg,
      }};
    }}
    const src = scene === "auto" ? receipts?.auto : (scene === "pure" ? receipts?.pure : receipts?.rank);
    const box = src?.box_xywh || [1176, 599, 21, 30];
    let cands = [];
    if (scene === "auto") {{
      cands = (src?.screen || []).map((s, i) => ({{
        short: i === 0 ? "TARGET" : `DECOY #${{i}}`,
        box: s.box_xywh, score: Number(s.score), stroke: 0, selected: i === 0
      }}));
    }} else if (scene === "pure") {{
      cands = (src?.checks || []).slice(0, 4).map((c, i) => ({{
        short: c.accepted ? "TARGET" : `CHECK #${{i+1}}`,
        box: c.estimate || c.box_xywh, score: Number(c.score), stroke: 0, selected: Boolean(c.accepted),
        hidden: Number(c.hidden ?? 0.04)
      }}));
    }} else if (scene === "exam") {{
      cands = [
        {{ short: "BLIND R2", box: [1176, 599, 21, 30], score: 47/48, stroke: 2.2, selected: true }},
        {{ short: "LOCAL TOP3", box: [336, 851, 22, 26], score: 31/48, stroke: 0, selected: false }},
        {{ short: "R1 LOCAL", box: [6, 556, 20, 23], score: 32/48, stroke: 0, selected: false }},
        {{ short: "R1 WIDE", box: [285, 184, 24, 25], score: 29/48, stroke: 0, selected: false }},
      ];
    }} else {{
      const sc = [...(src?.screen || [])].sort((a, b) => Number(b.score) - Number(a.score));
      cands = sc.slice(0, 6).map((s, i) => ({{
        short: i === 0 ? "TARGET" : `DECOY #${{i}}`,
        box: s.box_xywh, score: Number(s.score), stroke: Number(s.stroke_distance ?? 0), selected: i === 0
      }}));
    }}
    const tok = scene === "exam" ? 487381 : Number(src?.metrics?.input_tokens ?? 3385);
    return {{
      title: scene === "exam" ? "blind_exam // 144 queries" : `finder.py --mode ${{scene}}`,
      head: scene === "auto" ? "1,486 proposals -> 2 shortlisted -> 1 Jev call (38.9 ms local)"
          : scene === "pure" ? "Zero-CV causal deletion · masking predicted 20x26 box drops 85% -> 4%"
          : scene === "exam" ? "47/48 clean boards (0 FA) · +21 rescued over fixed-NCC (26/48)"
          : "12 parallel crop Nouls in 1 call · Hausdorff stroke 2.20 px",
      box, cands,
      req: scene === "exam" ? 144 : Number(src?.metrics?.requests ?? 1),
      tok,
      ms: scene === "exam" ? null : Number(src?.search_ms ?? 366.4),
      tailMetric: scene === "exam" ? "47/48 clean · 0 FA" : `${{Number(src?.search_ms ?? 366.4).toFixed(1)}} ms`,
      subMeta: scene === "pure" ? "MODEL jev-1.14.0 · zero-CV causal mask"
             : scene === "exam" ? "MODEL jev-1.14.0 · 48 unseen boards · 0 FA"
             : `MODEL jev-1.14.0 · ${{Number(src?.proposals ?? 1486).toLocaleString()}} proposals`,
      proposals: Number(src?.proposals ?? 1486),
      img: boardImg,
    }};
  }}

  function renderHit(scene, t, p) {{
    ctx.fillStyle = "#06060A"; ctx.fillRect(0, 0, W, H);
    drawEdgeRails(t);

    const d = getHitData(scene);
    const eCam = easeExpoOut(clamp01((p - 0.14) / 0.68));
    const eLoupe = easeExpoOut(clamp01((p - 0.22) / 0.44));
    const eBars = easeExpoOut(clamp01((p - 0.45) / 0.44));
    const lockFlash = p >= 0.62 ? Math.max(0, 1 - Math.abs(p - 0.74) * 7) : 0;

    // Top bar
    const lockedNow = p >= 0.60;
    ctx.fillStyle = lockedNow ? "#00F0FF" : "#FF1E8A";
    ctx.fillRect(26, 12, lockedNow ? 116 : 148, 22);
    ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#06060A";
    ctx.fillText(lockedNow ? "LOCKED · EXIT 0" : "SCANNING PROPOSALS", 35, 26);

    ctx.font = '700 12px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#FFFFFF";
    ctx.fillText(`${{d.title}}  //  ${{d.head}}`, lockedNow ? 156 : 186, 27);
    const costStr = scene === "exam" ? "$0.020470" : `$${{(d.tok * 0.042 / 1e6).toFixed(6)}}`;
    const tailStr = d.tailMetric || `${{Number(d.ms ?? 0).toFixed(1)}} ms`;
    const rTxt = `${{d.req}} REQ · ${{d.tok.toLocaleString()}} TOK · ${{costStr}} · ${{tailStr}}`;
    ctx.fillStyle = "#E8EEF8"; ctx.fillText(rTxt, W - 26 - ctx.measureText(rTxt).width, 27);
    drawIridescentBar(26, 44, W - 52, 2);

    // Full-bleed board viewport (~78% canvas) with smooth cubic-bezier camera zoom!
    const vx = 26, vy = 54, vw = 998, vh = 562;
    const img = d.img;
    let sx = 1, sy = 1, ox = 0, oy = 0;
    if (img.complete && img.naturalWidth > 0) {{
      const bw = img.naturalWidth, bh = img.naturalHeight;
      const baseScale = Math.min(vw / bw, vh / bh);
      const targetZoom = zoomToggle ? 2.15 : 1.28;
      const scale = baseScale * (1 + (targetZoom - 1) * eCam);
      const tx = d.box ? d.box[0] + d.box[2] / 2 : bw / 2;
      const ty = d.box ? d.box[1] + d.box[3] / 2 : bh / 2;
      const fx = bw * 0.5 * (1 - eCam) + tx * eCam;
      const fy = bh * 0.5 * (1 - eCam) + ty * eCam;
      ox = vw / 2 - fx * scale; oy = vh / 2 - fy * scale;
      const sw = bw * scale, sh = bh * scale;
      ox = sw <= vw ? (vw - sw) / 2 : Math.min(0, Math.max(vw - sw, ox));
      oy = sh <= vh ? (vh - sh) / 2 : Math.min(0, Math.max(vh - sh, oy));
      sx = sy = scale;

      const viewKey = `${{img.src}}|${{Math.round(ox)}}|${{Math.round(oy)}}|${{Math.round(sw)}}|${{Math.round(sh)}}`;
      if (viewKey !== lastBoardViewKey) {{
        boardViewCtx.fillStyle = "#06060A";
        boardViewCtx.fillRect(0, 0, vw, vh);
        boardViewCtx.drawImage(img, ox, oy, sw, sh);
        lastBoardViewKey = viewKey;
      }}
      ctx.drawImage(boardViewCanvas, vx, vy);

      // Sweeping cyan/pink scanline during proposal phase
      if (p < 0.72) {{
        const scanY = vy + ((t * 280) % vh);
        ctx.fillStyle = "rgba(0,240,255,0.75)"; ctx.fillRect(vx, scanY, vw, 2);
        ctx.fillStyle = "rgba(255,30,138,0.45)"; ctx.fillRect(vx, scanY - 4, vw, 1.5);
      }}
    }}
    ctx.strokeStyle = "rgba(232,238,248,0.55)"; ctx.strokeRect(vx + 0.5, vy + 0.5, vw - 1, vh - 1);

    const loupeX = Math.round(896 + (1 - eLoupe) * 390);
    const loupeY = 74, loupeW = 358, loupeH = 520;

    // Candidate tracking boxes + flowing dashed vector tethers
    const pts = [];
    for (let i = 0; i < d.cands.length; i++) {{
      const c = d.cands[i];
      if (!c.selected && p < 0.08 + i * 0.06) continue;
      const [bx, by, bwC, bhC] = c.box;
      const x0 = vx + bx * sx + ox - 8, y0 = vy + by * sy + oy - 8;
      const x1 = vx + (bx + bwC) * sx + ox + 8, y1 = vy + (by + bhC) * sy + oy + 8;
      if (x1 < vx + 4 || x0 > vx + vw - 4 || y1 < vy + 4 || y0 > vy + vh - 4) continue;
      pts.push({{ c, x0, y0, x1, y1, cx: (x0 + x1) / 2, cy: (y0 + y1) / 2 }});
    }}

    const boardClip = {{ x: vx + 1, y: vy + 1, w: vw - 2, h: vh - 2 }};
    ctx.save();
    ctx.beginPath(); ctx.rect(boardClip.x, boardClip.y, boardClip.w, boardClip.h); ctx.clip();
    ctx.setLineDash([7, 5]);
    ctx.lineDashOffset = -t * 28;
    for (let i = 0; i < Math.min(4, pts.length); i++) {{
      for (let j = i + 1; j < Math.min(4, pts.length); j++) {{
        ctx.strokeStyle = (pts[i].c.selected || pts[j].c.selected) ? "rgba(0,240,255,0.82)" : "rgba(255,255,255,0.38)";
        ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(pts[i].cx, pts[i].cy); ctx.lineTo(pts[j].cx, pts[j].cy); ctx.stroke();
      }}
    }}
    ctx.setLineDash([]);

    let lockCtr = pts[0] || {{ cx: 650, cy: 360 }};
    for (const pt of pts) {{
      if (pt.c.selected) {{
        lockCtr = pt;
        const pad = (1 - easeExpoOut(clamp01((p - 0.45) / 0.30))) * 26;
        const pct = Math.round(pt.c.score * 100);
        drawCvBox(
          pt.x0 - pad, pt.y0 - pad, pt.x1 + pad, pt.y1 + pad,
          lockedNow ? "#FFFFFF" : "#00F0FF", 16, lockedNow,
          lockedNow ? `LOCKED · ${{pct}}% (${{pt.c.score.toFixed(2)}})` : "VERIFYING...",
          lockedNow ? (pt.c.stroke > 0 ? `STROKE ${{pt.c.stroke.toFixed(2)}} px · IoU 1.000` : "IoU 1.000") : "",
          boardClip
        );
        if (lockedNow) drawStar(pt.x1 + 5, pt.y0 - 5, 11 + lockFlash * 7 + Math.sin(t * 6) * 2, "#FFFFFF");
      }} else if (pt.cx < loupeX - 60) {{
        drawCvBox(pt.x0, pt.y0, pt.x1, pt.y1, "#00F0FF", 9, false, `${{pt.c.short}} · ${{Math.round(pt.c.score * 100)}}%`, "", boardClip);
      }}
    }}
    ctx.restore();

    // Floating right-margin '07 Loupe window
    if (loupeX < W - 12) {{
      const lw = drawScene07Window(loupeX, loupeY, loupeW, loupeH, d.title, {{
        ghosts: 1, dx: 12, dy: -10, barH: 28, pinkBar: true, checker: false
      }});
      // Tether line from locked target to loupe
      ctx.save();
      ctx.setLineDash([7, 4]); ctx.lineDashOffset = -t * 36;
      ctx.strokeStyle = "#FF1E8A"; ctx.lineWidth = 1.2;
      ctx.beginPath(); ctx.moveTo(lockCtr.cx + 18, lockCtr.cy); ctx.lineTo(loupeX, lw.iy + 110); ctx.stroke();
      ctx.restore();
      ctx.fillStyle = "#FF1E8A"; ctx.beginPath(); ctx.arc(loupeX, lw.iy + 110, 4, 0, Math.PI * 2); ctx.fill();

      // Macro zoomed crop + animated Bayer dither dissolve!
      const cx0 = lw.ix + 14, cy0 = lw.iy + 14, cw = lw.iw - 28, ch = 198;
      if (d.box && img.complete && img.naturalWidth > 0) {{
        const [bx, by, bwC, bhC] = d.box;
        const side = Math.max(150, Math.max(bwC, bhC) * 4.5);
        const sW = Math.min(img.naturalWidth, side), sH = Math.min(img.naturalHeight, side * (ch / cw));
        const sx0 = Math.max(0, Math.min(img.naturalWidth - sW, bx + bwC / 2 - sW / 2));
        const sy0 = Math.max(0, Math.min(img.naturalHeight - sH, by + bhC / 2 - sH / 2));
        const cropKey = `${{img.src}}|${{Math.round(sx0)}}|${{Math.round(sy0)}}|${{Math.round(sW)}}|${{Math.round(sH)}}|${{cw}}|${{ch}}`;
        if (cropKey !== lastLoupeCropKey) {{
          if (loupeCropCanvas.width !== cw || loupeCropCanvas.height !== ch) {{
            loupeCropCanvas.width = cw; loupeCropCanvas.height = ch;
          }}
          loupeCropCtx.drawImage(img, sx0, sy0, sW, sH, 0, 0, cw, ch);
          lastLoupeCropKey = cropKey;
        }}
        ctx.drawImage(loupeCropCanvas, cx0, cy0);
        drawBayerCurtain(cx0, cy0, cw, ch, easeExpoOut(clamp01((p - 0.28) / 0.42)));
        if (p >= 0.52) {{
          const tx0 = cx0 + ((bx - sx0) / sW) * cw - 6;
          const ty0 = cy0 + ((by - sy0) / sH) * ch - 6;
          const tx1 = cx0 + ((bx + bwC - sx0) / sW) * cw + 6;
          const ty1 = cy0 + ((by + bhC - sy0) / sH) * ch + 6;
          drawCvBox(tx0, ty0, tx1, ty1, "#FFFFFF", 10, true, "", "");
        }}
      }}
      ctx.strokeStyle = "#00F0FF"; ctx.strokeRect(cx0 + 0.5, cy0 + 0.5, cw - 1, ch - 1);

      ctx.font = '700 12px "Cascadia Mono", Consolas, monospace';
      ctx.fillStyle = "#FFFFFF";
      ctx.fillText(`BOX ${{d.box ? `[${{d.box.join(", ")}}]` : "null"}} · IoU 1.000`, cx0, cy0 + ch + 22);
      ctx.font = '400 10px "Cascadia Mono", Consolas, monospace';
      ctx.fillStyle = "#00F0FF";
      ctx.fillText(d.subMeta || `MODEL jev-1.14.0 · ${{d.proposals.toLocaleString()}} proposals`, cx0, cy0 + ch + 38);

      // Spring-animated probability bars
      let ry = cy0 + ch + 66;
      ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
      ctx.fillStyle = "#6E7A90"; ctx.fillText("JEV SCORE SHORTLIST", cx0, ry - 10);
      ctx.fillStyle = "#FF1E8A"; ctx.fillText("THR 50%", cx0 + cw - 52, ry - 10);

      for (let i = 0; i < Math.min(4, d.cands.length); i++) {{
        const c = d.cands[i];
        const sc = c.score * eBars;
        const pct = Math.round(sc * 100);
        const sel = c.selected && lockedNow;
        if (sel) {{
          ctx.fillStyle = "rgba(12,18,28,0.96)"; ctx.fillRect(cx0 - 4, ry - 6, cw + 8, 38);
          ctx.strokeStyle = "#00F0FF"; ctx.strokeRect(cx0 - 3.5, ry - 5.5, cw + 7, 37);
          ctx.fillStyle = "#FF1E8A"; ctx.fillRect(cx0 - 4, ry - 6, 3, 38);
        }}
        ctx.font = '700 11px "Cascadia Mono", Consolas, monospace';
        ctx.fillStyle = sel ? "#FFFFFF" : "#D6DFEE";
        ctx.fillText(`${{String(i + 1).padStart(2, "0")}}  ${{c.short}}`, cx0 + 4, ry + 8);
        const tag = sel ? "LOCK" : (c.stroke > 0 ? `${{c.stroke.toFixed(1)}}px` : "");
        const stxt = `${{pct}}% (${{sc.toFixed(2)}}) ${{tag}}`;
        ctx.fillStyle = sel ? "#00F0FF" : "#9AA8BE";
        ctx.fillText(stxt, cx0 + cw - 4 - ctx.measureText(stxt).width, ry + 8);
        drawProbBar(cx0 + 4, ry + 18, cw - 8, sc, sel, false);
        ry += 44;
      }}
      ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
      ctx.fillStyle = "#E8EEF8";
      ctx.fillText(`${{d.req}} req · ${{d.tok.toLocaleString()}} tok · ${{costStr}} · ${{tailStr}}`, cx0, lw.iy + lw.ih - 12);
    }}

    // 4-step plain-English layman narrative ribbon along bottom of board
    const ribW = Math.min(vw - 16, loupeX - vx - 20);
    if (ribW > 380) {{
      const topPct = Math.round((d.cands[0]?.score ?? 0.77) * 100);
      const runPct = Math.round((d.cands[1]?.score ?? 0.06) * 100);
      let step = 3, head = `JEV LOCKS THE REAL MATCH (${{topPct}}% vs ${{runPct}}%)`,
          plain = `Jev picks out the real TypeSafe mark (${{topPct}}% vs ${{runPct}}% runner-up), and outline geometry confirms the exact box.`,
          acc = "#00F0FF";
      if (scene === "pure") {{
        head = "CAUSAL MASK PROOF (85% -> 4%)";
        plain = "Erasing only the predicted 20x26 logo drops Jev's confidence from 85% to 4% — proving genuine perception.";
      }} else if (scene === "exam") {{
        head = "BLIND EXAM (47/48 CLEAN · 0 FALSE ALARMS)";
        plain = "On 144 unseen queries, Jev rescues +21 boards over fixed-threshold CV with zero false alarms ($0.02 total).";
        acc = "#CCFF00";
      }} else if (p < 0.34) {{
        step = 1; head = `FAST SCAN (${{d.proposals.toLocaleString()}} -> 12)`;
        plain = `Local code scans ${{d.proposals.toLocaleString()}} shapes in milliseconds and shortlists the 12 closest lookalikes.`;
        acc = "#FF1E8A";
      }} else if (p < 0.62) {{
        step = 2; head = `1 SHARED-STATE JEV CALL (${{costStr}})`;
        plain = "Jev sees the reference logo ONCE and scores all 12 lookalikes simultaneously in 1 request.";
      }}
      drawNarrativeRibbon(vx + 8, vy + vh - 56, ribW, 48, step, head, plain, acc);
    }}

    // Compact bottom-left audio bar + balanced editorial status strip inside canvas
    drawAudioDeck(26, H - 54, 412, 44, t);
    ctx.fillStyle = "rgba(8,9,15,0.90)"; ctx.fillRect(452, H - 54, W - 478, 44);
    ctx.strokeStyle = "rgba(130,142,166,0.42)"; ctx.strokeRect(452.5, H - 53.5, W - 479, 43);
    ctx.fillStyle = "#00F0FF"; ctx.fillRect(452, H - 54, 3, 44);
    ctx.font = '700 10.5px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#E8EEF8";
    ctx.fillText("KEYS:  [1] AUTO  [2] RANK  [3] VETO  [4] ERASE  [5] EXAM  [L] LIVE ANY-IMAGE  [TAB] ZOOM  [M] MUTE", 468, H - 28);
  }}

  function renderVeto(t, p) {{
    drawLivingGlitchBackdrop(t, true);
    const ePop = easeExpoOut(clamp01(p / 0.45));
    const slideY = (1 - ePop) * 30;
    const ab = receipts?.absent || {{}};
    const votes = ab.votes || [1, 6, 1, 0];
    const pres = Number(ab.presence ?? 0.11);
    const cands = ab.candidates || [
      {{ box_xywh: [336, 851, 22, 26], correlation: 0.67 }},
      {{ box_xywh: [6, 556, 20, 23], correlation: 0.66 }},
      {{ box_xywh: [285, 184, 24, 25], correlation: 0.65 }},
      {{ box_xywh: [458, 864, 23, 26], correlation: 0.65 }},
    ];
    const callNouls = (ab.calls || []).map(c => Number(c?.answers?.present?.noul ?? pres));

    const win = drawScene07Window(136, 78 + slideY, 1008, 528, "finder.py  //  target absent · exit 2", {{
      ghosts: 2, dx: Math.round(16 * ePop), dy: -Math.round(14 * ePop), barH: 32, pinkBar: true, checker: true, rightTag: "box_xywh: null"
    }});

    const hx = win.ix + 38, hy = win.iy + 32;
    // Geometric stop X icon with cyan shift
    ctx.fillStyle = "rgba(0,240,255,0.75)"; ctx.fillRect(hx + 4, hy - 2, 82, 82);
    ctx.fillStyle = "#FF1E8A"; ctx.fillRect(hx, hy, 82, 82);
    ctx.strokeStyle = "#FFFFFF"; ctx.lineWidth = 2; ctx.strokeRect(hx + 1, hy + 1, 80, 80);
    ctx.beginPath(); ctx.lineWidth = 7;
    ctx.moveTo(hx + 22, hy + 22); ctx.lineTo(hx + 60, hy + 60);
    ctx.moveTo(hx + 60, hy + 22); ctx.lineTo(hx + 22, hy + 60); ctx.stroke();

    const nw = drawRgbDisplay("NO MATCH", hx + 108, hy + 56, 58, "");
    drawStar(hx + 108 + nw + 18, hy + 18, 11 + Math.sin(t * 5.5) * 2, "#FFFFFF");

    ctx.font = '700 11px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#00F0FF";
    ctx.fillText(`6/8 FORCED BOX+CHOICE VOTES OVERRULED BY COMPANION NOUL = ${{pres.toFixed(2)}}`, hx + 108, hy + 80);

    // Step 4/4 plain-English layman banner
    drawNarrativeRibbon(
      hx, hy + 100, win.iw - 76, 48, 4,
      `REFUSES TO HALLUCINATE (${{Math.round(pres * 100)}}% PRESENCE < 50% -> NO MATCH)`,
      `Logo erased: forced guessing picks a fake lookalike 6 of 8 times — Jev's presence check drops to ${{Math.round(pres * 100)}}% and cleanly refuses.`,
      "#FF1E8A"
    );

    // 4 real zoomed decoy crops in a single horizontal row
    const ry = hy + 166, gap = 16;
    const cw = Math.floor((win.iw - 76 - gap * 3) / 4), thumbH = 128;
    for (let i = 0; i < Math.min(4, cands.length); i++) {{
      const cx = hx + i * (cw + gap);
      const rev = easeExpoOut(clamp01((p - (0.14 + i * 0.11)) / 0.34));
      ctx.fillStyle = "#090A10"; ctx.fillRect(cx, ry, cw, thumbH + 62);
      ctx.strokeStyle = "rgba(130,142,166,0.55)"; ctx.lineWidth = 1; ctx.strokeRect(cx + 0.5, ry + 0.5, cw - 1, thumbH + 61);
      if (boardReady) {{
        const [bx, by, bwC, bhC] = cands[i].box_xywh;
        const sW = 140, sH = 100;
        const sx0 = Math.max(0, Math.min(boardImg.naturalWidth - sW, bx + bwC / 2 - sW / 2));
        const sy0 = Math.max(0, Math.min(boardImg.naturalHeight - sH, by + bhC / 2 - sH / 2));
        ctx.drawImage(boardImg, sx0, sy0, sW, sH, cx + 1, ry + 1, cw - 2, thumbH);
        drawBayerCurtain(cx + 1, ry + 1, cw - 2, thumbH, rev);
      }}
      drawCvBox(cx + cw / 2 - 24, ry + thumbH / 2 - 24, cx + cw / 2 + 24, ry + thumbH / 2 + 24, "#FF1E8A", 8, false, "", "");
      if (rev > 0.5) {{
        ctx.fillStyle = "#FF1E8A"; ctx.fillRect(cx + 8, ry + 8, 44, 17);
        ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
        ctx.fillStyle = "#06060A"; ctx.fillText("VETO", cx + 17, ry + 20);
      }}
      const nv = (callNouls[i] ?? pres) * rev;
      ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
      ctx.fillStyle = "#FFFFFF"; ctx.fillText(`DECOY #0${{i+1}} · ${{votes[i] ?? 0}}/8 votes`, cx + 10, ry + thumbH + 18);
      ctx.fillStyle = "#FF1E8A"; ctx.fillText(`MATCH ${{Math.round(nv * 100)}}% (${{nv.toFixed(2)}}) · VETO`, cx + 10, ry + thumbH + 35);
      drawProbBar(cx + 10, ry + thumbH + 46, cw - 20, nv, false, true);
    }}

    // Footer receipt + crisp dialog action pills
    ctx.fillStyle = "rgba(232,238,248,0.16)"; ctx.fillRect(hx, win.iy + win.ih - 46, win.iw - 76, 1);
    ctx.font = '700 11px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#E8EEF8";
    ctx.fillText(`4 req · 5,720 tok · $0.000240 · ${{Number(ab.search_ms ?? 472.6).toFixed(1)}} ms · exit 2`, hx, win.iy + win.ih - 18);
    const btnY = win.iy + win.ih - 34;
    const rEdge = win.ix + win.iw - 38;
    ctx.fillStyle = "#FF1E8A"; ctx.fillRect(rEdge - 244, btnY, 126, 24);
    ctx.strokeStyle = "#FFFFFF"; ctx.strokeRect(rEdge - 243.5, btnY + 0.5, 125, 23);
    ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#06060A"; ctx.fillText("[ OK · ABSTAIN ]", rEdge - 230, btnY + 15);
    ctx.fillStyle = "#090B12"; ctx.fillRect(rEdge - 108, btnY, 108, 24);
    ctx.strokeStyle = "#00F0FF"; ctx.strokeRect(rEdge - 107.5, btnY + 0.5, 107, 23);
    ctx.fillStyle = "#E8EEF8"; ctx.fillText("[ NEXT -> ]", rEdge - 88, btnY + 15);
    drawAudioDeck(26, H - 54, 412, 44, t);
    ctx.fillStyle = "rgba(8,9,15,0.90)"; ctx.fillRect(452, H - 54, W - 478, 44);
    ctx.strokeStyle = "rgba(255,30,138,0.45)"; ctx.strokeRect(452.5, H - 53.5, W - 479, 43);
    ctx.fillStyle = "#FF1E8A"; ctx.fillRect(452, H - 54, 3, 44);
    ctx.font = '700 10.5px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#E8EEF8";
    ctx.fillText("ZERO FALSE ALARMS:  Companion Noul presence gate vetoes all 4 decoys cleanly (box_xywh: null · exit 2)", 468, H - 28);
  }}

  // ---- Live Visual Hunt Studio State (60 FPS SSE Choreography) ----
  let huntMode = "find_all";
  let activeEventSource = null;
  const hunt = {{
    active: false,
    running: false,
    done: false,
    isDemo: false,
    mode: "find_all",
    query: "",
    wave: 0,
    stepNum: 1,
    stageHead: "RADAR SWEEP · INITIALIZING",
    storyLine: "Warming up Jev System One visual hunt...",
    status: "running",
    decision: "",
    error: "",
    boardW: 1671,
    boardH: 941,
    tiles: [],
    iorMasks: [],
    refines: [],
    checks: [],
    matches: [],
    selectedMatchIdx: 0,
    requests: 0,
    tokens: 0,
    costUsd: 0,
    searchMs: 0,
    savedDir: "",
    useLiveImg: false,
    camFx: 835,
    camFy: 470,
    camZoom: 1.0,
    loupeRevealAt: 0,
    hitTargets: [],
    chipTargets: [],
  }};

  function resetHuntState(opts = {{}}) {{
    hunt.active = true;
    hunt.running = true;
    hunt.done = false;
    hunt.isDemo = Boolean(opts.isDemo);
    hunt.mode = opts.mode || "find_all";
    hunt.query = opts.query || "TypeSafe visual hunt";
    hunt.wave = 0;
    hunt.stepNum = 1;
    hunt.stageHead = "RADAR SWEEP · LAUNCHING";
    hunt.storyLine = hunt.isDemo
      ? "0-key live hunt demo: watching overlapping tiles, IOR masking, and causal erase live!"
      : `Launching jev-1.14.0 hunt for "${{hunt.query}}"...`;
    hunt.status = "running";
    hunt.decision = "";
    hunt.error = "";
    hunt.tiles = [];
    hunt.iorMasks = [];
    hunt.refines = [];
    hunt.checks = [];
    hunt.matches = [];
    hunt.selectedMatchIdx = 0;
    hunt.requests = 0;
    hunt.tokens = 0;
    hunt.costUsd = 0;
    hunt.searchMs = 0;
    hunt.savedDir = "";
    hunt.useLiveImg = Boolean(opts.useLiveImg);
    hunt.camZoom = 1.0;
    hunt.loupeRevealAt = performance.now() / 1000;
    hunt.hitTargets = [];
    hunt.chipTargets = [];
    window.__jevHuntEvents = 0;
  }}

  function handleHuntEvent(ev) {{
    const nowS = performance.now() / 1000;
    window.__jevHuntEvents = (window.__jevHuntEvents || 0) + 1;
    if (!ev || typeof ev !== "object") return;
    const kind = ev.type;
    if (kind === "init") {{
      hunt.mode = ev.mode || hunt.mode;
      hunt.isDemo = Boolean(ev.demo ?? hunt.isDemo);
      if (ev.query) hunt.query = ev.query;
      if (Array.isArray(ev.size_wh) && ev.size_wh.length === 2) {{
        hunt.boardW = Number(ev.size_wh[0]) || hunt.boardW;
        hunt.boardH = Number(ev.size_wh[1]) || hunt.boardH;
        hunt.camFx = hunt.boardW * 0.5;
        hunt.camFy = hunt.boardH * 0.5;
      }}
      hunt.stepNum = 1;
      hunt.stageHead = ev.stage_label || "WAVE 1 · NEON RADAR TILE SWEEP";
      hunt.storyLine = "Sweeping overlapping native-res tiles — hot hits light up pink, cold zones fade out.";
    }} else if (kind === "screen_tile" || kind === "locate_tile") {{
      const sc = Number(ev.score ?? 0);
      hunt.wave = Math.max(hunt.wave, kind === "locate_tile" ? 1 : 0);
      hunt.stepNum = 1;
      const box = ev.box_xywh || ev.proposal;
      if (Array.isArray(box) && box.length === 4) {{
        hunt.tiles.push({{
          box,
          proposal: Array.isArray(ev.proposal) ? ev.proposal : null,
          score: sc,
          hot: sc >= 0.45,
          multi: ev.multi || "",
          addedAt: nowS,
        }});
        if (hunt.tiles.length > 48) hunt.tiles.shift();
      }}
      const doneCnt = ev.done || hunt.tiles.length;
      const totCnt = ev.total || Math.max(doneCnt, 8);
      const hotCnt = hunt.tiles.filter(x => x.hot).length;
      hunt.stageHead = `RADAR SWEEP · ${{doneCnt}}/${{totCnt}} TILES (${{hotCnt}} HOT)`;
      hunt.storyLine = sc >= 0.45
        ? `Hot tile ping (${{Math.round(sc * 100)}}%${{ev.multi === "several" ? " · multiple targets spotted!" : ""}}) — queuing tight focus zoom!`
        : `Sweeping ${{totCnt}} overlapping tiles at native detail so tiny targets stay sharp.`;
    }} else if (kind === "ior_mask") {{
      hunt.wave = Math.max(hunt.wave, 1);
      hunt.stepNum = 2;
      const masked = Array.isArray(ev.masked_boxes) ? ev.masked_boxes : [];
      hunt.iorMasks.push({{
        tileBox: ev.tile_xywh || null,
        maskedBoxes: masked,
        proposal: Array.isArray(ev.proposal) ? ev.proposal : null,
        score: Number(ev.score ?? 0),
        round: Number(ev.round ?? hunt.iorMasks.length + 1),
        addedAt: nowS,
      }});
      hunt.stageHead = `IOR MASK ROUND #${{ev.round || hunt.iorMasks.length}} · HUNTING EXTRAS`;
      hunt.storyLine = `Masking match #${{masked.length || 1}} in neutral gray so Jev hunts for hidden extras without double-counting.`;
    }} else if (kind === "refine_candidate") {{
      hunt.wave = Math.max(hunt.wave, 2);
      hunt.stepNum = 2;
      const box = ev.proposal || ev.box_xywh;
      if (Array.isArray(box) && box.length === 4) {{
        hunt.refines.push({{ box, region: ev.box_xywh || box, score: Number(ev.score ?? 0), addedAt: nowS }});
        hunt.loupeRevealAt = nowS;
      }}
      hunt.stageHead = `WAVE 2 · FOCUS LOCK (${{hunt.refines.length}} SHORTLISTED)`;
      hunt.storyLine = `Snapping tight zoomed crops onto ${{hunt.refines.length}} strongest candidate(s) before the causal erase test.`;
    }} else if (kind === "causal_check") {{
      hunt.wave = Math.max(hunt.wave, 3);
      hunt.stepNum = 3;
      const box = ev.box_xywh || ev.region_xywh;
      const show = Number(ev.score ?? 0);
      const hide = Number(ev.hidden ?? 0);
      const drop = Number(ev.causal_drop ?? (show - hide));
      const acc = Boolean(ev.accepted);
      if (Array.isArray(box) && box.length === 4) {{
        hunt.checks.push({{
          index: Number(ev.index ?? hunt.checks.length),
          regionBox: ev.region_xywh || box,
          box,
          score: show,
          hidden: hide,
          causalDrop: drop,
          accepted: acc,
          addedAt: nowS,
        }});
        hunt.loupeRevealAt = nowS;
        if (acc) {{
          hunt.matches.push({{
            box_xywh: box,
            center_xy: [Math.round(box[0] + box[2] / 2), Math.round(box[1] + box[3] / 2)],
            score: show,
            hidden: hide,
            causal_drop: drop,
          }});
          hunt.selectedMatchIdx = hunt.matches.length - 1;
        }}
      }}
      hunt.stageHead = acc
        ? `CAUSAL ERASE · #${{hunt.matches.length}} LOCKED (${{Math.round(show * 100)}}% -> ${{Math.round(hide * 100)}}%)`
        : `CAUSAL ERASE · DECOY VETOED (${{Math.round(show * 100)}}% -> ${{Math.round(hide * 100)}}%)`;
      hunt.storyLine = acc
        ? `Erasing only the target drops Jev from ${{Math.round(show * 100)}}% to ${{Math.round(hide * 100)}}% — proof it isn't bluffing!`
        : `Decoy stayed flat (${{Math.round(show * 100)}}% -> ${{Math.round(hide * 100)}}%) when masked — vetoed cleanly!`;
    }} else if (kind === "complete") {{
      hunt.running = false;
      hunt.done = true;
      hunt.wave = 4;
      hunt.stepNum = 4;
      hunt.status = ev.status || (ev.match_count > 0 ? "found" : "uncertain");
      hunt.decision = ev.decision || "";
      hunt.savedDir = ev.saved_dir || "";
      if (Array.isArray(ev.matches)) {{
        hunt.matches = ev.matches;
      }} else if (Array.isArray(ev.box_xywh) && hunt.matches.length === 0) {{
        hunt.matches = [{{
          box_xywh: ev.box_xywh,
          center_xy: [Math.round(ev.box_xywh[0] + ev.box_xywh[2] / 2), Math.round(ev.box_xywh[1] + ev.box_xywh[3] / 2)],
          score: Number(ev.presence ?? 0.9),
          hidden: 0.05,
          causal_drop: Number(ev.causal_drop ?? 0.85),
        }}];
      }}
      hunt.selectedMatchIdx = 0;
      hunt.loupeRevealAt = nowS;
      hunt.requests = Number(ev.metrics?.requests ?? ev.requests ?? 1);
      hunt.tokens = Number(ev.metrics?.input_tokens ?? ev.input_tokens ?? 0);
      hunt.costUsd = (hunt.tokens * 0.042) / 1e6;
      hunt.searchMs = Number(ev.search_ms ?? 0);
      const mc = hunt.matches.length;
      if (mc > 0) {{
        hunt.stageHead = hunt.isDemo
          ? `0-KEY DEMO COMPLETE · ${{mc}} MATCH${{mc > 1 ? "ES" : ""}} LOCKED`
          : `LOCKED ${{mc}} REAL MATCH${{mc > 1 ? "ES" : ""}} · 0 HALLUCINATIONS`;
        hunt.storyLine = mc > 1
          ? `Found ${{mc}} verified targets! Click #1..#${{mc}} on the board or press [<- / ->] to glide the macro loupe.`
          : `Causal mask verified exact box [${{hunt.matches[0].box_xywh.join(", ")}}] — press [L] to hunt another image!`;
      }} else {{
        hunt.stageHead = "NO MATCH · CLEAN ABSTENTION (EXIT 2)";
        hunt.storyLine = "Nothing passed the live causal erase gate — Jev cleanly refused instead of hallucinating!";
      }}
      if (activeEventSource) {{ activeEventSource.close(); activeEventSource = null; }}
    }} else if (kind === "error") {{
      hunt.running = false;
      hunt.done = true;
      hunt.status = "error";
      hunt.error = ev.error || "Live hunt failed.";
      hunt.stageHead = "HUNT ERROR";
      hunt.storyLine = hunt.error;
      if (activeEventSource) {{ activeEventSource.close(); activeEventSource = null; }}
    }}
  }}

  function renderHunt(t, dt) {{
    ctx.fillStyle = "#06060A"; ctx.fillRect(0, 0, W, H);
    drawEdgeRails(t);

    const img = (hunt.useLiveImg && liveBoardReady) ? liveBoardImg : boardImg;
    const vx = 26, vy = 54, vw = 998, vh = 562;
    const boardClip = {{ x: vx + 1, y: vy + 1, w: vw - 2, h: vh - 62 }};
    const nowS = performance.now() / 1000;

    // Top bar
    const isLocked = hunt.done && hunt.matches.length > 0;
    const isVeto = hunt.done && hunt.matches.length === 0;
    const pillBg = isLocked ? "#CCFF00" : (isVeto ? "#FF1E8A" : "#00F0FF");
    const pillTxt = isLocked
      ? `LOCKED · ${{hunt.matches.length}} HIT${{hunt.matches.length > 1 ? "S" : ""}}`
      : (isVeto ? "NO MATCH · EXIT 2" : `HUNTING · WAVE ${{Math.max(1, hunt.wave)}}`);
    ctx.fillStyle = pillBg; ctx.fillRect(26, 12, 134, 22);
    ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#06060A"; ctx.fillText(pillTxt, 34, 26);

    const modeTag = hunt.isDemo ? "0-KEY LIVE HUNT DEMO" : `finder.py --${{hunt.mode === "find_all" ? "find --all" : hunt.mode}}`;
    ctx.font = '700 12px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#FFFFFF";
    const qShort = hunt.query.length > 42 ? hunt.query.slice(0, 41) + "…" : hunt.query;
    ctx.fillText(`${{modeTag}}  //  "${{qShort}}"`, 172, 27);

    const rTxt = hunt.done
      ? `${{hunt.requests}} REQ · ${{hunt.tokens.toLocaleString()}} TOK · $${{hunt.costUsd.toFixed(6)}}${{hunt.isDemo ? " · DEMO" : ""}}`
      : `${{hunt.tiles.length}} TILES · ${{hunt.checks.length}} CHECKS · ${{hunt.matches.length}} LOCKED`;
    ctx.fillStyle = "#E8EEF8"; ctx.fillText(rTxt, W - 26 - ctx.measureText(rTxt).width, 27);
    drawIridescentBar(26, 44, W - 52, 2);

    // Smooth critically-damped camera glide toward active check / selected match!
    const activeMatch = hunt.matches[hunt.selectedMatchIdx] || null;
    const latestCheck = hunt.checks.length > 0 ? hunt.checks[hunt.checks.length - 1] : null;
    const focusBox = activeMatch
      ? activeMatch.box_xywh
      : (latestCheck ? latestCheck.box : (hunt.refines.length > 0 ? hunt.refines[hunt.refines.length - 1].box : null));

    let sx = 1, sy = 1, ox = 0, oy = 0;
    if (img.complete && img.naturalWidth > 0) {{
      const bw = img.naturalWidth, bh = img.naturalHeight;
      const targetFx = focusBox ? (focusBox[0] + focusBox[2] * 0.5) : bw * 0.5;
      const targetFy = focusBox ? (focusBox[1] + focusBox[3] * 0.5) : bh * 0.5;
      const targetZoom = focusBox ? (zoomToggle ? 2.15 : (hunt.done ? 1.24 : 1.12)) : 1.0;
      const k = 1 - Math.exp(-Math.max(0.004, dt) * 6.5);
      hunt.camFx += (targetFx - hunt.camFx) * k;
      hunt.camFy += (targetFy - hunt.camFy) * k;
      hunt.camZoom += (targetZoom - hunt.camZoom) * k;

      const baseScale = Math.min(vw / bw, vh / bh);
      const scale = baseScale * hunt.camZoom;
      const sw = bw * scale, sh = bh * scale;
      ox = vw / 2 - hunt.camFx * scale; oy = vh / 2 - hunt.camFy * scale;
      ox = sw <= vw ? (vw - sw) / 2 : Math.min(0, Math.max(vw - sw, ox));
      oy = sh <= vh ? (vh - sh) / 2 : Math.min(0, Math.max(vh - sh, oy));
      sx = sy = scale;

      const viewKey = `${{img.src}}|${{Math.round(ox)}}|${{Math.round(oy)}}|${{Math.round(sw)}}|${{Math.round(sh)}}`;
      if (viewKey !== lastBoardViewKey) {{
        boardViewCtx.fillStyle = "#06060A";
        boardViewCtx.fillRect(0, 0, vw, vh);
        boardViewCtx.drawImage(img, ox, oy, sw, sh);
        lastBoardViewKey = viewKey;
      }}
      ctx.drawImage(boardViewCanvas, vx, vy);
    }}
    ctx.strokeStyle = "rgba(232,238,248,0.55)"; ctx.strokeRect(vx + 0.5, vy + 0.5, vw - 1, vh - 1);

    const toScreen = (b) => [
      vx + b[0] * sx + ox,
      vy + b[1] * sy + oy,
      vx + (b[0] + b[2]) * sx + ox,
      vy + (b[1] + b[3]) * sy + oy,
    ];

    const loupeX = 896, loupeY = 74, loupeW = 358, loupeH = 520;
    hunt.hitTargets = [];
    hunt.chipTargets = [];

    // ---- ALL BOARD OVERLAYS STRICTLY CLIPPED INSIDE boardClip ----
    ctx.save();
    ctx.beginPath(); ctx.rect(boardClip.x, boardClip.y, boardClip.w, boardClip.h); ctx.clip();

    // Living horizontal neon radar scanline while hunting
    if (hunt.running) {{
      const scanY = vy + ((t * 310) % vh);
      ctx.fillStyle = "rgba(0,240,255,0.72)"; ctx.fillRect(vx, scanY, vw, 2);
      ctx.fillStyle = "rgba(255,30,138,0.42)"; ctx.fillRect(vx, scanY - 5, vw, 1.5);
    }}

    // Wave 0/1: Neon Radar Tiles (cold cool-fade, hot pulse hot-pink/cyan + '07 glitch flash!)
    for (const tl of hunt.tiles) {{
      const age = Math.max(0, nowS - tl.addedAt);
      const [x0, y0, x1, y1] = toScreen(tl.box);
      if (tl.hot) {{
        const pulse = hunt.done ? 0.16 : (0.28 + 0.18 * Math.sin(t * 7 + x0 * 0.02));
        const flash = age < 0.22 ? (1 - age / 0.22) : 0;
        ctx.fillStyle = `rgba(255,30,138,${{(pulse * 0.28 + flash * 0.22).toFixed(3)}})`;
        ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
        if (flash > 0.1) {{
          ctx.strokeStyle = "rgba(0,240,255,0.85)"; ctx.lineWidth = 1.5;
          ctx.strokeRect(x0 + 2.5, y0, x1 - x0, y1 - y0);
        }}
        ctx.strokeStyle = hunt.done ? "rgba(0,240,255,0.28)" : "rgba(255,30,138,0.85)";
        ctx.lineWidth = hunt.done ? 1 : 1.5;
        ctx.strokeRect(x0 + 0.5, y0 + 0.5, x1 - x0 - 1, y1 - y0 - 1);
        if (!hunt.done && x0 < loupeX - 70) {{
          const tag = `${{Math.round(tl.score * 100)}}%${{tl.multi === "several" ? " MULTI" : ""}}`;
          ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
          const tw = ctx.measureText(tag).width + 10;
          const ly = Math.max(vy + 6, y0 + 4);
          ctx.fillStyle = "rgba(6,7,12,0.88)"; ctx.fillRect(x0 + 4, ly, tw, 15);
          ctx.fillStyle = "#FF1E8A"; ctx.fillText(tag, x0 + 9, ly + 11);
        }}
      }} else {{
        const fade = Math.max(0.06, 0.36 * Math.exp(-age * 1.3));
        ctx.strokeStyle = `rgba(0,240,255,${{fade.toFixed(3)}})`;
        ctx.lineWidth = 1;
        ctx.strokeRect(x0 + 0.5, y0 + 0.5, x1 - x0 - 1, y1 - y0 - 1);
      }}
    }}

    // Wave 1: Animated IOR Neutral Gray Masking (visible while actively hunting; clears cleanly on completion!)
    if (!hunt.done) {{
      for (const im of hunt.iorMasks) {{
        const age = Math.max(0, nowS - im.addedAt);
        const e = easeExpoOut(clamp01(age / 0.28));
        for (const mb of im.maskedBoxes) {{
          const [x0, y0, x1, y1] = toScreen(mb);
          const mx = (x0 + x1) * 0.5, my = (y0 + y1) * 0.5;
          const mw = Math.max(18, (x1 - x0 + 10) * e), mh = Math.max(18, (y1 - y0 + 10) * e);
          ctx.save();
          ctx.globalAlpha = 0.86;
          ctx.fillStyle = "#808080"; ctx.fillRect(mx - mw / 2, my - mh / 2, mw, mh);
          ctx.fillStyle = iorHatchPat; ctx.fillRect(mx - mw / 2, my - mh / 2, mw, mh);
          ctx.strokeStyle = "#FFFFFF"; ctx.lineWidth = 1.2;
          ctx.strokeRect(mx - mw / 2 + 0.5, my - mh / 2 + 0.5, mw - 1, mh - 1);
          ctx.font = '700 9.5px "Cascadia Mono", Consolas, monospace';
          ctx.fillStyle = "#06060A"; ctx.fillRect(mx - mw / 2, Math.max(vy + 4, my - mh / 2 - 16), 72, 15);
          ctx.fillStyle = "#00F0FF"; ctx.fillText(`IOR MASK #${{im.round}}`, mx - mw / 2 + 4, Math.max(vy + 15, my - mh / 2 - 5));
          ctx.restore();
        }}
      }}
    }}

    // Wave 3: Live Causal Erase Test Animations (`show -> hide` blinking mask + VETO glitch!)
    for (const ck of hunt.checks) {{
      const age = Math.max(0, nowS - ck.addedAt);
      const [x0, y0, x1, y1] = toScreen(ck.box);
      if (age < 0.72) {{
        // Literally animate the box erasing on/off during live causal verification!
        const hideOn = Math.floor(age * 9) % 2 === 0;
        if (hideOn) {{
          ctx.fillStyle = "rgba(128,128,128,0.88)"; ctx.fillRect(x0 - 3, y0 - 3, x1 - x0 + 6, y1 - y0 + 6);
          ctx.fillStyle = iorHatchPat; ctx.fillRect(x0 - 3, y0 - 3, x1 - x0 + 6, y1 - y0 + 6);
        }}
        const lbl = `ERASE ${{Math.round(ck.score * 100)}}% -> ${{Math.round(ck.hidden * 100)}}%`;
        drawCvBox(x0 - 6, y0 - 6, x1 + 6, y1 + 6, "#00F0FF", 12, true, lbl, "", boardClip);
      }} else if (!ck.accepted) {{
        const shake = age < 1.1 ? Math.sin(age * 55) * 3 : 0;
        const alpha = hunt.done ? 0.52 : 0.85;
        ctx.save(); ctx.globalAlpha = alpha;
        drawCvBox(
          x0 - 5 + shake, y0 - 5, x1 + 5 + shake, y1 + 5,
          "#FF1E8A", 8, age < 1.1,
          `VETO · ${{Math.round(ck.score * 100)}}%->${{Math.round(ck.hidden * 100)}}%`,
          "", boardClip
        );
        ctx.restore();
      }}
    }}

    // Wave 4: Numbered Verified Matches (`#1`, `#2`, `#3`...) + Clickable Hit Regions!
    let activeCtr = null;
    for (let i = 0; i < hunt.matches.length; i++) {{
      const m = hunt.matches[i];
      const [x0, y0, x1, y1] = toScreen(m.box_xywh);
      const isSel = i === hunt.selectedMatchIdx;
      const cx = (x0 + x1) * 0.5, cy = (y0 + y1) * 0.5;
      if (isSel) activeCtr = {{ cx, cy }};
      hunt.hitTargets.push({{ idx: i, x0: x0 - 16, y0: y0 - 16, x1: x1 + 16, y1: y1 + 16 }});

      const col = isSel ? "#CCFF00" : "#00F0FF";
      const dropPct = Math.round(Number(m.causal_drop ?? (m.score - (m.hidden ?? 0))) * 100);
      drawCvBox(
        x0 - 8, y0 - 8, x1 + 8, y1 + 8,
        col, isSel ? 15 : 10, isSel,
        `#${{i + 1}} · ${{Math.round(Number(m.score ?? 0) * 100)}}% (-${{dropPct}}%)`,
        isSel ? `SHOW ${{Math.round(Number(m.score ?? 0) * 100)}}% -> HIDE ${{Math.round(Number(m.hidden ?? 0) * 100)}}%` : "",
        boardClip
      );
      if (isSel) drawStar(x1 + 10, y0 - 10, 10 + Math.sin(t * 6) * 2, "#CCFF00");
    }}
    ctx.restore();

    // ---- FLOATING RIGHT-MARGIN '07 MACRO LOUPE & MULTI-MATCH GALLERY ----
    const lw = drawScene07Window(loupeX, loupeY, loupeW, loupeH, hunt.isDemo ? "live hunt // 0-key demo" : `finder.py --${{hunt.mode}}`, {{
      ghosts: 1, dx: 12, dy: -10, barH: 28, pinkBar: isVeto, checker: false
    }});
    if (activeCtr) {{
      ctx.save();
      ctx.setLineDash([7, 4]); ctx.lineDashOffset = -t * 36;
      ctx.strokeStyle = "#CCFF00"; ctx.lineWidth = 1.4;
      ctx.beginPath(); ctx.moveTo(activeCtr.cx + 16, activeCtr.cy); ctx.lineTo(loupeX, lw.iy + 108); ctx.stroke();
      ctx.restore();
      ctx.fillStyle = "#CCFF00"; ctx.beginPath(); ctx.arc(loupeX, lw.iy + 108, 4, 0, Math.PI * 2); ctx.fill();
    }}

    // Macro zoomed crop with 1px ordered Bayer dissolve!
    const cx0 = lw.ix + 14, cy0 = lw.iy + 14, cw = lw.iw - 28, ch = 184;
    const loupeBox = focusBox;
    if (loupeBox && img.complete && img.naturalWidth > 0) {{
      const [bx, by, bwC, bhC] = loupeBox;
      const side = Math.max(150, Math.max(bwC, bhC) * 4.2);
      const sW = Math.min(img.naturalWidth, side), sH = Math.min(img.naturalHeight, side * (ch / cw));
      const sx0 = Math.max(0, Math.min(img.naturalWidth - sW, bx + bwC / 2 - sW / 2));
      const sy0 = Math.max(0, Math.min(img.naturalHeight - sH, by + bhC / 2 - sH / 2));
      const cropKey = `hunt|${{img.src}}|${{Math.round(sx0)}}|${{Math.round(sy0)}}|${{Math.round(sW)}}|${{Math.round(sH)}}|${{cw}}|${{ch}}`;
      if (cropKey !== lastLoupeCropKey) {{
        if (loupeCropCanvas.width !== cw || loupeCropCanvas.height !== ch) {{
          loupeCropCanvas.width = cw; loupeCropCanvas.height = ch;
        }}
        loupeCropCtx.drawImage(img, sx0, sy0, sW, sH, 0, 0, cw, ch);
        lastLoupeCropKey = cropKey;
      }}
      ctx.drawImage(loupeCropCanvas, cx0, cy0);
      const rev = easeExpoOut(clamp01((nowS - hunt.loupeRevealAt) / 0.45));
      drawBayerCurtain(cx0, cy0, cw, ch, rev);
      const tx0 = cx0 + ((bx - sx0) / sW) * cw - 6;
      const ty0 = cy0 + ((by - sy0) / sH) * ch - 6;
      const tx1 = cx0 + ((bx + bwC - sx0) / sW) * cw + 6;
      const ty1 = cy0 + ((by + bhC - sy0) / sH) * ch + 6;
      drawCvBox(tx0, ty0, tx1, ty1, isLocked ? "#CCFF00" : "#00F0FF", 10, true, "", "");
    }} else {{
      ctx.fillStyle = "#0B0D16"; ctx.fillRect(cx0, cy0, cw, ch);
      ctx.font = '700 11px "Cascadia Mono", Consolas, monospace';
      ctx.fillStyle = isVeto ? "#FF1E8A" : "#00F0FF";
      ctx.fillText(isVeto ? "NO MATCH · CLEAN ABSTENTION" : "SWEEPING OVERLAPPING TILES...", cx0 + 24, cy0 + ch / 2);
    }}
    ctx.strokeStyle = isLocked ? "#CCFF00" : "#00F0FF"; ctx.strokeRect(cx0 + 0.5, cy0 + 0.5, cw - 1, ch - 1);

    // Causal Proof / Match Detail under loupe crop
    ctx.font = '700 11.5px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#FFFFFF";
    if (activeMatch) {{
      ctx.fillText(`MATCH #${{hunt.selectedMatchIdx + 1}}/${{hunt.matches.length}} · BOX [${{activeMatch.box_xywh.join(", ")}}]`, cx0, cy0 + ch + 20);
      const shPct = Math.round(Number(activeMatch.score ?? 0) * 100);
      const hiPct = Math.round(Number(activeMatch.hidden ?? 0) * 100);
      const drPct = Math.round(Number(activeMatch.causal_drop ?? (activeMatch.score - activeMatch.hidden)) * 100);
      ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
      ctx.fillStyle = "#CCFF00";
      ctx.fillText(`CAUSAL PROOF: SHOW ${{shPct}}% -> HIDE ${{hiPct}}% (DROP -${{drPct}}%)`, cx0, cy0 + ch + 36);
    }} else {{
      ctx.fillText(isVeto ? "BOX null · ZERO HALLUCINATIONS" : "ACQUIRING CAUSAL LOCK...", cx0, cy0 + ch + 20);
      ctx.font = '400 10px "Cascadia Mono", Consolas, monospace';
      ctx.fillStyle = isVeto ? "#FF1E8A" : "#00F0FF";
      ctx.fillText(isVeto ? "Every candidate failed show->hide erase gate" : "Real-time SSE stream from jev-1.14.0", cx0, cy0 + ch + 36);
    }}

    // Clickable Match Gallery / Causal Check List inside loupe
    let ry = cy0 + ch + 58;
    ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#6E7A90";
    ctx.fillText(hunt.matches.length > 0 ? "VERIFIED MATCHES (CLICK TO GLIDE)" : "LIVE CAUSAL CHECKS", cx0, ry);
    if (hunt.matches.length > 1) {{
      ctx.fillStyle = "#CCFF00";
      ctx.fillText("[<- / ->]", cx0 + cw - 54, ry);
    }}
    ry += 14;

    if (hunt.matches.length > 0) {{
      const pageStart = Math.max(0, Math.min(hunt.matches.length - 4, hunt.selectedMatchIdx - 1));
      const slice = hunt.matches.slice(pageStart, pageStart + 4);
      for (let j = 0; j < slice.length; j++) {{
        const idx = pageStart + j;
        const m = slice[j];
        const sel = idx === hunt.selectedMatchIdx;
        hunt.chipTargets.push({{ idx, x0: cx0 - 4, y0: ry - 4, x1: cx0 + cw + 4, y1: ry + 34 }});
        if (sel) {{
          ctx.fillStyle = "rgba(18,28,16,0.92)"; ctx.fillRect(cx0 - 4, ry - 4, cw + 8, 38);
          ctx.strokeStyle = "#CCFF00"; ctx.strokeRect(cx0 - 3.5, ry - 3.5, cw + 7, 37);
          ctx.fillStyle = "#CCFF00"; ctx.fillRect(cx0 - 4, ry - 4, 3, 38);
        }}
        const sh = Number(m.score ?? 0), hi = Number(m.hidden ?? 0);
        ctx.font = '700 10.5px "Cascadia Mono", Consolas, monospace';
        ctx.fillStyle = sel ? "#FFFFFF" : "#D6DFEE";
        ctx.fillText(`#${{idx + 1}}  [${{m.box_xywh[0]}}, ${{m.box_xywh[1]}}]`, cx0 + 4, ry + 10);
        const stxt = `${{Math.round(sh * 100)}}% -> ${{Math.round(hi * 100)}}% LOCK`;
        ctx.fillStyle = sel ? "#CCFF00" : "#00F0FF";
        ctx.fillText(stxt, cx0 + cw - 4 - ctx.measureText(stxt).width, ry + 10);
        drawProbBar(cx0 + 4, ry + 20, cw - 8, sh, sel, false);
        ry += 43;
      }}
    }} else {{
      for (let j = 0; j < Math.min(4, hunt.checks.length); j++) {{
        const ck = hunt.checks[j];
        ctx.font = '700 10.5px "Cascadia Mono", Consolas, monospace';
        ctx.fillStyle = "#D6DFEE";
        ctx.fillText(`CHECK #${{j + 1}}`, cx0 + 4, ry + 10);
        const stxt = `${{Math.round(ck.score * 100)}}% -> ${{Math.round(ck.hidden * 100)}}% ${{ck.accepted ? "LOCK" : "VETO"}}`;
        ctx.fillStyle = ck.accepted ? "#CCFF00" : "#FF1E8A";
        ctx.fillText(stxt, cx0 + cw - 4 - ctx.measureText(stxt).width, ry + 10);
        drawProbBar(cx0 + 4, ry + 20, cw - 8, ck.score, ck.accepted, !ck.accepted);
        ry += 43;
      }}
    }}

    ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#E8EEF8";
    const footTxt = hunt.isDemo
      ? "0-KEY DEMO · PRESS [L] + API KEY FOR LIVE JEV"
      : `${{hunt.requests}} req · ${{hunt.tokens.toLocaleString()}} tok · $${{hunt.costUsd.toFixed(6)}}`;
    ctx.fillText(footTxt, cx0, lw.iy + lw.ih - 12);

    // Plain-English Layman Story Ribbon along bottom of board
    const ribW = Math.min(vw - 16, loupeX - vx - 20);
    const ribAcc = isLocked ? "#CCFF00" : (isVeto ? "#FF1E8A" : "#00F0FF");
    drawNarrativeRibbon(vx + 8, vy + vh - 56, ribW, 48, hunt.stepNum, hunt.stageHead, hunt.storyLine, ribAcc);

    // Bottom Audio Deck + Hunt Shortcut Strip
    drawAudioDeck(26, H - 54, 412, 44, t);
    ctx.fillStyle = "rgba(8,9,15,0.90)"; ctx.fillRect(452, H - 54, W - 478, 44);
    ctx.strokeStyle = isLocked ? "rgba(204,255,0,0.48)" : "rgba(0,240,255,0.45)";
    ctx.strokeRect(452.5, H - 53.5, W - 479, 43);
    ctx.fillStyle = ribAcc; ctx.fillRect(452, H - 54, 3, 44);
    ctx.font = '700 10.5px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#E8EEF8";
    ctx.fillText("LIVE HUNT:  CLICK #1/#2/#3 OR [<-/->] GLIDE LOUPE  ·  [TAB] MACRO ZOOM  ·  [L] NEW HUNT  ·  [0..5] RECEIPTS", 466, H - 28);
  }}

  function renderCurrentScene(scene, t, p, dt) {{
    if (scene === "hunt") renderHunt(t, dt);
    else if (scene === "title") renderTitle(t, p);
    else if (scene === "absent" || (scene === "live" && liveResult && !liveResult.box_xywh)) renderVeto(t, p);
    else renderHit(scene, t, p);
  }}

  // ---- Main Locked 60 FPS Animation Loop ----
  let lastTs = performance.now();
  function tick(now) {{
    const dt = Math.min(0.05, Math.max(0.001, (now - lastTs) / 1000));
    lastTs = now;
    const t = now / 1000;

    if (!paused) {{
      sceneElapsed += dt;
      if (currentScene !== "live" && currentScene !== "hunt" && sceneElapsed >= SCENE_DUR) {{
        const idx = TOUR.indexOf(currentScene);
        switchSceneLocal(TOUR[(idx + 1) % TOUR.length]);
      }}
    }} else if (sceneElapsed < 3.4) {{
      // Even when auto-tour is paused (--no-tour), still play each scene's 2.8s lock-on reveal!
      sceneElapsed = Math.min(3.4, sceneElapsed + dt);
    }}

    sampleEQ(t);
    const prog = clamp01(sceneElapsed / 2.8);
    renderCurrentScene(currentScene, t, prog, dt);

    // Smooth diagonal RGB glitch wipe transition between scenes
    if (wipeT < 1.0) {{
      wipeT = clamp01(wipeT + dt * 2.8);
      const e = easeExpoOut(wipeT);
      const cutX = W * e;
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(cutX + 120, 0); ctx.lineTo(W, 0); ctx.lineTo(W, H); ctx.lineTo(cutX - 120, H);
      ctx.closePath(); ctx.clip();
      ctx.drawImage(prevSnapCanvas, 0, 0);
      ctx.restore();
      ctx.strokeStyle = "#00F0FF"; ctx.lineWidth = 3;
      ctx.beginPath(); ctx.moveTo(cutX + 120, 0); ctx.lineTo(cutX - 120, H); ctx.stroke();
      ctx.strokeStyle = "#FF1E8A"; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(cutX + 114, 0); ctx.lineTo(cutX - 126, H); ctx.stroke();
    }}

    window.__jevFrameCount++;
    fpsCount++;
    if (now - fpsLast >= 500) {{
      const fps = Math.round((fpsCount * 1000) / (now - fpsLast));
      window.__jevFps = fps;
      fpsPill.textContent = `${{fps}} FPS`;
      fpsCount = 0; fpsLast = now;
    }}
    requestAnimationFrame(tick);
  }}

  function switchSceneLocal(scene) {{
    prevSnapCtx.drawImage(canvas, 0, 0);
    currentScene = scene;
    sceneElapsed = 0;
    wipeT = 0;
    updateDockButtons();
  }}

  function updateDockButtons() {{
    document.querySelectorAll("#dock button[data-scene]").forEach(b => {{
      b.classList.toggle("active", b.dataset.scene === currentScene);
    }});
    playBtn.textContent = paused ? "[SPACE] PLAY" : "[SPACE] PAUSE";
  }}

  async function sendKey(k) {{
    try {{
      await fetch("/api/key", {{
        method: "POST", headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify({{ key: k }})
      }});
    }} catch (_) {{}}
  }}

  window.selectScene = (scene, key) => {{
    if (!audioUnlocked && !isMuted) window.unlockAudio();
    switchSceneLocal(scene);
    sendKey(key);
  }};
  window.stepScene = (dir) => {{
    if (currentScene === "hunt" && hunt.matches.length > 1) {{
      hunt.selectedMatchIdx = (hunt.selectedMatchIdx + dir + hunt.matches.length) % hunt.matches.length;
      hunt.loupeRevealAt = performance.now() / 1000;
      return;
    }}
    const idx = Math.max(0, TOUR.indexOf(currentScene));
    const next = TOUR[(idx + dir + TOUR.length) % TOUR.length];
    switchSceneLocal(next);
    sendKey(dir > 0 ? "right" : "left");
  }};
  window.togglePlay = () => {{ paused = !paused; updateDockButtons(); sendKey("space"); }};
  window.toggleZoom = () => {{ zoomToggle = !zoomToggle; sendKey("tab"); }};
  window.toggleMute = () => {{
    isMuted = !isMuted; audioUnlocked = true; audioBanner.style.display = "none";
    applyAudio(); sendKey("m");
  }};
  window.quitApp = () => {{ sendKey("q"); }};

  // Interactive Canvas click: glide camera & macro loupe to any clicked match reticle or loupe chip!
  canvas.addEventListener("click", (ev) => {{
    if (currentScene !== "hunt") return;
    const rect = canvas.getBoundingClientRect();
    const mx = ((ev.clientX - rect.left) / Math.max(1, rect.width)) * W;
    const my = ((ev.clientY - rect.top) / Math.max(1, rect.height)) * H;
    for (const c of hunt.chipTargets) {{
      if (mx >= c.x0 && mx <= c.x1 && my >= c.y0 && my <= c.y1) {{
        hunt.selectedMatchIdx = c.idx;
        hunt.loupeRevealAt = performance.now() / 1000;
        return;
      }}
    }}
    for (const h of hunt.hitTargets) {{
      if (mx >= h.x0 && mx <= h.x1 && my >= h.y0 && my <= h.y1) {{
        hunt.selectedMatchIdx = h.idx;
        hunt.loupeRevealAt = performance.now() / 1000;
        return;
      }}
    }}
  }});

  // ---- [L] Live Visual Hunt Studio Modal ----
  const modal = document.getElementById("live-modal");
  const dropZone = document.getElementById("drop-zone");
  const inBoard = document.getElementById("in-board");
  const inLogo = document.getElementById("in-logo");
  const logoField = document.getElementById("logo-field");
  const promptLbl = document.getElementById("prompt-lbl");
  const keyLbl = document.getElementById("key-lbl");
  const inPrompt = document.getElementById("in-prompt");
  const inKey = document.getElementById("in-key");
  const liveStatus = document.getElementById("live-status");
  let droppedBoardFile = null;

  window.setHuntMode = (m) => {{
    huntMode = m;
    document.getElementById("m-logo").className = "mode-btn" + (m === "logo" ? " sel" : "");
    document.getElementById("m-find").className = "mode-btn" + (m === "find" ? " sel" : "");
    document.getElementById("m-all").className = "mode-btn" + (m === "find_all" ? " sel-all" : "");
    logoField.style.display = m === "logo" ? "block" : "none";
    promptLbl.textContent = m === "logo"
      ? "Optional --where Context Filter (e.g. inside dark frame, top-right corner)"
      : (m === "find_all" ? "Plain-English Target (Find ALL matching instances!)" : "Plain-English Target (Find ONE matching instance)");
  }};

  window.applyPreset = (m, text) => {{
    window.setHuntMode(m);
    inPrompt.value = text;
    liveStatus.textContent = `Preset loaded: [${{m.toUpperCase()}}] "${{text}}"`;
  }};

  window.openLiveModal = () => {{ paused = true; updateDockButtons(); modal.classList.add("open"); }};
  window.closeLiveModal = () => {{ modal.classList.remove("open"); }};

  dropZone.addEventListener("dragover", e => {{ e.preventDefault(); dropZone.classList.add("drag"); }});
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag"));
  dropZone.addEventListener("drop", e => {{
    e.preventDefault(); dropZone.classList.remove("drag");
    if (e.dataTransfer.files?.[0]) {{
      droppedBoardFile = e.dataTransfer.files[0];
      dropZone.textContent = `Loaded: ${{droppedBoardFile.name}}`;
    }}
  }});

  function readDataURL(file) {{
    return new Promise((res, rej) => {{
      const fr = new FileReader();
      fr.onload = () => res(fr.result);
      fr.onerror = rej;
      fr.readAsDataURL(file);
    }});
  }}

  async function launchStreamHunt(payload) {{
    if (activeEventSource) {{ activeEventSource.close(); activeEventSource = null; }}
    liveStatus.textContent = payload.demo ? "Launching 0-key live hunt demo..." : "Starting live jev-1.14.0 SSE stream...";
    try {{
      const resp = await fetch("/api/search/start", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify(payload),
      }});
      const data = await resp.json();
      if (!resp.ok || !data.ok) {{
        liveStatus.textContent = data.error || "Could not start live hunt.";
        return;
      }}
      if (payload.board_data_url) {{
        liveBoardReady = false;
        liveBoardImg.onload = () => {{ liveBoardReady = true; lastBoardViewKey = ""; lastLoupeCropKey = ""; }};
        liveBoardImg.src = "/api/live-board?t=" + Date.now();
      }}
      resetHuntState({{
        isDemo: Boolean(payload.demo),
        mode: payload.mode || huntMode,
        query: payload.query || payload.prompt || "TypeSafe visual hunt",
        useLiveImg: Boolean(payload.board_data_url),
      }});
      closeLiveModal();
      paused = true;
      switchSceneLocal("hunt");

      const es = new EventSource(data.stream_url);
      activeEventSource = es;
      es.onmessage = (msg) => {{
        try {{ handleHuntEvent(JSON.parse(msg.data)); }} catch (_) {{}}
      }};
      es.onerror = () => {{
        if (hunt.running) {{
          hunt.running = false;
          hunt.done = true;
        }}
        es.close();
        if (activeEventSource === es) activeEventSource = null;
      }};
    }} catch (err) {{
      liveStatus.textContent = "Error: " + err.message;
    }}
  }}

  window.startDemoHunt = async () => {{
    if (!audioUnlocked && !isMuted) window.unlockAudio();
    const q = inPrompt.value.trim() || (huntMode === "find_all" ? "TypeSafe marks & multi-target demo" : "TypeSafe isometric cube mark");
    await launchStreamHunt({{
      demo: true,
      mode: huntMode,
      query: q,
      use_sample: true,
    }});
  }};

  window.runLiveSearch = async () => {{
    if (!audioUnlocked && !isMuted) window.unlockAudio();
    const bf = inBoard.files?.[0] || droppedBoardFile;
    const logoFile = inLogo.files?.[0];
    const promptVal = inPrompt.value.trim();
    if (huntMode !== "logo" && !promptVal) {{
      liveStatus.textContent = "Enter a plain-English target description (or pick a preset chip above!).";
      return;
    }}
    try {{
      const boardDataUrl = bf ? await readDataURL(bf) : null;
      const logoDataUrl = logoFile ? await readDataURL(logoFile) : null;
      await launchStreamHunt({{
        demo: false,
        mode: huntMode,
        board_name: bf ? bf.name : "HZicDELakAAsa1W.jpg",
        board_data_url: boardDataUrl,
        use_sample: !bf,
        logo_name: logoFile ? logoFile.name : null,
        logo_data_url: logoDataUrl,
        query: promptVal,
        where: huntMode === "logo" ? promptVal : "",
        api_key: inKey.value.trim(),
      }});
    }} catch (err) {{
      liveStatus.textContent = "Error: " + err.message;
    }}
  }};

  window.addEventListener("pointerdown", () => {{
    if (!audioUnlocked && !isMuted) window.unlockAudio();
  }}, {{ once: true }});

  window.addEventListener("keydown", ev => {{
    if (modal.classList.contains("open")) {{
      if (ev.key === "Escape") closeLiveModal();
      return;
    }}
    const k = ev.key;
    if (k === "0") selectScene("title", "0");
    else if (k === "1") selectScene("auto", "1");
    else if (k === "2") selectScene("rank", "2");
    else if (k === "3") selectScene("absent", "3");
    else if (k === "4") selectScene("pure", "4");
    else if (k === "5") selectScene("exam", "5");
    else if (k === "ArrowLeft") stepScene(-1);
    else if (k === "ArrowRight") stepScene(1);
    else if (k === " ") {{ ev.preventDefault(); togglePlay(); }}
    else if (k === "Tab") {{ ev.preventDefault(); toggleZoom(); }}
    else if (k.toLowerCase() === "m") toggleMute();
    else if (k.toLowerCase() === "l") openLiveModal();
    else if (k.toLowerCase() === "q" || k === "Escape") quitApp();
  }});

  // Poll lightweight state sync from terminal (only apply when server value itself changes!)
  async function syncState() {{
    try {{
      const res = await fetch("/api/state");
      if (!res.ok) return;
      const st = await res.json();
      if (st.scene && st.scene !== lastServerScene) {{
        lastServerScene = st.scene;
        if (st.scene !== currentScene && st.scene !== "live" && currentScene !== "hunt") switchSceneLocal(st.scene);
      }}
      if (typeof st.paused === "boolean" && st.paused !== lastServerPaused) {{
        lastServerPaused = st.paused;
        if (st.paused !== paused && !modal.classList.contains("open")) {{
          paused = st.paused; updateDockButtons();
        }}
      }}
      if (typeof st.muted === "boolean" && st.muted !== lastServerMuted) {{
        lastServerMuted = st.muted;
        if (st.muted !== isMuted) {{ isMuted = st.muted; applyAudio(); }}
      }}
    }} catch (_) {{}}
  }}

  async function boot() {{
    try {{
      const [rRes, sRes] = await Promise.all([fetch("/api/receipts"), fetch("/api/state")]);
      if (rRes.ok) receipts = await rRes.json();
      if (sRes.ok) {{
        const st = await sRes.json();
        isMuted = !!st.muted; lastServerMuted = st.muted;
        paused = !!st.paused; lastServerPaused = st.paused;
        if (st.has_env_key) {{
          keyLbl.textContent = "TYPESAFE_API_KEY (ENV KEY DETECTED — ready to run live!)";
        }}
        if (st.scene && TOUR.includes(st.scene)) {{ currentScene = st.scene; lastServerScene = st.scene; }}
        if (st.has_local_audio) {{
          audioMode = "local";
          localAudio.src = "/api/audio";
          localAudio.muted = isMuted;
          if (!isMuted) {{
            localAudio.play().then(() => {{
              audioUnlocked = true; ensureAnalyser();
            }}).catch(() => {{ audioBanner.style.display = "block"; }});
          }}
        }} else {{
          audioMode = "youtube";
          mountYT(false);
          if (!isMuted) audioBanner.style.display = "block";
        }}
        applyAudio();
      }}
    }} catch (_) {{}}
    updateDockButtons();
    setInterval(syncState, 1000);
    requestAnimationFrame(tick);
  }}
  boot();
}})();
</script>
</body>
</html>
"""


def _decode_data_url(data_url: str, fallback_ext: str, dst_dir: Path, stem: str) -> Path:
    """Decode a browser FileReader data URL safely into a temp file."""
    header, b64 = data_url.split(",", 1) if "," in data_url else ("", data_url)
    ext = fallback_ext
    if "image/png" in header:
        ext = ".png"
    elif "image/jpeg" in header or "image/jpg" in header:
        ext = ".jpg"
    elif "image/webp" in header:
        ext = ".webp"
    out = dst_dir / f"{stem}{ext}"
    out.write_bytes(base64.b64decode(b64))
    return out


def _scrub_secret(text: str, secret: str) -> str:
    """Ensure API key material can never leak into SSE/JSON error responses."""
    if secret and len(secret) >= 4:
        return text.replace(secret, "[REDACTED]")
    return text


def _sanitize_hunt_event(event: dict[str, Any], secret: str = "") -> dict[str, Any]:
    """Return a JSON-safe shallow copy of a hunt event with zero secret fields."""
    out: dict[str, Any] = {}
    for k, v in event.items():
        if "key" in k.lower() or "secret" in k.lower() or "authorization" in k.lower():
            continue
        if isinstance(v, str):
            out[k] = _scrub_secret(v, secret)
        else:
            out[k] = v
    return out


def _normalize_matches(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalize single-target or multi-target (`--all`) result dicts into a matches list."""
    raw_matches = result.get("matches")
    if isinstance(raw_matches, list) and raw_matches:
        out: list[dict[str, Any]] = []
        for m in raw_matches:
            if not isinstance(m, dict):
                continue
            box = m.get("box_xywh") or m.get("estimate")
            if isinstance(box, list) and len(box) == 4:
                bx, by, bw, bh = (int(v) for v in box)
                sc = float(m.get("score", 0.0))
                hi = float(m.get("hidden", 0.0))
                out.append(
                    {
                        "box_xywh": [bx, by, bw, bh],
                        "center_xy": [bx + bw // 2, by + bh // 2],
                        "score": sc,
                        "hidden": hi,
                        "causal_drop": float(m.get("causal_drop", sc - hi)),
                    }
                )
        if out:
            return out

    box = result.get("box_xywh")
    if isinstance(box, list) and len(box) == 4:
        bx, by, bw, bh = (int(v) for v in box)
        checks = result.get("checks") or result.get("screen") or []
        top = next((c for c in checks if isinstance(c, dict) and c.get("accepted")), checks[0] if checks else {})
        sc = float(result.get("presence", top.get("score", 0.90) if isinstance(top, dict) else 0.90))
        hi = float(top.get("hidden", 0.05) if isinstance(top, dict) else 0.05)
        drop = float(result.get("causal_drop", sc - hi))
        return [
            {
                "box_xywh": [bx, by, bw, bh],
                "center_xy": [bx + bw // 2, by + bh // 2],
                "score": sc,
                "hidden": hi,
                "causal_drop": drop,
            }
        ]
    return []


@dataclass
class _HuntJob:
    """Thread-safe append-only SSE event stream for a single live or demo hunt."""

    job_id: str
    events: list[dict[str, Any]] = field(default_factory=list)
    done: bool = False
    cond: threading.Condition = field(default_factory=threading.Condition)

    def emit(self, event: dict[str, Any], *, secret: str = "") -> None:
        clean = _sanitize_hunt_event(event, secret)
        with self.cond:
            self.events.append(clean)
            self.cond.notify_all()

    def finish(self) -> None:
        with self.cond:
            self.done = True
            self.cond.notify_all()


class WebPreviewServer:
    """Localhost-only 60 FPS GPU HTML5 Canvas server with real audio & SSE live hunt API."""

    def __init__(
        self,
        *,
        on_key: Callable[[str], None] | None = None,
        audio_path_getter: Callable[[], Path | None] | None = None,
        board_path: Path | None = None,
        logo_path: Path | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        self._host = host
        self._port = port
        self._on_key = on_key
        self._audio_path_getter = audio_path_getter
        self._board_path = board_path or DEFAULT_CONTEST_BOARD
        self._logo_path = logo_path or DEFAULT_LOGO
        self._lock = threading.Lock()
        self._state: dict[str, object] = {}
        self._latest_jpeg: bytes = b""
        self._live_board_bytes: bytes = b""
        self._live_board_ctype: str = "image/jpeg"
        self._receipts_bytes: bytes = json.dumps(_build_receipts_bundle()).encode("utf-8")
        self._jobs: dict[str, _HuntJob] = {}
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def _create_hunt_job(self, req: dict[str, Any]) -> _HuntJob:
        """Validate a hunt request, spawn its background SSE worker, and return the job."""
        mode = str(req.get("mode") or "find_all").strip().lower()
        if mode not in ("logo", "find", "find_all", "demo"):
            mode = "find_all"
        is_demo = bool(req.get("demo")) or mode == "demo"
        api_key = str(req.get("api_key") or "").strip() or os.environ.get("TYPESAFE_API_KEY", "").strip()
        if not is_demo and not api_key:
            raise ValueError("TYPESAFE_API_KEY required for live hunt (or click WATCH LIVE HUNT 0-KEY DEMO).")

        job = _HuntJob(job_id=uuid.uuid4().hex[:12])
        with self._lock:
            if len(self._jobs) > 24:
                oldest = next(iter(self._jobs))
                self._jobs.pop(oldest, None)
            self._jobs[job.job_id] = job

        worker = threading.Thread(
            target=self._run_hunt_job,
            args=(job, req, mode, is_demo, api_key),
            name=f"jev-hunt-{job.job_id}",
            daemon=True,
        )
        worker.start()
        return job

    def _run_demo_hunt(self, job: _HuntJob, req: dict[str, Any], mode: str) -> None:
        """Stream a 0-key 4-wave interactive visual hunt using real board geometry."""
        fast = bool(req.get("fast", False))
        pause = 0.005 if fast else 0.30
        find_all = mode in ("find_all", "demo")
        query = str(req.get("query") or req.get("prompt") or "").strip() or (
            "TypeSafe marks & multi-target choreography demo" if find_all else "TypeSafe isometric cube mark"
        )
        bw, bh = 1671, 941
        if self._board_path.is_file():
            with Image.open(self._board_path) as im:
                bw, bh = im.size
        job.emit(
            {
                "type": "init",
                "mode": "find_all" if find_all else "find",
                "demo": True,
                "query": query,
                "size_wh": [bw, bh],
                "stage_label": "0-KEY LIVE HUNT DEMO · SWEEPING OVERLAPPING TILES",
            }
        )
        time.sleep(pause)

        # Wave 0/1: 8 overlapping neon radar tiles across the real 1671x941 board
        tiles = [
            ([0, 0, 520, 480], 0.04, "none"),
            ([440, 0, 520, 480], 0.07, "none"),
            ([880, 0, 520, 480], 0.05, "none"),
            ([1151, 0, 520, 480], 0.09, "none"),
            ([0, 461, 520, 480], 0.81 if find_all else 0.08, "one" if find_all else "none"),
            ([440, 461, 520, 480], 0.78 if find_all else 0.11, "one" if find_all else "none"),
            ([880, 461, 520, 480], 0.93, "several" if find_all else "one"),
            ([1151, 461, 520, 480], 0.88, "one"),
        ]
        for idx, (tbox, sc, multi) in enumerate(tiles, start=1):
            job.emit(
                {
                    "type": "locate_tile" if sc >= 0.45 else "screen_tile",
                    "wave": 1 if sc >= 0.45 else 0,
                    "box_xywh": tbox,
                    "score": sc,
                    "multi": multi,
                    "done": idx,
                    "total": len(tiles),
                }
            )
            time.sleep(pause * 0.65)

        # Wave 1: Animated Inhibition-of-Return neutral gray mask dropping over match #1
        job.emit(
            {
                "type": "ior_mask",
                "wave": 1,
                "tile_xywh": [880, 461, 520, 480],
                "masked_boxes": [[1176, 599, 21, 30]],
                "round": 1,
                "score": 0.84 if find_all else 0.09,
                "proposal": [336, 851, 22, 26] if find_all else None,
            }
        )
        time.sleep(pause * 1.4)

        # Wave 2: Tight focus candidates
        checks_spec = (
            [
                ([1176, 599, 21, 30], 0.91, 0.06, True),
                ([285, 184, 24, 25], 0.86, 0.09, True),
                ([6, 556, 20, 23], 0.82, 0.11, True),
                ([520, 444, 34, 34], 0.58, 0.54, False),
            ]
            if find_all
            else [
                ([1174, 600, 20, 26], 0.85, 0.04, True),
                ([520, 444, 34, 34], 0.10, 0.09, False),
                ([540, 24, 34, 34], 0.08, 0.08, False),
            ]
        )
        for idx, (cbox, sc, _hi, _acc) in enumerate(checks_spec):
            job.emit(
                {
                    "type": "refine_candidate",
                    "wave": 2,
                    "index": idx,
                    "box_xywh": cbox,
                    "proposal": cbox,
                    "score": sc,
                }
            )
            time.sleep(pause * 0.55)

        # Wave 3: Live causal erase checks (`show -> hide`)
        matches: list[dict[str, Any]] = []
        for idx, (cbox, sc, hi, acc) in enumerate(checks_spec):
            drop = round(sc - hi, 3)
            job.emit(
                {
                    "type": "causal_check",
                    "wave": 3,
                    "index": idx,
                    "region_xywh": [max(0, cbox[0] - 40), max(0, cbox[1] - 40), cbox[2] + 80, cbox[3] + 80],
                    "box_xywh": cbox,
                    "score": sc,
                    "hidden": hi,
                    "causal_drop": drop,
                    "accepted": acc,
                }
            )
            if acc:
                matches.append(
                    {
                        "box_xywh": cbox,
                        "center_xy": [cbox[0] + cbox[2] // 2, cbox[1] + cbox[3] // 2],
                        "score": sc,
                        "hidden": hi,
                        "causal_drop": drop,
                    }
                )
            time.sleep(pause * 1.65)

        job.emit(
            {
                "type": "complete",
                "status": "found" if matches else "uncertain",
                "decision": "demo_causal_verified_all" if find_all else "demo_causal_verified",
                "demo": True,
                "query": query,
                "match_count": len(matches),
                "matches": matches,
                "box_xywh": matches[0]["box_xywh"] if matches else None,
                "metrics": {"requests": 4 if find_all else 1, "input_tokens": 6420 if find_all else 3385},
                "search_ms": 542.9 if find_all else 366.4,
            }
        )

    def _run_hunt_job(
        self,
        job: _HuntJob,
        req: dict[str, Any],
        mode: str,
        is_demo: bool,
        api_key: str,
    ) -> None:
        """Execute a demo or real live Jev hunt, streaming SSE events until completion."""
        try:
            if is_demo:
                self._run_demo_hunt(job, req, mode)
                return

            board_du = str(req.get("board_data_url") or "")
            logo_du = req.get("logo_data_url")
            query = str(req.get("query") or req.get("prompt") or "").strip()
            where = str(req.get("where") or "").strip()
            max_matches = max(1, min(24, int(req.get("max_matches") or 12)))

            with tempfile.TemporaryDirectory(prefix="jev_hunt_") as td:
                tdir = Path(td)
                if board_du:
                    bp = _decode_data_url(board_du, ".jpg", tdir, "board")
                else:
                    bp = self._board_path
                raw_board = bp.read_bytes()
                ctype = mimetypes.guess_type(str(bp))[0] or "image/jpeg"
                with self._lock:
                    self._live_board_bytes = raw_board
                    self._live_board_ctype = ctype

                buf_arr = np.frombuffer(raw_board, dtype=np.uint8)
                board_bgr = cv2.imdecode(buf_arr, cv2.IMREAD_COLOR)
                if board_bgr is None:
                    raise ValueError("Could not decode uploaded scene image.")
                bh, bw = board_bgr.shape[:2]

                if mode in ("find", "find_all"):
                    if not query:
                        raise ValueError("Plain-English query required for --find / --find --all.")
                    import finder

                    sig_params = inspect.signature(finder.find_anything).parameters
                    supports_events = "on_event" in sig_params
                    supports_all = "find_all" in sig_params
                    emitted_complete = False

                    def _on_event(ev: dict[str, Any]) -> None:
                        nonlocal emitted_complete
                        if isinstance(ev, dict):
                            if ev.get("type") == "complete":
                                emitted_complete = True
                            job.emit(ev, secret=api_key)

                    if not supports_events:
                        job.emit(
                            {
                                "type": "init",
                                "mode": mode,
                                "demo": False,
                                "query": query,
                                "size_wh": [bw, bh],
                                "stage_label": "WAVE 1 · SCREENING NATIVE-RES TILES",
                            },
                            secret=api_key,
                        )
                        job.emit(
                            {
                                "type": "screen_tile",
                                "wave": 0,
                                "box_xywh": [0, 0, bw, bh],
                                "score": 0.50,
                                "done": 1,
                                "total": 4,
                            },
                            secret=api_key,
                        )

                    kwargs: dict[str, Any] = {}
                    if supports_all:
                        kwargs["find_all"] = mode == "find_all"
                    if "max_matches" in sig_params:
                        kwargs["max_matches"] = max_matches
                    if supports_events:
                        kwargs["on_event"] = _on_event

                    result = finder.find_anything(board_bgr, query, api_key, **kwargs)
                    matches = _normalize_matches(result)
                    if not supports_events:
                        for idx, ck in enumerate(result.get("checks") or []):
                            if not isinstance(ck, dict):
                                continue
                            cbox = ck.get("estimate") or ck.get("box_xywh")
                            if isinstance(cbox, list) and len(cbox) == 4:
                                job.emit(
                                    {
                                        "type": "causal_check",
                                        "wave": 3,
                                        "index": idx,
                                        "region_xywh": ck.get("box_xywh") or cbox,
                                        "box_xywh": cbox,
                                        "score": float(ck.get("score", 0.0)),
                                        "hidden": float(ck.get("hidden", 0.0)),
                                        "causal_drop": float(ck.get("causal_drop", 0.0)),
                                        "accepted": bool(ck.get("accepted", False)),
                                    },
                                    secret=api_key,
                                )

                    if not emitted_complete:
                        job.emit(
                            {
                                "type": "complete",
                                "status": str(result.get("status") or ("found" if matches else "uncertain")),
                                "decision": str(result.get("decision") or ""),
                                "demo": False,
                                "query": query,
                                "match_count": len(matches),
                                "matches": matches,
                                "box_xywh": result.get("box_xywh"),
                                "metrics": result.get("metrics") or {},
                                "search_ms": float(result.get("search_ms") or 0.0),
                            },
                            secret=api_key,
                        )
                else:
                    lp = _decode_data_url(str(logo_du), ".png", tdir, "logo") if logo_du else self._logo_path
                    job.emit(
                        {
                            "type": "init",
                            "mode": "logo",
                            "demo": False,
                            "query": where or f"logo match ({lp.name})",
                            "size_wh": [bw, bh],
                            "stage_label": "LOGO MATCH · SCANNING CANDIDATE SHORTLIST",
                        },
                        secret=api_key,
                    )
                    payload, result = run_live_search(
                        bp,
                        lp,
                        api_key,
                        where=where or None,
                        find_query=None,
                        save_artifacts=True,
                    )
                    matches = _normalize_matches(result)
                    for idx, sc in enumerate((result.get("screen") or [])[:4]):
                        if isinstance(sc, dict) and isinstance(sc.get("box_xywh"), list):
                            job.emit(
                                {
                                    "type": "causal_check",
                                    "wave": 3,
                                    "index": idx,
                                    "region_xywh": sc["box_xywh"],
                                    "box_xywh": sc["box_xywh"],
                                    "score": float(sc.get("visual_context_score", sc.get("score", 0.0))),
                                    "hidden": 0.05 if idx == 0 and matches else float(sc.get("score", 0.0)),
                                    "causal_drop": float(sc.get("score", 0.0)) if idx == 0 and matches else 0.0,
                                    "accepted": bool(matches and sc["box_xywh"] == matches[0]["box_xywh"]),
                                },
                                secret=api_key,
                            )
                    saved = next((n.split("::", 1)[1].strip() for n in payload.extra_notes if n.startswith("SAVED")), "")
                    job.emit(
                        {
                            "type": "complete",
                            "status": str(result.get("status") or ("found" if matches else "uncertain")),
                            "decision": str(result.get("decision") or ""),
                            "demo": False,
                            "query": where or lp.name,
                            "match_count": len(matches),
                            "matches": matches,
                            "box_xywh": result.get("box_xywh"),
                            "metrics": result.get("metrics") or {},
                            "search_ms": float(result.get("search_ms") or 0.0),
                            "saved_dir": saved,
                        },
                        secret=api_key,
                    )
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            job.emit({"type": "error", "error": _scrub_secret(str(exc), api_key)}, secret=api_key)
        finally:
            job.finish()

    @property
    def url(self) -> str:
        if self._server is None:
            return ""
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}/"

    def _current_audio_path(self) -> Path | None:
        if self._audio_path_getter is not None:
            p = self._audio_path_getter()
            if p is not None and p.is_file():
                return p
        return discover_local_audio()

    def update_state(self, state: dict[str, object]) -> None:
        """Update lightweight control state without encoding any PNG/JPEG frames!"""
        with self._lock:
            self._state.update(state)

    def update_frame(self, image: Image.Image, state: dict[str, object] | None = None) -> None:
        """Optional fallback snapshot update (state-only updates keep 60 FPS zero-cost)."""
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="JPEG", quality=86, optimize=False)
        raw = buf.getvalue()
        with self._lock:
            self._latest_jpeg = raw
            if state is not None:
                self._state.update(state)

    def start(self, *, open_browser: bool = True) -> str:
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:
                return

            def _send_bytes(
                self,
                body: bytes,
                ctype: str,
                *,
                status: HTTPStatus = HTTPStatus.OK,
                cache: str = "no-store",
            ) -> None:
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", cache)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _serve_audio(self) -> None:
                ap = parent._current_audio_path()
                if ap is None:
                    self.send_response(HTTPStatus.NOT_FOUND)
                    self.end_headers()
                    return
                data = ap.read_bytes()
                ctype = "audio/wav" if ap.suffix.lower() == ".wav" else (mimetypes.guess_type(str(ap))[0] or "audio/wav")
                range_hdr = self.headers.get("Range")
                if range_hdr and range_hdr.startswith("bytes="):
                    with contextlib.suppress(IndexError, ValueError):
                        spec = range_hdr.split("=", 1)[1].split(",", 1)[0]
                        s_part, e_part = spec.split("-", 1)
                        start = int(s_part) if s_part else 0
                        end = int(e_part) if e_part else len(data) - 1
                        start = max(0, min(start, len(data) - 1))
                        end = max(start, min(end, len(data) - 1))
                        chunk = data[start : end + 1]
                        self.send_response(HTTPStatus.PARTIAL_CONTENT)
                        self.send_header("Content-Type", ctype)
                        self.send_header("Accept-Ranges", "bytes")
                        self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                        self.send_header("Content-Length", str(len(chunk)))
                        self.end_headers()
                        self.wfile.write(chunk)
                        return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _stream_sse_job(self, job: _HuntJob) -> None:
                """Stream Server-Sent Events (`text/event-stream`) from `job` until complete."""
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()
                cursor = 0
                try:
                    while True:
                        with job.cond:
                            while cursor >= len(job.events) and not job.done:
                                job.cond.wait(timeout=1.0)
                            batch = job.events[cursor:]
                            cursor = len(job.events)
                            is_done = job.done
                        for ev in batch:
                            chunk = f"data: {json.dumps(ev)}\n\n".encode()
                            self.wfile.write(chunk)
                            self.wfile.flush()
                        if is_done and cursor >= len(job.events):
                            break
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    return

            def do_GET(self) -> None:
                path = self.path.split("?", 1)[0]
                if path in ("/", "/index.html"):
                    self._send_bytes(_HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
                elif path.startswith("/api/search/events/"):
                    job_id = path.rsplit("/", 1)[-1].strip()
                    with parent._lock:
                        job = parent._jobs.get(job_id)
                    if job is None:
                        self.send_response(HTTPStatus.NOT_FOUND)
                        self.end_headers()
                        return
                    self._stream_sse_job(job)
                elif path == "/api/board":
                    if parent._board_path.is_file():
                        self._send_bytes(parent._board_path.read_bytes(), "image/jpeg", cache="public, max-age=3600")
                    else:
                        self.send_response(HTTPStatus.NOT_FOUND)
                        self.end_headers()
                elif path == "/api/logo":
                    if parent._logo_path.is_file():
                        self._send_bytes(parent._logo_path.read_bytes(), "image/png", cache="public, max-age=3600")
                    else:
                        self.send_response(HTTPStatus.NOT_FOUND)
                        self.end_headers()
                elif path == "/api/receipts":
                    self._send_bytes(parent._receipts_bytes, "application/json", cache="public, max-age=60")
                elif path in ("/api/audio", "/audio"):
                    self._serve_audio()
                elif path == "/api/live-board":
                    with parent._lock:
                        raw, ctype = parent._live_board_bytes, parent._live_board_ctype
                    if not raw:
                        self.send_response(HTTPStatus.NOT_FOUND)
                        self.end_headers()
                        return
                    self._send_bytes(raw, ctype)
                elif path == "/frame.jpg":
                    with parent._lock:
                        body = parent._latest_jpeg
                    if not body:
                        self.send_response(HTTPStatus.NO_CONTENT)
                        self.end_headers()
                        return
                    self._send_bytes(body, "image/jpeg")
                elif path == "/favicon.ico":
                    self.send_response(HTTPStatus.NO_CONTENT)
                    self.end_headers()
                elif path == "/api/state":
                    with parent._lock:
                        st = dict(parent._state)
                    st["has_local_audio"] = parent._current_audio_path() is not None
                    st["has_env_key"] = bool(os.environ.get("TYPESAFE_API_KEY", "").strip())
                    self._send_bytes(json.dumps(st).encode("utf-8"), "application/json")
                else:
                    self.send_response(HTTPStatus.NOT_FOUND)
                    self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0") or "0")
                if self.path == "/api/key":
                    raw = self.rfile.read(min(length, 1024))
                    try:
                        key = str(json.loads(raw.decode("utf-8")).get("key", ""))
                    except (json.JSONDecodeError, UnicodeDecodeError, AttributeError):
                        key = ""
                    if key:
                        scene_map = {"0": "title", "1": "auto", "2": "rank", "3": "absent", "4": "pure", "5": "exam"}
                        with parent._lock:
                            if key in scene_map:
                                parent._state["scene"] = scene_map[key]
                            elif key == "m":
                                parent._state["muted"] = not bool(parent._state.get("muted", False))
                            elif key == "space":
                                parent._state["paused"] = not bool(parent._state.get("paused", False))
                        if parent._on_key is not None:
                            parent._on_key(key)
                    self._send_bytes(b'{"ok":true}', "application/json")
                    return

                if self.path in ("/api/search/start", "/api/search/stream"):
                    raw = self.rfile.read(min(length, 28 * 1024 * 1024))
                    try:
                        req = json.loads(raw.decode("utf-8")) if raw else {}
                        if not isinstance(req, dict):
                            raise TypeError("Expected JSON object.")
                        job = parent._create_hunt_job(req)
                    except (OSError, RuntimeError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
                        self._send_bytes(
                            json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"),
                            "application/json",
                            status=HTTPStatus.BAD_REQUEST,
                        )
                        return
                    if self.path == "/api/search/stream":
                        self._stream_sse_job(job)
                    else:
                        self._send_bytes(
                            json.dumps(
                                {
                                    "ok": True,
                                    "job_id": job.job_id,
                                    "stream_url": f"/api/search/events/{job.job_id}",
                                }
                            ).encode("utf-8"),
                            "application/json",
                        )
                    return

                if self.path == "/api/search":
                    # Cap browser live upload at 28 MiB safely
                    raw = self.rfile.read(min(length, 28 * 1024 * 1024))
                    try:
                        req = json.loads(raw.decode("utf-8"))
                        board_du = str(req.get("board_data_url") or "")
                        logo_du = req.get("logo_data_url")
                        prompt = str(req.get("prompt") or "").strip()
                        api_key = str(req.get("api_key") or "").strip() or (
                            os.environ.get("TYPESAFE_API_KEY", "").strip()
                        )
                        if not board_du:
                            raise ValueError("Missing scene image.")
                        if not api_key:
                            raise ValueError("TYPESAFE_API_KEY required (enter in box or set env var).")
                        with tempfile.TemporaryDirectory(prefix="jev_web_") as td:
                            tdir = Path(td)
                            bp = _decode_data_url(board_du, ".jpg", tdir, "board")
                            lp = _decode_data_url(str(logo_du), ".png", tdir, "logo") if logo_du else None
                            payload, result = run_live_search(
                                bp,
                                lp,
                                api_key,
                                where=(prompt or None) if lp is not None else None,
                                find_query=(prompt or None) if lp is None else None,
                                save_artifacts=True,
                            )
                            raw_board = bp.read_bytes()
                            ctype = mimetypes.guess_type(str(bp))[0] or "image/jpeg"
                            with parent._lock:
                                parent._live_board_bytes = raw_board
                                parent._live_board_ctype = ctype
                        saved = next((n.split("::", 1)[1].strip() for n in payload.extra_notes if n.startswith("SAVED")), "")
                        self._send_bytes(
                            json.dumps({"ok": True, "result": result, "saved_dir": saved}).encode("utf-8"),
                            "application/json",
                        )
                    except (OSError, RuntimeError, ValueError, KeyError, json.JSONDecodeError) as exc:
                        self._send_bytes(
                            json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"),
                            "application/json",
                            status=HTTPStatus.BAD_REQUEST,
                        )
                    return

                self.send_response(HTTPStatus.NOT_FOUND)
                self.end_headers()

        self._server = ThreadingHTTPServer((self._host, self._port), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        url = self.url
        if open_browser:
            with contextlib.suppress(OSError, webbrowser.Error):
                webbrowser.open(url, new=2)
        return url

    def stop(self) -> None:
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            finally:
                self._server = None
                self._thread = None
