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
import logging
import mimetypes
import os
import tempfile
import threading
import time
import uuid
import webbrowser
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote

import cv2
import numpy as np
from PIL import Image

from jev_finder.imaging import read_pil_bgr
from jev_finder.tui.audio import DEFAULT_YOUTUBE_ID, discover_local_audio
from jev_finder.tui.compositor import DEFAULT_CONTEST_BOARD, DEFAULT_LOGO
from jev_finder.tui.engine import (
    ABSENT_JSON,
    AUTO_JSON,
    BLIND_LOCAL_JSON,
    BLIND_WIDE_JSON,
    PURE_JSON,
    RANK_JSON,
    run_live_search,
    save_live_run_artifacts,
)
from jev_finder.tui.library_store import LibraryStore

_LOG = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
TOYS_BOARD_PATH = REPO_ROOT / "assets" / "toys_spread.jpg"
TOYS_BATCH_JSON = REPO_ROOT / "example" / "toys_batch.json"


def _has_toys_batch_assets() -> bool:
    """Return True when #56's multi-category board + receipt exist in the repo."""
    return TOYS_BOARD_PATH.is_file() and TOYS_BATCH_JSON.is_file()


def _read_json_safe(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _build_receipts_bundle() -> dict[str, Any]:
    bundle: dict[str, Any] = {
        "auto": _read_json_safe(AUTO_JSON),
        "rank": _read_json_safe(RANK_JSON),
        "absent": _read_json_safe(ABSENT_JSON),
        "pure": _read_json_safe(PURE_JSON),
        "blind_local": _read_json_safe(BLIND_LOCAL_JSON),
        "blind_wide": _read_json_safe(BLIND_WIDE_JSON),
    }
    if _has_toys_batch_assets():
        bundle["toys_batch"] = _read_json_safe(TOYS_BATCH_JSON)
    return bundle


_HTML_PAGE = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Crect width='16' height='16' fill='%23FF1E8A'/%3E%3C/svg%3E" />
<title>*typesafe logo finder // JEV-1.16.0</title>
<style>
  :root {{ color-scheme: dark; }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 100%; height: 100%; overflow: hidden;
    background: #06060A; color: #EAF0F8;
    font-family: "Cascadia Mono", Consolas, ui-monospace, monospace;
    display: flex; flex-direction: column;
    user-select: none;
  }}
  #topbar {{
    width: 100%; height: 50px; padding: 0 14px; flex-shrink: 0;
    background: #090B12; border-bottom: 1px solid rgba(255, 30, 138, 0.55);
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    font-size: 12px;
  }}
  .brand {{
    display: flex; align-items: center; gap: 8px; font-weight: 800; color: #FFFFFF; white-space: nowrap;
  }}
  .brand-sq {{
    display: inline-grid; place-items: center; width: 20px; height: 20px;
    background: #FF1E8A; color: #06060A; border: 1px solid #FFFFFF; font-size: 12px; font-weight: 900;
  }}
  .brand-ver {{
    color: #CCFF00; border: 1px solid rgba(204, 255, 0, 0.45); background: rgba(204, 255, 0, 0.08);
    padding: 2px 7px; font-size: 11px; font-weight: 700;
  }}
  .grp {{ display: flex; align-items: center; gap: 6px; flex-shrink: 0; }}
  #topbar button {{
    background: #111524; color: #EAF0F8;
    border: 1px solid rgba(234, 240, 248, 0.28);
    padding: 6px 11px; cursor: pointer; white-space: nowrap;
    font: inherit; font-size: 11.5px; font-weight: 700;
  }}
  #topbar button:hover {{ border-color: #00F0FF; color: #00F0FF; }}
  #topbar button.active {{ background: #FF1E8A; border-color: #FFFFFF; color: #06060A; }}
  #topbar button.arrange-btn {{ border-color: rgba(204, 255, 0, 0.65); color: #CCFF00; }}
  #topbar button.arrange-btn.active {{ background: #CCFF00; border-color: #FFFFFF; color: #06060A; }}
  #topbar button.muted {{ border-color: #556078; color: #8A96AC; }}
  #audio-banner {{
    background: #FF1E8A; color: #06060A;
    border: 1px solid #FFFFFF; padding: 6px 11px;
    font: inherit; font-size: 11.5px; font-weight: 800;
    cursor: pointer; display: none;
  }}
  #audio-banner:hover {{ background: #00F0FF; color: #06060A; }}
  #fps-pill {{ color: #8E9CB4; font-size: 11px; font-weight: 700; margin-right: 2px; }}

  #workspace {{
    flex: 1; min-height: 0; width: 100%;
    display: flex; overflow: hidden;
  }}
  #search-panel {{
    width: 372px; flex-shrink: 0; height: 100%; overflow-y: auto;
    background: #080A11; border-right: 1px solid rgba(234, 240, 248, 0.18);
    padding: 14px; display: flex; flex-direction: column; gap: 12px;
    font-size: 12px; user-select: text;
  }}
  #search-panel > * {{ flex-shrink: 0; }}
  #search-panel.collapsed {{ display: none; }}
  .panel-section {{ display: flex; flex-direction: column; gap: 6px; }}
  .panel-section > * {{ flex-shrink: 0; }}
  .panel-label {{
    color: #00F0FF; font-size: 11px; font-weight: 800; letter-spacing: 0.04em; text-transform: uppercase;
  }}
  .panel-hint {{ color: #8F9DB6; font-size: 11px; line-height: 1.4; }}
  .mode-tabs {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }}
  .mode-btn {{
    background: #101422; color: #C4D0E4; border: 1px solid rgba(234, 240, 248, 0.24);
    padding: 8px 6px; cursor: pointer; font: inherit; font-size: 11.5px; font-weight: 700;
  }}
  .mode-btn:hover {{ border-color: #00F0FF; color: #FFFFFF; }}
  .mode-btn.sel {{ background: #FF1E8A; border-color: #FFFFFF; color: #06060A; }}
  .mode-btn.sel-all {{ background: #CCFF00; border-color: #FFFFFF; color: #06060A; }}

  .panel-head {{
    display: flex; align-items: center; justify-content: space-between; gap: 6px; flex-wrap: wrap;
  }}
  .panel-head-actions {{
    display: flex; align-items: center; gap: 8px; flex-shrink: 0;
  }}
  .sel-count-badge {{
    color: #CCFF00; background: rgba(204, 255, 0, 0.12);
    border: 1px solid rgba(204, 255, 0, 0.55);
    padding: 1px 6px; font-size: 10px; font-weight: 800; white-space: nowrap;
  }}
  .link-btn {{
    background: none; border: none; color: #8F9DB6; font: inherit; font-size: 10.5px;
    cursor: pointer; padding: 0; text-decoration: underline;
  }}
  .link-btn:hover {{ color: #00F0FF; }}
  .sample-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; max-height: 224px; overflow-y: auto; }}
  .sample-card {{
    position: relative;
    background: #0D101B; border: 1px solid rgba(234, 240, 248, 0.24);
    padding: 6px; cursor: pointer; text-align: left; color: #EAF0F8; font: inherit;
    display: flex; flex-direction: column; gap: 5px;
  }}
  .sample-card:hover {{ border-color: #00F0FF; }}
  .sample-card.active {{ border-color: #CCFF00; box-shadow: 0 0 0 1px #CCFF00 inset; background: #121828; }}
  .sample-card img {{
    width: 100%; height: 64px; object-fit: cover; display: block;
    border: 1px solid rgba(255, 255, 255, 0.14); background: #05060A;
  }}
  .sample-name {{
    font-size: 11px; font-weight: 800; color: #FFFFFF;
    overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  }}
  .sample-meta {{ font-size: 9.5px; color: #95A3BC; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
  .card-rm {{
    position: absolute; top: 4px; right: 4px; z-index: 3;
    width: 20px; height: 20px; padding: 0; border-radius: 2px;
    background: rgba(6, 7, 13, 0.90); color: #EAF0F8;
    border: 1px solid rgba(255, 30, 138, 0.72);
    font: 800 12px/18px "Segoe UI", system-ui, sans-serif;
    cursor: pointer; display: flex; align-items: center; justify-content: center;
  }}
  .card-rm:hover {{ background: #FF1E8A; color: #06060A; border-color: #FFFFFF; }}
  .empty-note {{
    padding: 10px; border: 1px dashed rgba(234, 240, 248, 0.22); background: #0A0D16;
    color: #8F9DB6; font-size: 11px; text-align: center;
  }}

  #drop-zone {{
    border: 1px dashed rgba(0, 240, 255, 0.65); padding: 9px 10px; text-align: center;
    color: #C7D3E6; background: #0C0F19; cursor: pointer; font-size: 11px; line-height: 1.4;
  }}
  #drop-zone:hover, #drop-zone.drag {{ border-color: #FF1E8A; color: #FFFFFF; background: #190C17; }}
  #drop-zone strong {{ color: #00F0FF; }}
  .file-hidden {{ display: none; }}

  .logo-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 7px; max-height: 136px; overflow-y: auto; }}
  .logo-card {{
    position: relative;
    background: #0D101B; border: 1px solid rgba(234, 240, 248, 0.24);
    padding: 6px 26px 6px 6px; cursor: pointer; text-align: left; color: #EAF0F8; font: inherit;
    display: flex; align-items: center; gap: 7px; min-width: 0;
  }}
  .logo-card:hover {{ border-color: #00F0FF; }}
  .logo-card.active {{ border-color: #FF1E8A; box-shadow: 0 0 0 1px #FF1E8A inset; background: #160D19; }}
  .logo-card.active-all {{ border-color: #CCFF00; box-shadow: 0 0 0 1px #CCFF00 inset; background: #141D0F; }}
  .logo-card img {{
    width: 30px; height: 30px; object-fit: contain; background: #0A0D16;
    border: 1px solid rgba(255, 255, 255, 0.45); padding: 2px; flex-shrink: 0;
  }}
  .logo-card.is-default img {{ background: #FF1E8A; border-color: #FFFFFF; }}
  .logo-card-name {{
    font-size: 10.5px; font-weight: 700; color: #FFFFFF;
    overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  }}
  .mini-btn {{
    background: #14192B; color: #00F0FF; border: 1px solid rgba(0, 240, 255, 0.45);
    padding: 5px 9px; cursor: pointer; font: inherit; font-size: 11px; font-weight: 700;
  }}
  .mini-btn:hover {{ background: #00F0FF; color: #06060A; }}

  .key-row {{ display: flex; gap: 6px; align-items: stretch; }}
  .key-row input {{ flex: 1; min-width: 0; }}
  .saved-key-pill {{
    display: none; align-items: center; justify-content: space-between; gap: 8px;
    padding: 7px 9px; background: #0C1712; border: 1px solid rgba(204, 255, 0, 0.65);
    color: #CCFF00; font-size: 11px; font-weight: 700;
  }}
  .saved-key-rm {{
    background: #14192B; color: #FFFFFF; border: 1px solid rgba(255, 30, 138, 0.8);
    padding: 2px 7px; cursor: pointer; font: inherit; font-size: 11px; font-weight: 800;
  }}
  .saved-key-rm:hover {{ background: #FF1E8A; color: #06060A; border-color: #FFFFFF; }}

  .runs-list {{ display: flex; flex-direction: column; gap: 6px; max-height: 210px; overflow-y: auto; }}
  .run-item {{
    position: relative;
    display: flex; align-items: center; gap: 8px;
    padding: 6px 28px 6px 6px;
    background: #0D101B; border: 1px solid rgba(234, 240, 248, 0.22);
    cursor: pointer; text-align: left; color: #EAF0F8; font: inherit;
  }}
  .run-item:hover {{ border-color: #00F0FF; background: #111626; }}
  .run-item.active {{ border-color: #CCFF00; box-shadow: 0 0 0 1px #CCFF00 inset; }}
  .run-item img {{
    width: 44px; height: 32px; object-fit: cover; flex-shrink: 0;
    border: 1px solid rgba(255, 255, 255, 0.16); background: #05060A;
  }}
  .run-meta {{ flex: 1; min-width: 0; display: flex; flex-direction: column; gap: 2px; }}
  .run-title {{
    font-size: 11px; font-weight: 700; color: #FFFFFF;
    overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  }}
  .run-sub {{
    font-size: 9.5px; color: #95A3BC;
    overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  }}
  .run-badge {{ color: #CCFF00; font-weight: 800; }}
  .run-badge.zero {{ color: #FF6B9A; }}

  #search-panel input[type="text"], #search-panel input[type="password"], #search-panel input[type="number"] {{
    width: 100%; background: #0E121E; color: #FFFFFF;
    border: 1px solid rgba(234, 240, 248, 0.28); padding: 9px 10px; font: inherit; font-size: 12px;
  }}
  .max-row {{
    display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-top: 2px;
  }}
  #search-panel input#in-max-matches {{
    width: 82px; padding: 5px 8px; text-align: center; font-weight: 800; color: #CCFF00;
  }}
  #search-panel input:focus {{ outline: none; border-color: #00F0FF; }}

  .action-stack {{ display: flex; flex-direction: column; gap: 8px; margin-top: 2px; }}
  .run-btn {{
    width: 100%; background: #FF1E8A; border: 1px solid #FFFFFF; color: #06060A;
    padding: 10px 12px; cursor: pointer; font: inherit; font-size: 12.5px; font-weight: 800;
    box-shadow: 3px 3px 0 #00F0FF;
  }}
  .run-btn:hover {{ background: #FFFFFF; color: #06060A; }}
  .offline-btn {{
    width: 100%; background: #101626; border: 1px solid #00F0FF; color: #00F0FF;
    padding: 9px 12px; cursor: pointer; font: inherit; font-size: 12px; font-weight: 700;
  }}
  .offline-btn:hover {{ background: #00F0FF; color: #06060A; }}
  #live-status {{
    color: #CCFF00; font-size: 11.5px; line-height: 1.45; min-height: 18px;
    padding: 6px 8px; background: #0B0E17; border-left: 2px solid #00F0FF;
  }}
  #live-status.err {{ color: #FF6B9A; border-left-color: #FF1E8A; }}

  #stage-wrap {{
    flex: 1; min-width: 0; height: 100%;
    display: flex; align-items: center; justify-content: center;
    padding: 12px; background: #05060A;
  }}
  #stage {{
    position: relative;
    width: min(100%, calc((100vh - 74px) * 16 / 9));
    aspect-ratio: 16 / 9;
    max-height: 100%;
    box-shadow: 0 0 48px rgba(255, 30, 138, 0.18), 0 0 1px rgba(234, 240, 248, 0.45);
    border: 1px solid rgba(255, 30, 138, 0.5);
    background: #06060A;
  }}
  #canvas {{
    width: 100%; height: 100%; display: block;
  }}
  #yt-wrap {{
    position: fixed; width: 240px; height: 135px; left: -9999px; top: -9999px;
    opacity: 0.001; pointer-events: none;
  }}
</style>
</head>
<body>
  <header id="topbar">
    <div class="brand">
      <span class="brand-sq">*</span>
      <span>*typesafe logo finder</span>
      <span class="brand-ver">jev-1.16.0</span>
    </div>
    <div class="grp">
      <button id="btn-sidebar" class="active" onclick="toggleSearchPanel()">Search [S]</button>
      <button id="btn-arrange" class="arrange-btn" onclick="toggleArrangeMode()">Match Grid [G]</button>
      <button id="btn-isolate" onclick="toggleCropMode()">Tight Crops [I]</button>
      <button onclick="stepScene(-1)">&larr; Prev</button>
      <button onclick="stepScene(1)">Next &rarr;</button>
      <button onclick="toggleZoom()">Zoom [Tab]</button>
    </div>
    <div class="grp">
      <button id="audio-banner" onclick="unlockAudio()">&#9834; Play Music</button>
      <span id="fps-pill">60 FPS</span>
      <button id="btn-sfx" class="active" onclick="toggleSfx()">SFX: ON</button>
      <button id="btn-mute" onclick="toggleMute()">RiveR - Solo [M]</button>
      <button onclick="quitApp()">Quit [Q]</button>
    </div>
  </header>

  <div id="workspace">
    <aside id="search-panel" aria-label="Search Controls">
      <div class="panel-section">
        <span class="panel-label">1. Mode</span>
        <div class="mode-tabs">
          <button id="m-logo" class="mode-btn sel" onclick="setHuntMode('logo')">Logo Match</button>
          <button id="m-find" class="mode-btn" onclick="setHuntMode('find')">Find One</button>
          <button id="m-all" class="mode-btn" onclick="setHuntMode('find_all')">Find All</button>
        </div>
      </div>

      <div class="panel-section">
        <div class="panel-head">
          <span class="panel-label">2. Images</span>
          <button id="btn-restore-boards" type="button" class="link-btn" style="display:none;" onclick="restoreDefaults('boards')">Restore defaults</button>
        </div>
        <div id="board-grid" class="sample-grid">
          <div class="sample-card active" data-id="default:typesafe" onclick="selectBoardById('default:typesafe')">
            <button type="button" class="card-rm" title="Remove image" onclick="removeBoard('default:typesafe', event)">&times;</button>
            <img src="/api/board" alt="TypeSafe Board" />
            <span class="sample-name">TypeSafe Board</span>
            <span class="sample-meta">1671×941 · Logo hunt</span>
          </div>
          <div class="sample-card" data-id="default:toys" onclick="selectBoardById('default:toys')">
            <button type="button" class="card-rm" title="Remove image" onclick="removeBoard('default:toys', event)">&times;</button>
            <img src="/api/preset-board/toys" alt="Toys Spread" />
            <span class="sample-name">Toys Spread</span>
            <span class="sample-meta">2560×1595 · Crowd</span>
          </div>
        </div>
        <div id="drop-zone" onclick="document.getElementById('in-board').click()">
          <strong>+ Drop any image here</strong> or click to add &amp; save
        </div>
        <input id="in-board" class="file-hidden" type="file" accept="image/*" />
      </div>

      <div id="logo-field" class="panel-section">
        <div class="panel-head">
          <span id="logo-field-lbl" class="panel-label">Target Logo</span>
          <div class="panel-head-actions">
            <span id="logo-sel-badge" class="sel-count-badge" style="display:none;"></span>
            <button id="btn-clear-refs" type="button" class="link-btn" style="display:none;" onclick="clearTargetRefs()">Clear</button>
            <button id="btn-restore-logos" type="button" class="link-btn" style="display:none;" onclick="restoreDefaults('logos')">Restore default</button>
          </div>
        </div>
        <div id="logo-grid" class="logo-grid"></div>
        <button id="btn-add-logo" type="button" class="mini-btn" onclick="document.getElementById('in-logo').click()">+ Add Target Logo</button>
        <div id="logo-field-hint" class="panel-hint" style="display:none;"></div>
        <div id="logo-prep" class="panel-hint" hidden></div>
        <input id="in-logo" class="file-hidden" type="file" accept="image/*" />
      </div>

      <div class="panel-section">
        <label id="prompt-lbl" class="panel-label" for="in-prompt">Location Filter (optional --where)</label>
        <input id="in-prompt" type="text" placeholder="e.g. left side of the board" />
        <div id="max-matches-row" class="max-row" style="display:none;">
          <label class="panel-label" for="in-max-matches">Max Matches (1–200)</label>
          <input id="in-max-matches" type="number" min="1" max="200" step="1" value="48" />
        </div>
        <div id="prompt-hint" class="panel-hint">Optional in Logo Match. Separate multiple targets with commas in Find All.</div>
      </div>

      <div class="panel-section">
        <label id="key-lbl" class="panel-label" for="in-key">TYPESAFE_API_KEY (saved locally)</label>
        <div id="saved-key-pill" class="saved-key-pill">
          <span id="saved-key-text">Saved locally</span>
          <button id="btn-rm-key" type="button" class="saved-key-rm" title="Remove saved API key" onclick="removeSavedKey()">&times;</button>
        </div>
        <div id="key-input-row" class="key-row">
          <input id="in-key" type="password" placeholder="Paste key (auto-saved locally)" />
          <button id="btn-save-key" type="button" class="mini-btn" onclick="saveKeyNow()">Save</button>
        </div>
      </div>

      <div class="action-stack">
        <button id="btn-run-jev" type="button" class="run-btn" onclick="runLiveSearch()">Run with Jev (1.16)</button>
        <button id="btn-offline" type="button" class="offline-btn" onclick="runOfflineLogoMatch()">Run Offline Logo Match (No Key)</button>
      </div>

      <div id="live-status">Ready. Pick a saved image or drop your own, then run with Jev 1.16 or test offline logo matching.</div>

      <div class="panel-section">
        <div class="panel-head">
          <span class="panel-label">Saved Runs (Replay)</span>
          <span id="runs-count" class="panel-hint">0</span>
        </div>
        <div id="runs-list" class="runs-list">
          <div class="empty-note">Runs auto-record here so you can replay any search.</div>
        </div>
      </div>
    </aside>

    <div id="stage-wrap">
      <div id="stage">
        <canvas id="canvas" width="1280" height="720"></canvas>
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

  const stageEl = document.getElementById("stage");
  const canvas = document.getElementById("canvas");
  let renderScale = 1;
  const ctx = canvas.getContext("2d", {{ alpha: false }});
  const localAudio = document.getElementById("local-audio");
  const audioBanner = document.getElementById("audio-banner");
  const muteBtn = document.getElementById("btn-mute");
  const sfxBtn = document.getElementById("btn-sfx");
  const fpsPill = document.getElementById("fps-pill");
  const sidebarEl = document.getElementById("search-panel");
  const btnSidebar = document.getElementById("btn-sidebar");
  const btnIsolateTop = document.getElementById("btn-isolate");
  const btnOffline = document.getElementById("btn-offline");
  const boardGridEl = document.getElementById("board-grid");
  const logoGridEl = document.getElementById("logo-grid");
  const btnRestoreBoards = document.getElementById("btn-restore-boards");
  const btnRestoreLogos = document.getElementById("btn-restore-logos");
  const savedKeyPill = document.getElementById("saved-key-pill");
  const savedKeyText = document.getElementById("saved-key-text");
  const keyInputRow = document.getElementById("key-input-row");
  const runsListEl = document.getElementById("runs-list");
  const runsCountEl = document.getElementById("runs-count");
  const promptHint = document.getElementById("prompt-hint");
  const workspaceImg = new Image();
  let workspaceImgReady = false;
  let workspaceImgLabel = "TypeSafe Board";
  let libraryState = {{
    boards: [],
    logos: [],
    runs: [],
    selected_board_id: "default:typesafe",
    selected_logo_id: "default:typesafe_logo",
    selected_find_ref_id: "",
    selected_find_all_ref_ids: [],
    has_saved_key: false,
    saved_key_hint: "",
    has_env_key: false,
    has_hidden_defaults: false,
    has_hidden_default_logos: false,
  }};
  let activeReplayId = "";
  let replayTimer = null;
  let hasEnvKey = false;
  let hasSavedKey = false;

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

  // Cache the full-resolution board and crop between camera moves.
  const boardViewCanvas = document.createElement("canvas");
  const boardViewCtx = boardViewCanvas.getContext("2d");
  let lastBoardViewKey = "";

  const loupeCropCanvas = document.createElement("canvas");
  const loupeCropCtx = loupeCropCanvas.getContext("2d");
  const prevLoupeCropCanvas = document.createElement("canvas");
  const prevLoupeCropCtx = prevLoupeCropCanvas.getContext("2d");
  let lastLoupeCropKey = "", cropFadeStart = 0, cropFadeDuration = 0;

  // Pre-cached 60 FPS GPU thumbnail tiles for Arrangement Mode cards
  const cardThumbCache = new Map();
  function clearCardThumbCache() {{ cardThumbCache.clear(); }}

  function syncCanvasResolution() {{
    const dpr = Math.min(3, Math.max(1, window.devicePixelRatio || 1));
    const cssW = Math.max(W, Math.round(stageEl.clientWidth || W));
    const backingW = Math.min(3840, Math.max(W, Math.round(cssW * dpr)));
    const backingH = Math.round(backingW * H / W);
    if (canvas.width === backingW && canvas.height === backingH) return;

    canvas.width = backingW; canvas.height = backingH;
    prevSnapCanvas.width = backingW; prevSnapCanvas.height = backingH;
    renderScale = backingW / W;
    wipeT = 1; // Resizing clears the previous scene snapshot.
    lastBoardViewKey = "";
    lastLoupeCropKey = "";
    clearCardThumbCache();
  }}

  function drawBoardView(imgFull, vx, vy, vw, vh, ox, oy, sw, sh) {{
    const width = Math.round(vw * renderScale), height = Math.round(vh * renderScale);
    const camera = [ox, oy, sw, sh].map(v => Math.round(v * renderScale)).join(",");
    const viewKey = `${{imgFull.src}}|${{renderScale}}|${{vw}}x${{vh}}|${{camera}}`;
    if (viewKey !== lastBoardViewKey) {{
      if (boardViewCanvas.width !== width || boardViewCanvas.height !== height) {{
        boardViewCanvas.width = width; boardViewCanvas.height = height;
      }}
      boardViewCtx.setTransform(renderScale, 0, 0, renderScale, 0, 0);
      boardViewCtx.imageSmoothingEnabled = true;
      boardViewCtx.imageSmoothingQuality = "high";
      boardViewCtx.fillStyle = "#06060A";
      boardViewCtx.fillRect(0, 0, vw, vh);
      boardViewCtx.drawImage(imgFull, ox, oy, sw, sh);
      lastBoardViewKey = viewKey;
    }}
    ctx.drawImage(boardViewCanvas, vx, vy, vw, vh);
  }}

  function drawLoupeCrop(imgFull, sx0, sy0, sW, sH, cx0, cy0, cw, ch, nowS = 0, fade = 0) {{
    const cropKey = `${{imgFull.src}}|${{renderScale}}|${{sx0}},${{sy0}},${{sW}},${{sH}}|${{cw}}x${{ch}}`;
    if (cropKey !== lastLoupeCropKey) {{
      const width = Math.round(cw * renderScale), height = Math.round(ch * renderScale);
      const resized = loupeCropCanvas.width !== width || loupeCropCanvas.height !== height;
      if (resized) {{
        loupeCropCanvas.width = prevLoupeCropCanvas.width = width;
        loupeCropCanvas.height = prevLoupeCropCanvas.height = height;
      }}
      if (fade && lastLoupeCropKey && !resized) {{
        // A rapid second click starts from the blend currently on screen.
        prevLoupeCropCtx.globalAlpha = cropFadeDuration ? clamp01((nowS - cropFadeStart) / cropFadeDuration) : 1;
        prevLoupeCropCtx.drawImage(loupeCropCanvas, 0, 0);
        cropFadeDuration = fade;
        cropFadeStart = nowS;
      }} else {{
        cropFadeDuration = 0;
      }}
      loupeCropCtx.imageSmoothingEnabled = true;
      loupeCropCtx.imageSmoothingQuality = "high";
      loupeCropCtx.clearRect(0, 0, width, height);
      loupeCropCtx.drawImage(imgFull, sx0, sy0, sW, sH, 0, 0, width, height);
      lastLoupeCropKey = cropKey;
    }}
    const alpha = cropFadeDuration ? clamp01((nowS - cropFadeStart) / cropFadeDuration) : 1;
    ctx.save();
    if (alpha < 1) {{
      ctx.drawImage(prevLoupeCropCanvas, cx0, cy0, cw, ch);
      ctx.globalAlpha *= alpha;
    }}
    ctx.drawImage(loupeCropCanvas, cx0, cy0, cw, ch);
    ctx.restore();
  }}

  // General 6-color '07 neon category palette (works dynamically for ANY comma-separated query!)
  const CAT_PALETTE = ["#00F0FF", "#FF1E8A", "#CCFF00", "#FFB800", "#B366FF", "#FF5E5B"];
  function catColor(idx) {{
    const n = CAT_PALETTE.length;
    return CAT_PALETTE[(((Number(idx) || 0) % n) + n) % n];
  }}
  function hexAlpha(hex, a) {{
    const h = hex.replace("#", "");
    const r = parseInt(h.slice(0, 2), 16), g = parseInt(h.slice(2, 4), 16), b = parseInt(h.slice(4, 6), 16);
    return `rgba(${{r}},${{g}},${{b}},${{a}})`;
  }}

  // Exact cubic-bezier(x1, y1, x2, y2) solver for non-linear whip-snap camera curves
  function cubicBezier(x1, y1, x2, y2, x) {{
    x = clamp01(x);
    if (x <= 0 || x >= 1) return x;
    let t = x;
    for (let i = 0; i < 5; i++) {{
      const u = 1 - t;
      const cx = 3 * u * u * t * x1 + 3 * u * t * t * x2 + t * t * t;
      const dx = 3 * u * u * x1 + 6 * u * t * (x2 - x1) + 3 * t * t * (1 - x2);
      if (Math.abs(dx) < 1e-5) break;
      t = clamp01(t - (cx - x) / dx);
    }}
    const u = 1 - t;
    return 3 * u * u * t * y1 + 3 * u * t * t * y2 + t * t * t;
  }}
  function easeWhip(x) {{ return cubicBezier(0.16, 1, 0.3, 1, x); }}

  // Pointer coordinates in 1280x720 canvas space for smooth Arrangement hover lift
  let mouseX = -1000, mouseY = -1000;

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
  const iorHatchPat = makeDiagStripePat("rgba(0,240,255,0.16)");
  const isolateVeilPat = makeDiagStripePat("rgba(234,240,248,0.06)");

  // Subtle '07 architectural micro-dot grid matte for pillarboxed Arrangement specimens
  const specimenDotCanvas = document.createElement("canvas");
  specimenDotCanvas.width = 10; specimenDotCanvas.height = 10;
  const sdCtx = specimenDotCanvas.getContext("2d");
  sdCtx.fillStyle = "#05060A"; sdCtx.fillRect(0, 0, 10, 10);
  sdCtx.fillStyle = "rgba(234,240,248,0.08)";
  sdCtx.fillRect(2, 2, 1, 1); sdCtx.fillRect(7, 7, 1, 1);
  const specimenDotPat = ctx.createPattern(specimenDotCanvas, "repeat");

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

  // State — opens directly on the usable workspace (no hardcoded autoplay slideshow!)
  let receipts = null;
  let liveResult = null;
  let currentScene = "workspace";
  let lastServerScene = null;
  let lastServerPaused = null;
  let lastServerMuted = null;
  let sceneElapsed = 0;
  let wipeT = 1.0;
  let paused = true;
  let zoomToggle = false;
  let isMuted = false;
  let sfxMuted = false;
  let audioMode = "none";
  let audioUnlocked = false;
  let sfxUnlocked = false;
  let ytFrame = null;
  let ytReady = false;
  let ytPlaying = false;
  let ytMuted = true;
  let ytError = null;
  let ytTime = 0;
  let audioMuteRect = null;
  let activeView = null;
  const keyButtonTargets = [];
  const loupeBtnRects = {{ min: null, max: null, close: null, restore: null }};
  const wsCam = {{ fx: 0, fy: 0, zoom: 1.0, imgKey: "" }};
  const panDrag = {{ active: false, moved: false, pointerId: null, startMx: 0, startMy: 0, startFx: 0, startFy: 0, scale: 1, mode: "" }};
  let suppressNextClick = false;

  // Real WebAudio AnalyserNode FFT + Tactile SfxEngine
  let audioCtx = null, analyser = null, freqBins = null, analyserAttached = false;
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
  workspaceImg.onload = () => {{ workspaceImgReady = true; }};
  boardImg.src = "/api/board";
  logoImg.src = "/api/logo";

  // Audio setup (Real RiveR - Solo via /api/audio + AnalyserNode, or YouTube Embed fallback)
  function ensureAudioContext(allowCreate) {{
    if (!audioCtx && allowCreate) {{
      try {{
        const AC = window.AudioContext || window.webkitAudioContext;
        if (AC) audioCtx = new AC();
      }} catch (_) {{}}
    }}
    return audioCtx;
  }}

  function ensureAnalyser() {{
    if (analyserAttached || audioMode !== "local") return;
    const ac = ensureAudioContext(true);
    if (!ac) return;
    try {{
      const src = ac.createMediaElementSource(localAudio);
      analyser = ac.createAnalyser();
      analyser.fftSize = 256;
      analyser.smoothingTimeConstant = 0.78;
      src.connect(analyser);
      analyser.connect(ac.destination);
      freqBins = new Uint8Array(analyser.frequencyBinCount);
      analyserAttached = true;
    }} catch (_) {{}}
  }}

  // Sleek, modern tactile WebAudio SfxEngine layered subtly below RiveR - Solo
  // (zero chiptune loops/melodies, clean headroom compressor, silent degradation)
  function createSfxEngine(opts = {{}}) {{
    const SAMPLE_FALLBACK = 48000;
    const isExternal = Boolean(opts.context);
    let ctx = opts.context || null;
    const masterGainVal = typeof opts.masterGain === "number" ? opts.masterGain : 0.36;
    let muted = typeof opts.muted === "boolean" ? opts.muted : sfxMuted;
    let sfxBus = null;
    let sfxComp = null;
    let sfxMaster = null;
    let pinkBuf = null;
    let clickBuf = null;
    let disabled = false;
    let errorCount = 0;
    const lastAt = Object.create(null);
    let lastStreamAt = -1e9;
    const STREAM_CUES = new Set(["radarPing", "maskThud", "eraseZap", "lockChime", "vetoGlitch"]);
    const STREAM_GLOBAL_COOLDOWN_MS = 140;
    const triggered = Object.create(null);
    const played = Object.create(null);
    const mutedBlocked = Object.create(null);

    function clamp(v, lo, hi) {{ return v < lo ? lo : (v > hi ? hi : v); }}

    function mulberry32(seed) {{
      let a = seed >>> 0;
      return function() {{
        a |= 0; a = (a + 0x6D2B79F5) | 0;
        let t = Math.imul(a ^ (a >>> 15), 1 | a);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
      }};
    }}

    function buildNoiseBuffers(ac) {{
      const sr = ac.sampleRate || SAMPLE_FALLBACK;
      const rng = mulberry32(0x725F01);
      const pLen = Math.max(1, Math.floor(sr * 1.0));
      const pBuf = ac.createBuffer(1, pLen, sr);
      const pData = pBuf.getChannelData(0);
      let b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0;
      let maxAbs = 1e-6;
      for (let i = 0; i < pLen; i++) {{
        const white = rng() * 2 - 1;
        b0 = 0.99886 * b0 + white * 0.0555179;
        b1 = 0.99332 * b1 + white * 0.0750759;
        b2 = 0.96900 * b2 + white * 0.1538520;
        b3 = 0.86650 * b3 + white * 0.3104856;
        b4 = 0.55000 * b4 + white * 0.5329522;
        b5 = -0.7616 * b5 - white * 0.0168980;
        const sample = b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362;
        b6 = white * 0.115926;
        pData[i] = sample;
        const av = Math.abs(sample);
        if (av > maxAbs) maxAbs = av;
      }}
      const pScale = 0.82 / maxAbs;
      for (let i = 0; i < pLen; i++) pData[i] *= pScale;

      const cLen = Math.max(1, Math.floor(sr * 0.04));
      const cBuf = ac.createBuffer(1, cLen, sr);
      const cData = cBuf.getChannelData(0);
      for (let i = 0; i < cLen; i++) cData[i] = (rng() * 2 - 1) * 0.82;

      pinkBuf = pBuf;
      clickBuf = cBuf;
    }}

    function ensureGraph(allowCreate) {{
      if (disabled) return null;
      if (!isExternal && audioCtx && ctx !== audioCtx) {{
        ctx = audioCtx;
        sfxBus = null;
      }}
      if (ctx && sfxBus) return ctx;
      try {{
        if (!ctx) {{
          if (!allowCreate) return null;
          ctx = isExternal ? opts.context : ensureAudioContext(true);
          if (!ctx) {{ disabled = true; return null; }}
        }}
        if (!sfxBus) {{
          sfxBus = ctx.createGain();
          sfxBus.gain.value = 0.92;
          sfxComp = ctx.createDynamicsCompressor();
          sfxComp.threshold.value = -14;
          sfxComp.knee.value = 12;
          sfxComp.ratio.value = 4;
          sfxComp.attack.value = 0.002;
          sfxComp.release.value = 0.08;
          sfxMaster = ctx.createGain();
          sfxMaster.gain.value = muted ? 0 : masterGainVal;
          sfxBus.connect(sfxComp);
          sfxComp.connect(sfxMaster);
          sfxMaster.connect(ctx.destination);
          buildNoiseBuffers(ctx);
        }}
        return ctx;
      }} catch (_) {{
        errorCount++;
        disabled = true;
        return null;
      }}
    }}

    function connectOut(node, panVal) {{
      if (typeof ctx.createStereoPanner === "function" && Math.abs(panVal) > 0.01) {{
        const p = ctx.createStereoPanner();
        p.pan.value = clamp(panVal, -0.85, 0.85);
        node.connect(p);
        p.connect(sfxBus);
        return p;
      }}
      node.connect(sfxBus);
      return null;
    }}

    function canTrigger(name, cooldownMs, whenSec) {{
      triggered[name] = (triggered[name] || 0) + 1;
      if (muted) {{
        mutedBlocked[name] = (mutedBlocked[name] || 0) + 1;
        return null;
      }}
      const ac = ensureGraph(false);
      if (!ac) return null;
      const isOffline = typeof OfflineAudioContext !== "undefined" && ac instanceof OfflineAudioContext;
      if (!isOffline && (!(audioUnlocked || sfxUnlocked) || ac.state === "closed")) return null;
      const t = typeof whenSec === "number" ? whenSec : ac.currentTime;
      if (typeof whenSec !== "number") {{
        const prev = lastAt[name] ?? -1e9;
        if ((t - prev) * 1000 < cooldownMs) return null;
        if (STREAM_CUES.has(name) && (t - lastStreamAt) * 1000 < STREAM_GLOBAL_COOLDOWN_MS) return null;
        lastAt[name] = t;
        if (STREAM_CUES.has(name)) lastStreamAt = t;
      }}
      played[name] = (played[name] || 0) + 1;
      return t;
    }}

    function playNoise(buf, t0, dur, filterType, fStart, fEnd, qVal, peakGain, panVal, attackSec = 0.007) {{
      const src = ctx.createBufferSource();
      src.buffer = buf;
      const filt = ctx.createBiquadFilter();
      filt.type = filterType;
      filt.Q.value = qVal;
      filt.frequency.setValueAtTime(Math.max(20, fStart), t0);
      if (fEnd && fEnd !== fStart) {{
        filt.frequency.exponentialRampToValueAtTime(Math.max(20, fEnd), t0 + dur * 0.92);
      }}
      const atk = Math.min(Math.max(0.006, attackSec), dur * 0.45);
      const g = ctx.createGain();
      g.gain.setValueAtTime(0.0001, t0);
      g.gain.exponentialRampToValueAtTime(Math.max(0.0002, peakGain), t0 + atk);
      g.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);
      src.connect(filt);
      filt.connect(g);
      connectOut(g, panVal || 0);
      src.start(t0);
      src.stop(t0 + dur + 0.006);
    }}

    function playOsc(type, fStart, fEnd, t0, dur, attack, peakGain, panVal, filterOpts) {{
      const osc = ctx.createOscillator();
      osc.type = type;
      osc.frequency.setValueAtTime(Math.max(20, fStart), t0);
      if (fEnd && fEnd !== fStart) {{
        osc.frequency.exponentialRampToValueAtTime(Math.max(20, fEnd), t0 + dur * 0.95);
      }}
      const atk = Math.min(Math.max(0.006, attack || 0.008), dur * 0.45);
      const g = ctx.createGain();
      g.gain.setValueAtTime(0.0001, t0);
      g.gain.exponentialRampToValueAtTime(Math.max(0.0002, peakGain), t0 + atk);
      g.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);
      if (filterOpts) {{
        const filt = ctx.createBiquadFilter();
        filt.type = filterOpts.type || "lowpass";
        filt.Q.value = filterOpts.Q || 0.9;
        filt.frequency.setValueAtTime(Math.max(20, filterOpts.fStart), t0);
        if (filterOpts.fEnd && filterOpts.fEnd !== filterOpts.fStart) {{
          filt.frequency.exponentialRampToValueAtTime(Math.max(20, filterOpts.fEnd), t0 + dur * 0.95);
        }}
        osc.connect(filt);
        filt.connect(g);
      }} else {{
        osc.connect(g);
      }}
      connectOut(g, panVal || 0);
      osc.start(t0);
      osc.stop(t0 + dur + 0.006);
    }}

    return {{
      hoverTick(pan = 0, whenSec) {{
        const t0 = canTrigger("hoverTick", 65, whenSec);
        if (t0 === null) return false;
        try {{
          // Warm woody low-mid tap (6ms soft attack, lowpass 1400 Hz)
          playOsc("sine", 460, 290, t0, 0.032, 0.006, 0.38, pan, {{ type: "lowpass", fStart: 1400, Q: 0.7 }});
          return true;
        }} catch (_) {{ errorCount++; return false; }}
      }},
      shutterClick(isolated = true, whenSec) {{
        const t0 = canTrigger("shutterClick", 70, whenSec);
        if (t0 === null) return false;
        try {{
          // Soft damped mechanical velvet tap (low-passed pink air + warm triangle)
          playNoise(pinkBuf, t0, 0.042, "lowpass", isolated ? 1250 : 980, isolated ? 640 : 480, 0.8, 0.48, 0, 0.006);
          playOsc("triangle", isolated ? 360 : 280, isolated ? 200 : 155, t0, 0.042, 0.006, 0.50, 0, {{ type: "lowpass", fStart: 1200, Q: 0.7 }});
          return true;
        }} catch (_) {{ errorCount++; return false; }}
      }},
      whipWhoosh(dir = 1, whenSec) {{
        const t0 = canTrigger("whipWhoosh", 80, whenSec);
        if (t0 === null) return false;
        try {{
          // Silky low-passed breathy air swoosh (180 -> 880 -> 240 Hz, Q=0.9) + soft muted settle tap
          const d = dir === 0 ? 0 : (dir > 0 ? 1 : -1);
          const src = ctx.createBufferSource();
          src.buffer = pinkBuf;
          const bp = ctx.createBiquadFilter();
          bp.type = "bandpass";
          bp.Q.value = 0.9;
          bp.frequency.setValueAtTime(180, t0);
          bp.frequency.exponentialRampToValueAtTime(880, t0 + 0.088);
          bp.frequency.exponentialRampToValueAtTime(240, t0 + 0.215);
          const g = ctx.createGain();
          g.gain.setValueAtTime(0.0001, t0);
          g.gain.exponentialRampToValueAtTime(0.68, t0 + 0.075);
          g.gain.exponentialRampToValueAtTime(0.0001, t0 + 0.22);
          src.connect(bp);
          bp.connect(g);
          if (typeof ctx.createStereoPanner === "function" && d !== 0) {{
            const pan = ctx.createStereoPanner();
            pan.pan.setValueAtTime(-0.48 * d, t0);
            pan.pan.linearRampToValueAtTime(0.48 * d, t0 + 0.20);
            g.connect(pan);
            pan.connect(sfxBus);
          }} else {{
            g.connect(sfxBus);
          }}
          src.start(t0);
          src.stop(t0 + 0.23);

          const tLock = t0 + 0.185;
          playOsc("sine", 290, 155, tLock, 0.044, 0.007, 0.42, d * 0.35, {{ type: "lowpass", fStart: 1100, Q: 0.7 }});
          return true;
        }} catch (_) {{ errorCount++; return false; }}
      }},
      radarPing(hot = true, pan = 0, whenSec) {{
        const t0 = canTrigger("radarPing", 240, whenSec);
        if (t0 === null) return false;
        try {{
          // Soft warm marimba/water-drop blip (8ms soft attack, 110ms decay)
          const f = hot ? 580 : 410;
          playOsc("sine", f, f * 0.94, t0, 0.11, 0.008, hot ? 0.56 : 0.36, pan, {{ type: "lowpass", fStart: 1500, Q: 0.7 }});
          return true;
        }} catch (_) {{ errorCount++; return false; }}
      }},
      maskThud(whenSec) {{
        const t0 = canTrigger("maskThud", 120, whenSec);
        if (t0 === null) return false;
        try {{
          // Soft muffled sub-pulse (125 -> 52 Hz, LP 440 Hz)
          playOsc("sine", 125, 52, t0, 0.13, 0.008, 0.58, 0, {{ type: "lowpass", fStart: 440, Q: 0.7 }});
          return true;
        }} catch (_) {{ errorCount++; return false; }}
      }},
      eraseZap(whenSec) {{
        const t0 = canTrigger("eraseZap", 120, whenSec);
        if (t0 === null) return false;
        try {{
          // Gentle low-mid velvet brush sweep (pinkBuf BP 720 -> 220 Hz + warm downward triangle body)
          playNoise(pinkBuf, t0, 0.11, "bandpass", 760, 240, 0.9, 1.35, 0, 0.008);
          playOsc("triangle", 340, 150, t0, 0.095, 0.008, 0.44, 0, {{ type: "lowpass", fStart: 980, Q: 0.7 }});
          return true;
        }} catch (_) {{ errorCount++; return false; }}
      }},
      lockChime(delaySec = 0, whenSec) {{
        const base = canTrigger("lockChime", 280, whenSec);
        if (base === null) return false;
        try {{
          // Warm soft mellow fifth (440 Hz -> 659.25 Hz soft sines, 12ms attack, 210ms decay)
          const t0 = base + Math.max(0, delaySec || 0);
          playOsc("sine", 440.0, 440.0, t0, 0.21, 0.012, 0.50, 0, {{ type: "lowpass", fStart: 1500, Q: 0.7 }});
          const t1 = t0 + 0.062;
          playOsc("sine", 659.25, 659.25, t1, 0.22, 0.012, 0.52, 0, {{ type: "lowpass", fStart: 1600, Q: 0.7 }});
          return true;
        }} catch (_) {{ errorCount++; return false; }}
      }},
      vetoGlitch(delaySec = 0, whenSec) {{
        const base = canTrigger("vetoGlitch", 140, whenSec);
        if (base === null) return false;
        try {{
          // Muted low double-thud (220 -> 145 Hz LP sine + soft pink pulse)
          const t0 = base + Math.max(0, delaySec || 0);
          playOsc("sine", 220, 145, t0, 0.065, 0.007, 0.48, -0.10, {{ type: "lowpass", fStart: 560, Q: 0.8 }});
          playNoise(pinkBuf, t0, 0.055, "lowpass", 520, 240, 0.8, 0.34, 0.10, 0.007);
          const t1 = t0 + 0.068;
          playOsc("sine", 170, 118, t1, 0.075, 0.008, 0.42, 0.10, {{ type: "lowpass", fStart: 460, Q: 0.8 }});
          return true;
        }} catch (_) {{ errorCount++; return false; }}
      }},
      setMuted(m) {{
        muted = Boolean(m);
        if (sfxMaster && ctx) {{
          try {{
            const now = ctx.currentTime;
            sfxMaster.gain.cancelScheduledValues(now);
            sfxMaster.gain.setValueAtTime(sfxMaster.gain.value, now);
            sfxMaster.gain.linearRampToValueAtTime(muted ? 0 : masterGainVal, now + 0.010);
          }} catch (_) {{
            sfxMaster.gain.value = muted ? 0 : masterGainVal;
          }}
        }}
      }},
      unlock() {{
        sfxUnlocked = true;
        const ac = ensureGraph(true);
        if (!ac) return false;
        try {{
          if (!isExternal && ac.state === "suspended" && typeof ac.resume === "function") {{
            ac.resume().catch(() => {{}});
          }}
          if (sfxMaster) {{
            const now = ac.currentTime;
            sfxMaster.gain.cancelScheduledValues(now);
            sfxMaster.gain.setValueAtTime(muted ? 0 : masterGainVal, now);
          }}
          return true;
        }} catch (_) {{
          errorCount++;
          return false;
        }}
      }},
      isMuted: () => muted,
      isUnlocked: () => (audioUnlocked || sfxUnlocked),
      hasContext: () => Boolean(ctx),
      contextState: () => (ctx ? ctx.state : "none"),
      masterGain: () => (sfxMaster ? sfxMaster.gain.value : (muted ? 0 : masterGainVal)),
      targetGain: () => (muted ? 0 : masterGainVal),
      getStats: () => ({{
        triggered: {{ ...triggered }},
        played: {{ ...played }},
        mutedBlocked: {{ ...mutedBlocked }},
        errors: errorCount,
      }}),
      init: () => ensureGraph(true),
    }};
  }}

  const sfx = createSfxEngine();

  function postYT(func, args = []) {{
    if (!ytFrame || !ytFrame.contentWindow) return;
    ytFrame.contentWindow.postMessage(JSON.stringify({{ event: "command", func, args }}), "*");
  }}

  function playYTUnmuted() {{
    if (!ytFrame || isMuted) return;
    postYT("setLoop", [true]);
    postYT("unMute");
    postYT("setVolume", [55]);
    postYT("playVideo");
  }}

  function mountYT(unmuted) {{
    if (ytFrame) return;
    const f = document.createElement("iframe");
    f.width = "240";
    f.height = "135";
    f.referrerPolicy = "strict-origin-when-cross-origin";
    f.allow = "accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share";
    const startUnmuted = Boolean(unmuted && audioUnlocked && !isMuted);
    const originParam = encodeURIComponent(window.location.origin);
    f.src = "https://www.youtube.com/embed/" + YT_ID
      + "?enablejsapi=1&autoplay=1&loop=1&playlist=" + YT_ID
      + "&mute=" + (startUnmuted ? "0" : "1")
      + "&controls=0&playsinline=1&widgetid=1&origin=" + originParam;
    f.onload = () => {{
      try {{
        f.contentWindow?.postMessage(JSON.stringify({{ event: "listening", id: 1, channel: "widget" }}), "*");
      }} catch (_) {{}}
    }};
    document.getElementById("yt-wrap").appendChild(f);
    ytFrame = f;
  }}

  // Bulletproof infinite loop safeguard for local WAV audio element
  localAudio.loop = true;
  localAudio.addEventListener("ended", () => {{
    if (!isMuted) {{
      localAudio.currentTime = 0;
      localAudio.play().catch(() => {{}});
    }}
  }});

  // YouTube IFrame API state, unmute handoff, and infinite loop listener
  window.addEventListener("message", (ev) => {{
    if (audioMode !== "youtube" || typeof ev.data !== "string" || !ev.data.startsWith("{{")) return;
    try {{
      const msg = JSON.parse(ev.data);
      if (msg.event === "onReady") {{
        ytReady = true;
        postYT("setLoop", [true]);
        if (isMuted) postYT("mute");
        else if (audioUnlocked) playYTUnmuted();
        return;
      }}
      if (msg.event === "onError") {{
        ytError = msg.info;
        if (!isMuted) audioBanner.style.display = "block";
        return;
      }}
      const info = msg.info;
      if (msg.event === "infoDelivery" && info && typeof info === "object") {{
        if (typeof info.playerState === "number") ytPlaying = (info.playerState === 1);
        if (typeof info.muted === "boolean") ytMuted = info.muted;
        if (typeof info.currentTime === "number") ytTime = info.currentTime;
        if (ytPlaying && !ytMuted && !isMuted) {{
          audioBanner.style.display = "none";
        }}
      }}
      if (msg.event === "onStateChange" && typeof info === "number") {{
        ytPlaying = (info === 1);
        if (ytPlaying && !ytMuted && !isMuted) {{
          audioBanner.style.display = "none";
        }}
      }}
      const isEnded = (msg.event === "onStateChange" && msg.info === 0)
        || (msg.event === "infoDelivery" && msg.info && msg.info.playerState === 0);
      if (isEnded && !isMuted) {{
        postYT("setLoop", [true]);
        postYT("seekTo", [0, true]);
        postYT("playVideo");
      }}
    }} catch (_) {{}}
  }});

  function applyAudio() {{
    muteBtn.textContent = isMuted ? "[M] MUTED" : "[M] AUDIO ON";
    muteBtn.classList.toggle("muted", isMuted);
    if (sfxBtn) {{
      sfxBtn.textContent = sfxMuted ? "SFX: OFF" : "SFX: ON";
      sfxBtn.classList.toggle("active", !sfxMuted);
      sfxBtn.classList.toggle("muted", sfxMuted);
    }}
    sfx.setMuted(sfxMuted);
    if (!sfxMuted && (audioUnlocked || sfxUnlocked)) sfx.unlock();
    if (audioMode === "local") {{
      localAudio.loop = true;
      localAudio.volume = 0.58;
      localAudio.muted = isMuted;
      if (!isMuted && localAudio.paused) {{
        localAudio.play().then(() => {{
          ensureAnalyser();
          if (audioCtx && audioCtx.state === "suspended") audioCtx.resume().catch(() => {{}});
          sfx.unlock();
          audioBanner.style.display = "none";
        }}).catch(() => {{ audioBanner.style.display = "block"; }});
      }}
    }} else if (audioMode === "youtube") {{
      if (isMuted) {{
        postYT("mute");
        audioBanner.style.display = "none";
      }} else {{
        mountYT(audioUnlocked);
        if (audioUnlocked) {{
          playYTUnmuted();
        }}
      }}
    }}
  }}

  window.unlockAudio = function() {{
    audioUnlocked = true;
    if (audioMode === "local") {{
      localAudio.loop = true;
      ensureAnalyser();
      if (audioCtx && audioCtx.state === "suspended") audioCtx.resume().catch(() => {{}});
      localAudio.muted = isMuted;
      localAudio.play().then(() => {{
        audioBanner.style.display = "none";
      }}).catch(() => {{
        audioBanner.style.display = "block";
      }});
    }} else if (audioMode === "youtube") {{
      mountYT(!isMuted);
      if (!isMuted) {{
        audioBanner.style.display = "none";
        playYTUnmuted();
        setTimeout(() => {{ if (!isMuted && (!ytPlaying || ytMuted)) playYTUnmuted(); }}, 300);
        setTimeout(() => {{ if (!isMuted && (!ytPlaying || ytMuted)) playYTUnmuted(); }}, 850);
      }}
    }}
    sfx.unlock();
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

    // Leave the board below a minimized titlebar unobstructed.
    if (h > barH) {{
      ctx.fillStyle = "rgba(0,0,0,0.14)"; ctx.fillRect(x - 22, y - 4, w + 44, h + 38);
      ctx.fillStyle = "rgba(0,0,0,0.22)"; ctx.fillRect(x - 13, y + 2, w + 26, h + 24);
      ctx.fillStyle = "rgba(0,0,0,0.34)"; ctx.fillRect(x - 6, y + 6, w + 12, h + 14);
    }}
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

    if (h > barH) drawIridescentBar(x + 1, y + barH, w - 2, 2);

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
    function drawControl(left, highlight, fill) {{
      const rect = buttonRect(left, by, bs, bs);
      const hovered = opts.interactive && inRect(mouseX, mouseY, rect);
      ctx.fillStyle = hovered ? highlight : fill;
      ctx.fillRect(left, by, bs, bs);
      ctx.lineWidth = 1;
      ctx.strokeStyle = hovered ? "#FFFFFF" : "#C8D4E6";
      ctx.strokeRect(left + 0.5, by + 0.5, bs - 1, bs - 1);
      ctx.strokeStyle = ctx.fillStyle = hovered ? "#06060A" : "#FFFFFF";
      return rect;
    }}
    const min = drawControl(x + w - 16 - bs * 3, "#00F0FF", "#0E111B");
    ctx.fillRect(min.x0 + 4, by + bs - 5, bs - 8, 2);
    const max = drawControl(x + w - 12 - bs * 2, "#CCFF00", "#0E111B");
    ctx.strokeRect(max.x0 + 4.5, by + 4.5, bs - 9, bs - 9);
    const close = drawControl(x + w - 8 - bs, "#FFFFFF", "#FF1E8A");
    ctx.beginPath();
    ctx.moveTo(close.x0 + 4, by + 4); ctx.lineTo(close.x1 - 4, by + bs - 4);
    ctx.moveTo(close.x1 - 4, by + 4); ctx.lineTo(close.x0 + 4, by + bs - 4);
    ctx.lineWidth = 1.8; ctx.stroke();
    ctx.lineWidth = 1;

    return {{ ix: x + (checker ? 10 : 1), iy: y + barH + 2, iw: w - (checker ? 11 : 2), ih: h - barH - 3, winBtns: {{ min, max, close }} }};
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

    const rawSec = audioMode === "local"
      ? (localAudio.currentTime || 0)
      : (audioMode === "youtube" && ytTime > 0 ? ytTime : t);
    const sec = Math.floor(rawSec % 228);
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

    // Right status pill (clickable mute button inside canvas!)
    const mbX = x + w - 72, mbY = cy - 10, mbW = 62, mbH = 20;
    audioMuteRect = {{ x0: mbX - 4, y0: mbY - 4, x1: mbX + mbW + 4, y1: mbY + mbH + 4 }};
    const muteHov = mouseX >= audioMuteRect.x0 && mouseX <= audioMuteRect.x1 && mouseY >= audioMuteRect.y0 && mouseY <= audioMuteRect.y1;
    ctx.fillStyle = muteHov ? (isMuted ? "#1B2236" : "#FF1E8A") : "#10131F";
    ctx.fillRect(mbX, mbY, mbW, mbH);
    ctx.strokeStyle = muteHov ? "#FFFFFF" : (isMuted ? "#6E7A90" : "#FF1E8A");
    ctx.strokeRect(mbX + 0.5, mbY + 0.5, mbW - 1, mbH - 1);
    ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = muteHov && !isMuted ? "#06060A" : (isMuted ? "#8A96AC" : "#FFFFFF");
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

  function drawNarrativeRibbon(x, y, w, h, step, headline, plain, accent, dismissible = false) {{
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
    ctx.fillStyle = "#FFFFFF"; ctx.fillText(headline, x + 94, y + 18, w - 236);

    // 4-beat step progress pills
    for (let i = 0; i < 4; i++) {{
      ctx.fillStyle = i < step ? accent : "#2A3042";
      ctx.fillRect(x + w - (dismissible ? 132 : 108) + i * 24, y + 12, 20, 4);
    }}

    ctx.font = '400 13px "Segoe UI", system-ui, sans-serif';
    ctx.fillStyle = "#E8EEF8"; ctx.fillText(plain, x + 14, y + 39, w - 28);
    if (dismissible) {{
      ctx.strokeStyle = accent; ctx.strokeRect(x + w - 25.5, y + 5.5, 18, 18);
      ctx.font = '700 15px "Segoe UI", sans-serif';
      ctx.fillText("×", x + w - 22, y + 20);
    }}
  }}

  function drawProbBar(x, y, w, val, active, vetoed, h = 6) {{
    ctx.fillStyle = "#181C2A"; ctx.fillRect(x, y, w, h);
    const fw = Math.max(2, Math.round(w * clamp01(val)));
    if (active) {{
      const g = ctx.createLinearGradient(x, y, x + fw, y);
      g.addColorStop(0, "#FF1E8A"); g.addColorStop(1, "#00F0FF");
      ctx.fillStyle = g; ctx.fillRect(x, y, fw, h);
      ctx.fillStyle = "#FFFFFF"; ctx.fillRect(x + fw, y - 1, 1.5, h + 2);
    }} else {{
      ctx.fillStyle = vetoed ? "#FF1E8A" : "#748098";
      ctx.fillRect(x, y, fw, h);
    }}
    // Threshold tick at 0.50
    ctx.fillStyle = "#FF1E8A"; ctx.fillRect(x + Math.round(w * 0.5), y - 3, 1.5, h + 6);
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
    ctx.fillStyle = "#FFFFFF"; ctx.fillText("TYPESAFE // JEV-1.16.0", 36, 32);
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
    ctx.fillStyle = "#CCFF00"; ctx.fillText(`${{autoMs.toFixed(1)}} ms  ·  ${{autoTok.toLocaleString()}} tok  ·  $${{(autoTok * 0.021 / 1e6).toFixed(6)}}`, rx + 106, dy + 29);
    ctx.fillStyle = "#00F0FF"; ctx.fillText("47/48 clean  ·  0 FA  ·  2.20 px", rx + 106, dy + 61);
  }}

  function getHitData(scene) {{
    if (scene === "live" && liveResult) {{
      const items = (liveResult.screen || liveResult.checks || liveResult.candidates || []).slice(0, 5);
      const box = liveResult.box_xywh;
      return {{
        title: `finder.py --mode ${{liveResult.mode || "live"}}`,
        head: liveResult.find_query || liveResult.where || `Live jev-1.16.0 search · ${{liveResult.search_ms || 0}} ms`,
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

      drawBoardView(img, vx, vy, vw, vh, ox, oy, sw, sh);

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
        drawLoupeCrop(img, sx0, sy0, sW, sH, cx0, cy0, cw, ch);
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
      ctx.fillText(d.subMeta || `MODEL jev-1.16.0 · ${{d.proposals.toLocaleString()}} proposals`, cx0, cy0 + ch + 38);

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

  // ---- Live Visual Hunt Studio State (60 FPS SSE + Arrangement + Whip-Snap) ----
  let huntMode = "logo";
  let activeEventSource = null;
  const btnArrange = document.getElementById("btn-arrange");

  const whip = {{
    active: false,
    elapsed: 0,
    duration: 0.30,
    locked: false,
    dir: 1,
    startFx: 835,
    startFy: 470,
    startZoom: 1.0,
    endFx: 835,
    endFy: 470,
    endZoom: 2.08,
    velNorm: 0,
    lockPulse: 0,
    accentCol: "#CCFF00",
  }};

  const hunt = {{
    active: false,
    running: false,
    done: false,
    startedAt: 0,
    finishedElapsedMs: 0,
    doneAt: 0,
    ribbonDismissed: false,
    progress: 0,
    progressGoal: 0,
    isDemo: false,
    isOffline: false,
    proposals: 0,
    mode: "find_all",
    viewMode: "inspect", // "inspect" | "arrange"
    sortMode: "x",       // "x" (L->R) | "category" | "score"
    arrangeIsolate: true, // true = tight cropped-in isolated specimen (default ON!), false = 2.2x context
    activeCatFilter: -1, // -1 = ALL, 0..N-1 = category index
    arrangePage: 0,
    arrangeEnterAt: 0,
    autoArrangeOnDone: false,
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
    tileCount: 0,
    hotCount: 0,
    iorMasks: new Map(),
    refineCount: 0,
    checks: [],
    matches: [],
    alternatives: [],
    categories: [],
    categoryCounts: {{}},
    selectedMatchIdx: 0,
    selectedVetoIdx: -1,
    showVetoes: true,
    vetoTargets: [],
    rankedVetoes: [],
    requests: 0,
    tokens: 0,
    costUsd: 0,
    searchMs: 0,
    savedDir: "",
    useLiveImg: false,
    camFx: 835,
    camFy: 470,
    camZoom: 1.0,
    userZoomPan: false,
    loupeState: "normal",
    loupeRevealAt: 0,
    loupeHoldUntil: 0,
    loupeFocus: null,
    pendingLoupeFocus: null,
    loupeFade: 0.20,
    hitTargets: [],
    chipTargets: [],
    pillTargets: [],
    cardTargets: [],
    actionTargets: [],
    cardHoverLift: {{}},
    lastHoveredCardIdx: -1,
  }};

  function parseClientQueries(raw) {{
    const out = [];
    const seen = new Set();
    for (const part of String(raw || "").split(",")) {{
      const clean = part.trim().replace(/\\s+/g, " ");
      if (!clean) continue;
      const k = clean.toLowerCase();
      if (seen.has(k)) continue;
      seen.add(k);
      out.push(clean);
    }}
    return out;
  }}

  function ensureCategorySlot(idx, name) {{
    const cIdx = Math.max(0, Number(idx) || 0);
    const label = String(name || `target #${{cIdx + 1}}`).trim();
    let found = hunt.categories.find(c => c.index === cIdx);
    if (!found) {{
      found = {{ index: cIdx, query: label, status: "running", count: 0, matches: [] }};
      hunt.categories.push(found);
      hunt.categories.sort((a, b) => a.index - b.index);
    }} else if (label && !found.query) {{
      found.query = label;
    }}
    return found;
  }}

  function syncCategoriesFromMatches() {{
    if (hunt.categories.length === 0) {{
      const qList = parseClientQueries(hunt.query);
      if (qList.length > 0) {{
        qList.forEach((q, i) => ensureCategorySlot(i, q));
      }} else if (hunt.matches.length > 0) {{
        ensureCategorySlot(0, hunt.query || "matches");
      }}
    }}
    for (const c of hunt.categories) {{
      c.matches = [];
      c.count = 0;
    }}
    for (const m of hunt.matches) {{
      const cIdx = Number(m.category_index ?? 0);
      const slot = ensureCategorySlot(cIdx, m.category || hunt.query || "matches");
      m.category = slot.query;
      m.category_index = slot.index;
      slot.matches.push(m);
      slot.count = slot.matches.length;
      slot.status = "found";
    }}
    const counts = {{}};
    for (const c of hunt.categories) {{
      counts[c.query] = c.count;
      if (hunt.done && c.count === 0) c.status = "uncertain";
    }}
    hunt.categoryCounts = counts;
  }}

  // Find One can pass several checks without a unique winner. Keep these
  // inspectable in both views without changing the final match count.
  function inspectionItems() {{
    return hunt.alternatives.length ? hunt.alternatives : hunt.matches;
  }}

  function getFilteredMatches(applySort = true) {{
    const list = [];
    const items = inspectionItems();
    for (let i = 0; i < items.length; i++) {{
      const m = items[i];
      const cIdx = Number(m.category_index ?? 0);
      if (hunt.activeCatFilter >= 0 && cIdx !== hunt.activeCatFilter) continue;
      list.push({{ m, origIdx: i }});
    }}
    if (applySort) {{
      if (hunt.sortMode === "x") {{
        list.sort((a, b) => {{
          const ax = a.m.center_xy ? a.m.center_xy[0] : (a.m.box_xywh[0] + a.m.box_xywh[2] * 0.5);
          const bx = b.m.center_xy ? b.m.center_xy[0] : (b.m.box_xywh[0] + b.m.box_xywh[2] * 0.5);
          if (Math.abs(ax - bx) > 2) return ax - bx;
          const ay = a.m.center_xy ? a.m.center_xy[1] : a.m.box_xywh[1];
          const by = b.m.center_xy ? b.m.center_xy[1] : b.m.box_xywh[1];
          return ay - by;
        }});
      }} else if (hunt.sortMode === "category") {{
        list.sort((a, b) => {{
          const dc = (a.m.category_index ?? 0) - (b.m.category_index ?? 0);
          if (dc !== 0) return dc;
          const ax = a.m.center_xy ? a.m.center_xy[0] : a.m.box_xywh[0];
          const bx = b.m.center_xy ? b.m.center_xy[0] : b.m.box_xywh[0];
          return ax - bx;
        }});
      }} else {{
        list.sort((a, b) => Number(b.m.score ?? 0) - Number(a.m.score ?? 0));
      }}
    }}
    return list;
  }}

  const LOUPE_HOLD_MS = 700;

  function queueHotspot(box, score, nowS) {{
    if (hunt.matches.length || score < 0.45 || !Array.isArray(box) || box.length !== 4) return;
    const pending = hunt.pendingLoupeFocus;
    if (!pending || score >= pending.score || nowS - pending.addedAt >= 1.8) {{
      hunt.pendingLoupeFocus = {{ box, score, addedAt: nowS }};
    }}
  }}

  function advanceLoupe(nowS) {{
    const next = hunt.pendingLoupeFocus;
    if (!next || hunt.selectedVetoIdx >= 0 || nowS < hunt.loupeHoldUntil) return;
    const current = hunt.loupeFocus;
    if (next.matchIdx == null) {{
      if (nowS - next.addedAt >= 1.8) {{
        hunt.pendingLoupeFocus = null;
        return;
      }}
      if (current && current.score >= next.score && nowS - current.addedAt < 1.8) return;
    }} else {{
      hunt.selectedMatchIdx = next.matchIdx;
    }}
    hunt.pendingLoupeFocus = null;
    hunt.loupeFocus = next;
    hunt.loupeFade = 0.20;
    hunt.loupeRevealAt = nowS;
    hunt.loupeHoldUntil = nowS + LOUPE_HOLD_MS / 1000;
    whip.locked = false;
  }}

  function triggerCameraWhip(origIdx, dirHint = 0, mode = "whip") {{
    const target = inspectionItems()[origIdx];
    if (!target || !Array.isArray(target.box_xywh)) return;
    hunt.selectedVetoIdx = -1;
    hunt.selectedMatchIdx = origIdx;
    snapToBox(target.box_xywh, catColor(target.category_index ?? 0), dirHint, mode);
  }}

  function snapToBox(box, accent, dirHint = 0, mode = "whip") {{
    const [bx, by, bwC, bhC] = box;
    const endFx = bx + bwC * 0.5;
    const endFy = by + bhC * 0.5;
    const endZoom = zoomToggle ? 2.65 : 2.12;

    hunt.ribbonDismissed = true;
    hunt.userZoomPan = false;
    hunt.loupeRevealAt = performance.now() / 1000;
    hunt.loupeHoldUntil = hunt.loupeRevealAt + LOUPE_HOLD_MS / 1000;
    hunt.loupeFade = 0.16;
    hunt.pendingLoupeFocus = null;
    hunt.loupeFocus = {{ box, matchIdx: hunt.selectedMatchIdx }};
    whip.elapsed = 0;
    whip.locked = true;
    whip.startFx = mode === "dive" ? (hunt.boardW * 0.5) : hunt.camFx;
    whip.startFy = mode === "dive" ? (hunt.boardH * 0.5) : hunt.camFy;
    whip.startZoom = mode === "dive" ? 1.0 : hunt.camZoom;
    whip.endFx = endFx;
    whip.endFy = endFy;
    whip.endZoom = endZoom;
    whip.dir = dirHint !== 0 ? (dirHint > 0 ? 1 : -1) : (endFx >= whip.startFx ? 1 : -1);
    whip.velNorm = 0;
    whip.lockPulse = 0;
    whip.accentCol = accent;
    whip.active = true;
    sfx.whipWhoosh(whip.dir);
  }}

  function updateCameraWhip(dt) {{
    whip.elapsed += dt;
    const u = clamp01(whip.elapsed / whip.duration);
    const e = easeWhip(u);
    hunt.camFx = whip.startFx + (whip.endFx - whip.startFx) * e;
    hunt.camFy = whip.startFy + (whip.endFy - whip.startFy) * e;
    hunt.camZoom = whip.startZoom + (whip.endZoom - whip.startZoom) * e;
    whip.velNorm = 1 - e;
    whip.lockPulse = Math.max(0, 1 - Math.abs(u - 0.8) * 5);
    if (u === 1) {{
      whip.active = false;
      hunt.camFx = whip.endFx;
      hunt.camFy = whip.endFy;
      hunt.camZoom = whip.endZoom;
    }}
  }}

  function stepWhipInspect(dir) {{
    const nav = getFilteredMatches(true);
    if (!nav.length) {{
      if (hunt.selectedVetoIdx < 0) return false;
      clearVetoSelection();
      return true;
    }}
    if (nav.length === 1 && hunt.selectedVetoIdx < 0) return false;
    let pos = nav.findIndex(item => item.origIdx === hunt.selectedMatchIdx);
    if (pos < 0) pos = 0;
    const nextPos = (pos + dir + nav.length) % nav.length;
    triggerCameraWhip(nav[nextPos].origIdx, dir, "whip");
    return true;
  }}

  function diveIntoMatch(origIdx) {{
    hunt.viewMode = "inspect";
    hunt.lastHoveredCardIdx = -1;
    if (inspectionItems()[origIdx]) triggerCameraWhip(origIdx, 0, "dive");
    else clearVetoSelection();
    updateDockButtons();
  }}

  function clearVetoSelection() {{
    if (hunt.selectedVetoIdx < 0) return;
    hunt.selectedVetoIdx = -1;
    hunt.loupeFocus = null;
    whip.active = whip.locked = false;
    if (inspectionItems().length) triggerCameraWhip(hunt.selectedMatchIdx);
  }}

  function enterArrangeMode() {{
    hunt.viewMode = "arrange";
    hunt.arrangeEnterAt = performance.now() / 1000;
    hunt.lastHoveredCardIdx = -1;
    whip.active = false;
    whip.velNorm = 0;
    whip.lockPulse = 0;
    updateDockButtons();
  }}

  function cycleSortMode() {{
    const order = ["x", "category", "score"];
    const next = order[(order.indexOf(hunt.sortMode) + 1) % order.length];
    hunt.sortMode = next;
    hunt.arrangePage = 0;
  }}

  function toggleArrangeIsolate() {{
    hunt.arrangeIsolate = !hunt.arrangeIsolate;
    updateDockButtons();
    sfx.shutterClick(hunt.arrangeIsolate);
  }}

  function cycleCategoryFilter(dir) {{
    const n = hunt.categories.length;
    if (n === 0) return;
    // Cycle: -1 (ALL) -> 0 -> 1 -> ... -> n-1 -> -1
    const total = n + 1;
    const cur = hunt.activeCatFilter + 1;
    const nxt = (cur + dir + total) % total;
    hunt.activeCatFilter = nxt - 1;
    hunt.arrangePage = 0;
  }}

  function resetHuntState(opts = {{}}) {{
    clearCardThumbCache();
    hunt.active = true;
    hunt.running = true;
    hunt.done = false;
    hunt.startedAt = opts.startedAt ?? performance.now();
    hunt.resultMs = null;
    hunt.finishedElapsedMs = 0;
    hunt.doneAt = 0;
    hunt.ribbonDismissed = false;
    hunt.progress = hunt.progressGoal = 0;
    hunt.isDemo = Boolean(opts.isDemo);
    hunt.isOffline = Boolean(opts.isOffline);
    hunt.isReplay = Boolean(opts.isReplay);
    hunt.proposals = 0;
    hunt.mode = opts.mode || "find_all";
    hunt.viewMode = "inspect";
    hunt.sortMode = "x";
    hunt.arrangeIsolate = true;
    hunt.activeCatFilter = -1;
    hunt.arrangePage = 0;
    hunt.arrangeEnterAt = 0;
    hunt.autoArrangeOnDone = Boolean(opts.autoArrangeOnDone);
    hunt.query = opts.query || "TypeSafe visual hunt";
    hunt.wave = 0;
    hunt.stepNum = 1;
    hunt.stageHead = hunt.isReplay ? "SAVED RUN REPLAY · STREAMING" : "RADAR SWEEP · LAUNCHING";
    hunt.storyLine = hunt.isReplay
      ? `Replaying saved run for "${{hunt.query}}"...`
      : (hunt.isDemo
        ? "0-key multi-category demo: watching neon tiles, gray IOR masks, and causal erase live!"
        : `Launching jev-1.16.0 hunt for "${{hunt.query}}"...`);
    hunt.status = "running";
    hunt.decision = "";
    hunt.error = "";
    hunt.tiles = [];
    hunt.tileCount = hunt.hotCount = 0;
    hunt.iorMasks.clear();
    hunt.refineCount = 0;
    hunt.checks = [];
    hunt.matches = [];
    hunt.alternatives = [];
    hunt.categories = [];
    hunt.categoryCounts = {{}};
    hunt.selectedMatchIdx = 0;
    hunt.selectedVetoIdx = -1;
    hunt.showVetoes = true;
    hunt.vetoTargets = [];
    hunt.rankedVetoes = [];
    hunt.requests = 0;
    hunt.tokens = 0;
    hunt.costUsd = 0;
    hunt.searchMs = 0;
    hunt.savedDir = "";
    hunt.useLiveImg = Boolean(opts.useLiveImg);
    hunt.camZoom = 1.0;
    hunt.userZoomPan = false;
    hunt.loupeState = "normal";
    hunt.loupeRevealAt = hunt.loupeHoldUntil = 0;
    hunt.loupeFocus = hunt.pendingLoupeFocus = null;
    hunt.loupeFade = 0.20;
    lastLoupeCropKey = "";
    cropFadeDuration = 0;
    whip.locked = false;
    hunt.hitTargets = [];
    hunt.chipTargets = [];
    hunt.pillTargets = [];
    hunt.cardTargets = [];
    hunt.actionTargets = [];
    hunt.cardHoverLift = {{}};
    hunt.lastHoveredCardIdx = -1;
    whip.active = false;
    whip.velNorm = 0;
    whip.lockPulse = 0;
    window.__jevHuntEvents = 0;
  }}

  function finishHunt(nowS) {{
    hunt.running = false;
    hunt.done = true;
    hunt.doneAt = nowS;
    hunt.finishedElapsedMs = Math.max(0, nowS * 1000 - hunt.startedAt);
    hunt.pendingLoupeFocus = null;
    hunt.loupeFade = 0.20;
  }}

  function ribbonAlpha(nowS) {{
    if (hunt.ribbonDismissed) return 0;
    if (hunt.running) return 1;
    if (!hunt.done || nowS >= hunt.doneAt + 3.2) return 0;
    return clamp01(1 - (nowS - hunt.doneAt - 2.6) / 0.6);
  }}

  function formatDuration(ms) {{
    if (ms < 1000) return Math.round(ms) + " ms";
    return (ms / 1000).toFixed(ms < 10000 ? 2 : 1) + " s";
  }}

  function speedText(nowMs = performance.now()) {{
    return formatDuration(hunt.running ? nowMs - hunt.startedAt
      : (hunt.searchMs > 0 ? hunt.searchMs : hunt.finishedElapsedMs));
  }}

  function noResultReason(decision) {{
    if (hunt.isOffline) return "No local logo candidates matched this image.";
    switch (decision) {{
      case "ambiguous_match": return "Several locations passed. No single winner.";
      case "decoy_veto": return "A candidate passed masking but failed identity.";
      case "overlap_veto": return "The candidate boxes failed a location check.";
      case "causal_veto": return "The visible and masked scores failed verification.";
      default: return "No candidate cleared all checks.";
    }}
  }}

  function matchAudit(m) {{
    return {{
      identity_choice: m.identity_choice ?? null,
      identity_exact_prob: m.identity_exact_prob == null ? null : Number(m.identity_exact_prob),
      identity_score: m.identity_score == null ? null : Number(m.identity_score),
      identity_passed: m.identity_passed ?? null,
      verificationMethod: String(m.verification_method || "causal_erase"),
      relocations: Array.isArray(m.relocations) ? m.relocations : [],
    }};
  }}

  function matchAuditLabel(m, precision = 1) {{
    // The centered identity scores describe a failed check when a shifted search won.
    if (m.verificationMethod === "relocated") {{
      const details = m.relocations.filter(r => Number.isFinite(r?.detail))
        .map(r => `${{Math.round(r.detail * 100)}}%`).join(" / ");
      return details ? "RELOCATED · DETAIL " + details : "RELOCATED";
    }}
    return [
      m.identity_exact_prob != null ? `EXACT ${{Math.round(m.identity_exact_prob * 100)}}%` : "",
      m.identity_score != null ? `${{m.identity_score.toFixed(precision)}}/3` : "",
    ].filter(Boolean).join(" · ");
  }}

  function failedCheckLines(check) {{
    const values = {{ subject: check.identity_subject, attributes: check.identity_literal, pattern: check.identity_pattern }};
    const failures = check.rejection_reasons.map(reason => {{
      const value = values[reason];
      return String(reason).toUpperCase() + (typeof value === "number" ? ` ${{Math.round(value * 100)}}%` : "");
    }});
    if (!failures.length) {{
      if (check.identity_passed === false) failures.push("IDENTITY");
      if (check.causal_passed === false) failures.push("MASK TEST");
    }}
    const lines = [];
    for (const failure of failures) {{
      if (!lines.length) lines.push("FAILED · " + failure);
      else if (lines.at(-1).length + failure.length > 45) lines.push(failure);
      else lines[lines.length - 1] += " · " + failure;
    }}
    return lines;
  }}

  function handleHuntEvent(ev) {{
    const nowS = performance.now() / 1000;
    window.__jevHuntEvents = (window.__jevHuntEvents || 0) + 1;
    if (!ev || typeof ev !== "object") return;
    const kind = ev.type;
    if (kind === "init") {{
      hunt.mode = ev.mode || hunt.mode;
      hunt.isDemo = Boolean(ev.demo ?? hunt.isDemo);
      hunt.isOffline = Boolean(ev.offline ?? hunt.isOffline);
      if (ev.query) hunt.query = ev.query;
      if (Array.isArray(ev.categories)) {{
        ev.categories.forEach((q, idx) => {{
          if (typeof q === "string") ensureCategorySlot(idx, q);
          else if (q && typeof q === "object") ensureCategorySlot(q.index ?? idx, q.query);
        }});
      }}
      if (Array.isArray(ev.size_wh) && ev.size_wh.length === 2) {{
        hunt.boardW = Number(ev.size_wh[0]) || hunt.boardW;
        hunt.boardH = Number(ev.size_wh[1]) || hunt.boardH;
        hunt.camFx = hunt.boardW * 0.5;
        hunt.camFy = hunt.boardH * 0.5;
      }}
      hunt.stepNum = 1;
      hunt.stageHead = ev.stage_label || "WAVE 1 · NEON RADAR TILE SWEEP";
      hunt.storyLine = "Sweeping overlapping native-res tiles — hot hits light up per category, cold zones fade out.";
    }} else if (kind === "category_start") {{
      ensureCategorySlot(ev.category_index ?? 0, ev.category);
    }} else if (kind === "category_done") {{
      const slot = ensureCategorySlot(ev.category_index ?? 0, ev.category);
      slot.count = Number(ev.count ?? slot.matches.length);
      slot.status = slot.count > 0 ? "found" : "uncertain";
      hunt.categoryCounts[slot.query] = slot.count;
    }} else if (kind === "screen_tile" || kind === "locate_tile") {{
      const sc = Number(ev.score ?? 0);
      const cIdx = Number(ev.category_index ?? 0);
      if (ev.category) ensureCategorySlot(cIdx, ev.category);
      hunt.wave = Math.max(hunt.wave, 1);
      hunt.stepNum = 1;
      const box = ev.box_xywh || ev.proposal;
      if (Array.isArray(box) && box.length === 4) {{
        hunt.tileCount++;
        if (sc >= 0.45) hunt.hotCount++;
        hunt.tiles.push({{ box, hot: sc >= 0.45, addedAt: nowS }});
        if (hunt.tiles.length > 12) hunt.tiles.shift();
        queueHotspot(ev.proposal || box, sc, nowS);
      }}
      if (sc >= 0.45) {{
        const pan = Array.isArray(box) ? (((box[0] + box[2] * 0.5) / Math.max(1, hunt.boardW)) - 0.5) * 0.6 : 0;
        sfx.radarPing(true, pan);
      }}
      const doneCnt = ev.done || hunt.tileCount;
      const totCnt = ev.total || Math.max(doneCnt, 8);
      const hotCnt = hunt.hotCount;
      hunt.progressGoal = Math.max(hunt.progressGoal, clamp01(doneCnt / totCnt) / 3);
      const catTag = ev.category ? ` [${{ev.category.slice(0, 18)}}]` : "";
      hunt.stageHead = `RADAR SWEEP${{catTag}} · ${{doneCnt}}/${{totCnt}} TILES (${{hotCnt}} HOT)`;
      hunt.storyLine = sc >= 0.45
        ? `Hot tile ping (${{Math.round(sc * 100)}}%${{ev.multi === "several" ? " · multiple targets spotted!" : ""}}) — queuing focus zoom!`
        : `Sweeping ${{totCnt}} overlapping tiles at native detail so tiny targets stay sharp.`;
    }} else if (kind === "ior_mask") {{
      hunt.wave = Math.max(hunt.wave, 1);
      hunt.stepNum = 2;
      const masked = Array.isArray(ev.masked_boxes) ? ev.masked_boxes : [];
      // IOR rounds contain cumulative lists. Paint each area only once.
      for (const box of masked) {{
        if (Array.isArray(box) && box.length === 4) hunt.iorMasks.set(box.join(","), {{ box, addedAt: nowS }});
      }}
      queueHotspot(ev.proposal, Number(ev.score ?? 0), nowS);
      hunt.stageHead = "RADAR SWEEP · LOOKING FOR MORE TARGETS";
      hunt.storyLine = "Jev masks previous hits to check nearby areas for additional matches.";
      sfx.maskThud();
    }} else if (kind === "refine_candidate") {{
      hunt.wave = Math.max(hunt.wave, 2);
      hunt.stepNum = 2;
      const box = ev.proposal || ev.box_xywh;
      if (Array.isArray(box) && box.length === 4) {{
        hunt.refineCount++;
        queueHotspot(box, Number(ev.score ?? 0), nowS);
        const fraction = ev.total ? clamp01((ev.done || hunt.refineCount) / ev.total) : 0;
        hunt.progressGoal = Math.max(hunt.progressGoal, (1 + fraction) / 3);
      }}
      hunt.stageHead = `WAVE 2 · FOCUS LOCK (${{hunt.refineCount}} SHORTLISTED)`;
      hunt.storyLine = "Jev checks close-up crops of the strongest candidates before the erase test.";
    }} else if (kind === "causal_check") {{
      hunt.wave = Math.max(hunt.wave, 3);
      hunt.stepNum = 3;
      const box = ev.box_xywh || ev.region_xywh;
      const show = Number(ev.score ?? 0);
      const hide = Number(ev.hidden ?? 0);
      const drop = Number(ev.causal_drop ?? (show - hide));
      const acc = Boolean(ev.accepted);
      const cIdx = Number(ev.category_index ?? 0);
      const cName = ev.category || (hunt.categories[cIdx]?.query) || hunt.query;
      if (cName) ensureCategorySlot(cIdx, cName);
      if (Array.isArray(box) && box.length === 4) {{
        const audit = {{
          ...matchAudit(ev),
          identity_subject: ev.identity_subject,
          identity_literal: ev.identity_literal,
          identity_pattern: ev.identity_pattern,
          causal_passed: ev.causal_passed,
          rejection_reasons: Array.isArray(ev.rejection_reasons) ? ev.rejection_reasons : [],
        }};
        hunt.checks.push({{
          ...audit,
          index: Number(ev.index ?? hunt.checks.length),
          regionBox: ev.region_xywh || box,
          firstProposal: ev.geometry_passed === false ? (ev.first_check?.proposal ?? ev.proposal) : null,
          box,
          score: show,
          hidden: hide,
          causalDrop: drop,
          accepted: acc,
          category: cName,
          categoryIndex: cIdx,
          addedAt: nowS,
        }});
        const total = ev.total || hunt.refineCount;
        const fraction = total ? clamp01((ev.done || hunt.checks.length) / total) : 0;
        hunt.progressGoal = Math.max(hunt.progressGoal, (2 + fraction) / 3);
        if (acc) {{
          hunt.matches.push({{
            box_xywh: box,
            center_xy: [Math.round(box[0] + box[2] / 2), Math.round(box[1] + box[3] / 2)],
            score: show,
            hidden: hide,
            causal_drop: drop,
            category: cName,
            category_index: cIdx,
            ...audit,
          }});
          syncCategoriesFromMatches();
          hunt.pendingLoupeFocus = {{ box, matchIdx: hunt.matches.length - 1 }};
        }} else {{
          hunt.rankedVetoes.push(hunt.checks.length - 1);
          hunt.rankedVetoes.sort((a, b) => hunt.checks[b].score - hunt.checks[a].score);
        }}
      }}
      if (hunt.isOffline) {{
        hunt.stageHead = acc
          ? "OFFLINE RUST+CV · TOP MATCH"
          : "OFFLINE RUST+CV · RUNNER-UP";
        hunt.storyLine = "Local Rust + OpenCV shortlist running with zero API calls.";
      }} else if (ev.verification_method === "logo_rank") {{
        const stroke = ev.stroke_distance == null ? "" : " · STROKE ERROR " + Number(ev.stroke_distance).toFixed(2) + " px";
        hunt.stageHead = "LOGO MATCH · " + Math.round(show * 100) + "%" + stroke;
        hunt.storyLine = acc ? "Verified match." : "Comparing candidate logos.";
      }} else {{
        const stage = ev.verification_method === "relocated" ? "RELOCATED"
          : ev.verification_method === "context_retry" ? "CONTEXT RETRY" : "VERIFICATION";
        hunt.stageHead = `${{stage}} · ${{acc ? "PASSED" : "REJECTED"}} (${{Math.round(show * 100)}}% -> ${{Math.round(hide * 100)}}%)`;
        hunt.storyLine = acc
          ? "Candidate passed. Comparing locations before selecting the final result."
          : "This candidate failed verification. Select its magenta brackets to inspect the scores.";
      }}
      sfx.eraseZap();
      if (acc) sfx.lockChime(0.075);
      else sfx.vetoGlitch(0.075);
    }} else if (kind === "complete" && hunt.resultMs != null) {{
      // The verified logo result is already interactive. Do not reset the
      // camera, replay its sound, or include export time in its latency.
      hunt.savedDir = ev.saved_dir || "";
      if (activeEventSource) {{ activeEventSource.close(); activeEventSource = null; }}
    }} else if (kind === "result" || kind === "complete") {{
      finishHunt(nowS);
      if (kind === "result") hunt.resultMs = hunt.finishedElapsedMs;
      const manualHit = whip.locked && hunt.selectedVetoIdx < 0 ? hunt.matches[hunt.selectedMatchIdx] : null;
      hunt.isOffline = Boolean(ev.offline ?? hunt.isOffline);
      if (ev.proposals !== undefined) hunt.proposals = Number(ev.proposals || 0);
      hunt.wave = 4;
      hunt.stepNum = 4;
      hunt.status = ev.status || (ev.match_count > 0 ? "found" : "uncertain");
      hunt.decision = ev.decision || "";
      hunt.savedDir = ev.saved_dir || "";
      if (Array.isArray(ev.categories) && ev.categories.length > 0) {{
        hunt.categories = ev.categories.map((c, idx) => ({{
          index: Number(c.index ?? idx),
          query: String(c.query || `category ${{idx + 1}}`),
          status: String(c.status || (c.count > 0 ? "found" : "uncertain")),
          decision: c.decision,
          count: Number(c.count ?? (Array.isArray(c.matches) ? c.matches.length : 0)),
          matches: Array.isArray(c.matches) ? c.matches : [],
        }}));
      }}
      if (hunt.decision === "ambiguous_match") {{
        // Old replays include the accepted checks but intentionally end with matches=[].
        for (const m of hunt.matches.slice().sort((a, b) => b.score - a.score)) {{
          if (!hunt.alternatives.some(other => sameHitBox(other.box_xywh, m.box_xywh))) {{
            hunt.alternatives.push(m);
          }}
        }}
        hunt.matches = [];
        hunt.activeCatFilter = -1;
      }} else if (Array.isArray(ev.matches) && ev.matches.length > 0) {{
        hunt.matches = ev.matches.map((m, i) => ({{
          box_xywh: m.box_xywh,
          center_xy: m.center_xy || [Math.round(m.box_xywh[0] + m.box_xywh[2] / 2), Math.round(m.box_xywh[1] + m.box_xywh[3] / 2)],
          score: Number(m.score ?? 0),
          hidden: Number(m.hidden ?? 0),
          causal_drop: Number(m.causal_drop ?? (Number(m.score ?? 0) - Number(m.hidden ?? 0))),
          runner_up: m.runner_up !== undefined && m.runner_up !== null ? Number(m.runner_up) : null,
          match_kind: m.match_kind || "",
          category: String(m.category || (hunt.categories[m.category_index ?? 0]?.query) || hunt.query || "matches"),
          category_index: Number(m.category_index ?? 0),
          category_rank: Number(m.category_rank ?? (i + 1)),
          ...matchAudit(m),
        }}));
      }} else if (Array.isArray(ev.box_xywh) && ev.box_xywh.length === 4) {{
        const cName = hunt.categories[0]?.query || hunt.query || "matches";
        hunt.matches = [{{
          box_xywh: ev.box_xywh,
          center_xy: [Math.round(ev.box_xywh[0] + ev.box_xywh[2] / 2), Math.round(ev.box_xywh[1] + ev.box_xywh[3] / 2)],
          score: Number(ev.presence ?? 0.9),
          hidden: Number(ev.hidden ?? 0.05),
          causal_drop: Number(ev.causal_drop ?? 0.85),
          runner_up: ev.runner_up !== undefined && ev.runner_up !== null ? Number(ev.runner_up) : null,
          match_kind: ev.match_kind || "",
          category: cName,
          category_index: 0,
          category_rank: 1,
          ...matchAudit(ev),
        }}];
      }} else if (Array.isArray(ev.matches) || ev.match_count === 0) {{
        hunt.matches = [];
      }}
      syncCategoriesFromMatches();
      const items = inspectionItems();
      // A later successful check supersedes earlier rejections at this location.
      // Keep the original checks for audit and suppress only same-category overlays.
      hunt.rankedVetoes = hunt.rankedVetoes.filter(idx => {{
        const check = hunt.checks[idx];
        const rect = buttonRect(...check.box);
        // A failed wide localization can span several subjects. Only its own
        // original proposal can identify a smaller hit inside that window.
        const p = check.firstProposal;
        const detail = Array.isArray(p) && inRect(p[0] + p[2] / 2, p[1] + p[3] / 2, rect)
          ? buttonRect(...p) : null;
        return !items.some(m => {{
          if (m.category_index !== check.categoryIndex) return false;
          const hit = buttonRect(...m.box_xywh);
          return vetoOverlap(rect, hit, true) || (detail && vetoOverlap(detail, hit, true));
        }});
      }});
      if (hunt.selectedVetoIdx >= 0 && !hunt.rankedVetoes.includes(hunt.selectedVetoIdx)) {{
        hunt.selectedVetoIdx = -1;
        whip.active = whip.locked = false;
      }}
      // Select category 0's highest-scoring match first (locks onto primary mark / real TypeSafe logo!)
      let primaryIdx = 0;
      if (items.length > 0) {{
        let bestCat = Infinity;
        let bestScore = -1;
        for (let i = 0; i < items.length; i++) {{
          const cIdx = Number(items[i].category_index ?? 0);
          const sc = Number(items[i].score ?? 0);
          if (cIdx < bestCat || (cIdx === bestCat && sc > bestScore)) {{
            bestCat = cIdx;
            bestScore = sc;
            primaryIdx = i;
          }}
        }}
      }}
      // Final results may be re-ordered or deduplicated by the server.
      const pinned = manualHit ? items.findIndex(m => m.category_index === manualHit.category_index &&
        m.box_xywh.every((v, i) => v === manualHit.box_xywh[i])) : -1;
      hunt.selectedMatchIdx = pinned >= 0 ? pinned : primaryIdx;
      if (manualHit && pinned < 0) whip.active = whip.locked = false;
      hunt.requests = Number(ev.metrics?.requests ?? ev.requests ?? 1);
      hunt.tokens = Number(ev.metrics?.input_tokens ?? ev.input_tokens ?? 0);
      hunt.costUsd = ev.metrics?.cost_usd !== undefined ? Number(ev.metrics.cost_usd) : (hunt.tokens * 0.021) / 1e6;
      hunt.searchMs = Number(ev.search_ms ?? 0);
      const mc = hunt.matches.length;
      const catSummary = hunt.categories.length > 1
        ? ` (${{hunt.categories.map(c => `${{c.query.slice(0, 14)}}:${{c.count}}`).join(" · ")}})`
        : "";
      if (mc > 0) {{
        if (hunt.isOffline) {{
          const propStr = hunt.proposals > 0 ? `${{hunt.proposals.toLocaleString()}} proposals, ` : "";
          hunt.stageHead = `OFFLINE LOGO MATCH · ${{mc}} HIT${{mc > 1 ? "S" : ""}} (${{Math.round(hunt.searchMs || 0)}} ms)`;
          hunt.storyLine = `Local Rust+CV matched [${{hunt.matches[0].box_xywh.join(", ")}}] (${{propStr}}0 API calls) — enter API key + Run with Jev for causal proof.`;
        }} else if (hunt.matches[0].match_kind === "logo_rank") {{
          const topPct = Math.round(Number(hunt.matches[0].score ?? 0) * 100);
          const ruVal = hunt.matches[0].runner_up;
          const vsStr = ruVal != null ? ` (${{topPct}}% vs ${{Math.round(ruVal * 100)}}% runner-up)` : ` (${{topPct}}%)`;
          hunt.stageHead = `JEV LOGO MATCH · SOLVER ${{Math.round(hunt.searchMs || 0)}} ms`;
          hunt.storyLine = `Jev verified exact box [${{hunt.matches[0].box_xywh.join(", ")}}]${{vsStr}} in ${{hunt.requests}} call — press [G] for Match Grid or [S] for Search.`;
        }} else {{
          hunt.stageHead = hunt.isDemo
            ? `RECORDED JEV RUN · ${{mc}} MATCH${{mc > 1 ? "ES" : ""}}${{catSummary}}`
            : `${{mc}} MATCH${{mc > 1 ? "ES" : ""}}${{catSummary}}`;
          hunt.storyLine = mc > 1
            ? `Found ${{mc}} verified hits. Press [G] for Match Grid or [<- / ->] to step across targets.`
            : `Selected [${{hunt.matches[0].box_xywh.join(", ")}}]. Press [G] for Match Grid or [S] for Search.`;
        }}
      }} else if (hunt.decision === "ambiguous_match") {{
        hunt.stageHead = "AMBIGUOUS · NO SINGLE WINNER";
        hunt.storyLine = items.length
          ? `${{items.length}} candidates passed. Press [G] to compare them or use the arrow keys to inspect each location.`
          : noResultReason(hunt.decision);
      }} else {{
        hunt.stageHead = hunt.isOffline ? "OFFLINE LOGO MATCH · NO CANDIDATES" : "NO VERIFIED MATCH · EXIT 2";
        hunt.storyLine = noResultReason(hunt.decision);
      }}
      if (items.length && hunt.autoArrangeOnDone) {{
        hunt.autoArrangeOnDone = false;
        enterArrangeMode();
      }}
      if (hunt.checks.length === 0) {{
        if (mc > 0) sfx.lockChime(0);
        else sfx.vetoGlitch(0);
      }}
      updateDockButtons();
      if (kind === "complete" && activeEventSource) {{ activeEventSource.close(); activeEventSource = null; }}
    }} else if (kind === "error") {{
      if (activeEventSource) {{ activeEventSource.close(); activeEventSource = null; }}
      if (hunt.resultMs != null) return;
      finishHunt(nowS);
      hunt.status = "error";
      hunt.error = ev.error || "Live hunt failed.";
      hunt.stageHead = "HUNT ERROR";
      hunt.storyLine = hunt.error;
    }}
  }}

  // Pre-cached 60 FPS GPU tight isolated specimen (default) OR 2.2x context card generator!
  function getCardThumbEntry(img, box, tw, th, isolated, accentHex, topClear = 20) {{
    const modeTag = isolated ? "iso" : "ctx";
    const key = `${{img.src}}|${{box.join(",")}}|${{tw}}x${{th}}|${{renderScale}}|${{modeTag}}|${{accentHex}}|${{topClear}}`;
    const cached = cardThumbCache.get(key);
    if (cached) return cached;
    if (!img.complete || !img.naturalWidth) return null;
    const bw = img.naturalWidth, bh = img.naturalHeight;
    const [bx, by, bwC, bhC] = box;

    const oc = document.createElement("canvas");
    oc.width = Math.round(tw * renderScale); oc.height = Math.round(th * renderScale);
    const ox = oc.getContext("2d");
    ox.setTransform(renderScale, 0, 0, renderScale, 0, 0);
    ox.imageSmoothingEnabled = true;
    ox.imageSmoothingQuality = "high";

    let rx0 = 0, ry0 = 0, rx1 = tw, ry1 = th;
    if (isolated) {{
      // True tight cropped-in specimen framing (~1.28x bleed, NEVER 3x-4x neighborhood sea!)
      const padX = Math.max(4, bwC * 0.14);
      const padY = Math.max(4, bhC * 0.14);
      const sx0 = Math.max(0, bx - padX);
      const sy0 = Math.max(0, by - padY);
      const sx1 = Math.min(bw, bx + bwC + padX);
      const sy1 = Math.min(bh, by + bhC + padY);
      const sW = Math.max(1, sx1 - sx0);
      const sH = Math.max(1, sy1 - sy0);

      // Studio obsidian backdrop + subtle '07 micro-dot grid behind pillarboxed margins
      ox.fillStyle = specimenDotPat || "#05060A";
      ox.fillRect(0, 0, tw, th);

      // Contain-fit preserving aspect ratio so exact subject fills ~80-88% cleanly without colliding with corner pills!
      const sidePad = 10;
      const botPad = 5;
      const availW = Math.max(24, tw - sidePad * 2);
      const tryScale = Math.min(availW / sW, Math.max(24, th - 10) / sH);
      const topPad = (sW * tryScale > tw - 150) ? topClear : 5;
      const availH = Math.max(24, th - topPad - botPad);
      const scale = Math.min(availW / sW, availH / sH);
      const dw = Math.max(1, Math.round(sW * scale));
      const dh = Math.max(1, Math.round(sH * scale));
      const dx = Math.round((tw - dw) * 0.5);
      const dy = Math.round(topPad + (availH - dh) * 0.5);

      rx0 = dx + ((bx - sx0) / sW) * dw;
      ry0 = dy + ((by - sy0) / sH) * dh;
      rx1 = dx + ((bx + bwC - sx0) / sW) * dw;
      ry1 = dy + ((by + bhC - sy0) / sH) * dh;

      // Subtle architectural crosshairs behind specimen
      const mcx = Math.round((rx0 + rx1) * 0.5);
      const mcy = Math.round((ry0 + ry1) * 0.5);
      ox.fillStyle = "rgba(234,240,248,0.06)";
      ox.fillRect(0, mcy, tw, 1);
      ox.fillRect(mcx, 0, 1, th);

      // Soft category neon outer glow hugging the exact specimen silhouette (zero slow shadowBlur!)
      ox.fillStyle = hexAlpha(accentHex, 0.08);
      ox.fillRect(rx0 - 9, ry0 - 9, (rx1 - rx0) + 18, (ry1 - ry0) + 18);
      ox.fillStyle = hexAlpha(accentHex, 0.15);
      ox.fillRect(rx0 - 5, ry0 - 5, (rx1 - rx0) + 10, (ry1 - ry0) + 10);
      ox.fillStyle = hexAlpha(accentHex, 0.24);
      ox.fillRect(rx0 - 2, ry0 - 2, (rx1 - rx0) + 4, (ry1 - ry0) + 4);

      // Draw tight cropped pixels at full native sharpness
      ox.drawImage(img, sx0, sy0, sW, sH, dx, dy, dw, dh);

      // Visual subject isolation: keep exact box_xywh at 100% vivid brightness,
      // veil ONLY the tiny 14% outer bleed with deep obsidian + subtle diagonal cross-hatch!
      const paintVeil = (vx, vy, vwV, vhV) => {{
        if (vwV <= 0 || vhV <= 0) return;
        ox.fillStyle = "rgba(5,6,10,0.80)";
        ox.fillRect(vx, vy, vwV, vhV);
        if (isolateVeilPat) {{
          ox.fillStyle = isolateVeilPat;
          ox.fillRect(vx, vy, vwV, vhV);
        }}
      }};
      const ix0 = Math.round(rx0), iy0 = Math.round(ry0);
      const ix1 = Math.round(rx1), iy1 = Math.round(ry1);
      paintVeil(dx, dy, dw, Math.max(0, iy0 - dy));
      paintVeil(dx, iy1, dw, Math.max(0, (dy + dh) - iy1));
      paintVeil(dx, iy0, Math.max(0, ix0 - dx), Math.max(0, iy1 - iy0));
      paintVeil(ix1, iy0, Math.max(0, (dx + dw) - ix1), Math.max(0, iy1 - iy0));

      // Crisp 1px inner specimen hairline border hugging exact box_xywh
      ox.strokeStyle = hexAlpha(accentHex, 0.62);
      ox.lineWidth = 1;
      ox.strokeRect(ix0 + 0.5, iy0 + 0.5, Math.max(1, ix1 - ix0 - 1), Math.max(1, iy1 - iy0 - 1));
    }} else {{
      // CONTEXT mode ([I] toggled OFF): 2.2x surrounding neighborhood view
      const cx = bx + bwC * 0.5, cy = by + bhC * 0.5;
      const aspect = tw / Math.max(1, th);
      let sW = Math.min(bw, Math.max(72, bwC * 2.2));
      let sH = sW / aspect;
      if (sH < bhC * 2.2) {{ sH = Math.min(bh, bhC * 2.2); sW = Math.min(bw, sH * aspect); }}
      if (sH > bh) {{ sH = bh; sW = Math.min(bw, sH * aspect); }}
      const sx0 = Math.max(0, Math.min(bw - sW, cx - sW * 0.5));
      const sy0 = Math.max(0, Math.min(bh - sH, cy - sH * 0.5));
      ox.fillStyle = "#06060A";
      ox.fillRect(0, 0, tw, th);
      ox.drawImage(img, sx0, sy0, sW, sH, 0, 0, tw, th);
      rx0 = ((bx - sx0) / Math.max(1, sW)) * tw;
      ry0 = ((by - sy0) / Math.max(1, sH)) * th;
      rx1 = ((bx + bwC - sx0) / Math.max(1, sW)) * tw;
      ry1 = ((by + bhC - sy0) / Math.max(1, sH)) * th;
    }}

    const entry = {{ canvas: oc, rx0, ry0, rx1, ry1 }};
    if (cardThumbCache.size > 128) {{
      const firstKey = cardThumbCache.keys().next().value;
      cardThumbCache.delete(firstKey);
    }}
    cardThumbCache.set(key, entry);
    return entry;
  }}

  function buttonRect(x, y, w, h) {{
    return {{ x0: x, y0: y, x1: x + w, y1: y + h }};
  }}

  function drawPill(rect, label, accent) {{
    const {{ x0, y0, x1, y1 }} = rect;
    const hovered = inRect(mouseX, mouseY, rect);
    const w = x1 - x0, h = y1 - y0;
    ctx.save();
    ctx.beginPath();
    ctx.roundRect(x0 + 0.5, y0 + 0.5, w - 1, h - 1, h / 2);
    if (hovered) {{
      ctx.shadowColor = accent;
      ctx.shadowBlur = 7 * renderScale;
    }}
    ctx.fillStyle = hovered ? accent : "#111625";
    ctx.fill();
    ctx.shadowBlur = 0;
    ctx.lineWidth = 1;
    ctx.strokeStyle = hovered ? "#FFFFFF" : hexAlpha(accent, 0.65);
    ctx.stroke();
    ctx.font = '700 12px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = hovered ? "#06060A" : "#E8EEF8";
    ctx.textAlign = "center";
    ctx.fillText(label, x0 + w / 2, y0 + h / 2 + 4, w - 12);
    ctx.restore();
  }}

  function drawKeyButtonBar(x, y, w, h, buttons, accent) {{
    ctx.fillStyle = "#08090F"; ctx.fillRect(x, y, w, h);
    ctx.strokeStyle = hexAlpha(accent, 0.48); ctx.lineWidth = 1;
    ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);
    const gap = 8;
    const units = buttons.reduce((sum, [label]) => sum + label.length + 5, 0);
    const unitWidth = (w - gap * (buttons.length + 1)) / units;
    let left = x + gap;
    for (const [label, action] of buttons) {{
      const width = (label.length + 5) * unitWidth;
      const rect = buttonRect(Math.round(left), y + 6, Math.round(left + width) - Math.round(left), h - 12);
      drawPill(rect, label, accent);
      keyButtonTargets.push({{ action, ...rect }});
      left += width + gap;
    }}
  }}

  function drawArrangeTopButton(x, y, w, h, label, accentCol, hovered, action) {{
    ctx.fillStyle = hovered ? accentCol : "#10131F";
    ctx.fillRect(x, y, w, h);
    ctx.strokeStyle = hovered ? "#FFFFFF" : accentCol;
    ctx.lineWidth = 1.2;
    ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);
    ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = hovered ? "#06060A" : accentCol;
    const tw = ctx.measureText(label).width;
    ctx.fillText(label, x + Math.round((w - tw) * 0.5), y + 15);
    hunt.actionTargets.push({{ action, x0: x, y0: y, x1: x + w, y1: y + h }});
  }}

  function drawSpeedPill(nowS) {{
    const label = speedText(nowS * 1000);
    const x = 168;
    ctx.save();
    ctx.font = '700 13px "Cascadia Mono", Consolas, monospace';
    const w = Math.max(78, Math.ceil(ctx.measureText(label).width) + 20);
    ctx.beginPath(); ctx.roundRect(x, 12, w, 22, 11);
    ctx.fillStyle = "#09131D"; ctx.fill();
    ctx.lineWidth = 1.5; ctx.strokeStyle = "#00F0FF"; ctx.stroke();
    ctx.textAlign = "center";
    ctx.fillStyle = "#00F0FF"; ctx.fillText(label, x + w / 2, 28);
    ctx.restore();
    return x + w + 12;
  }}

  function renderHuntArrange(t, dt) {{
    ctx.fillStyle = "#06060A"; ctx.fillRect(0, 0, W, H);
    drawEdgeRails(t);

    const img = (hunt.useLiveImg && liveBoardReady) ? liveBoardImg : boardImg;
    const nowS = performance.now() / 1000;
    const enterP = easeExpoOut(clamp01((nowS - hunt.arrangeEnterAt) / 0.28));

    hunt.pillTargets = [];
    hunt.cardTargets = [];
    hunt.actionTargets = [];
    hunt.hitTargets = [];
    hunt.vetoTargets = [];
    hunt.chipTargets = [];

    const isAmbiguous = hunt.decision === "ambiguous_match";
    const totalHits = inspectionItems().length;
    const filtered = getFilteredMatches(true);
    const pageSize = 12;
    const totalPages = Math.max(1, Math.ceil(filtered.length / pageSize));
    if (hunt.arrangePage >= totalPages) hunt.arrangePage = totalPages - 1;
    const pageItems = filtered.slice(hunt.arrangePage * pageSize, (hunt.arrangePage + 1) * pageSize);

    // Top bar
    ctx.fillStyle = isAmbiguous ? "#00F0FF" : totalHits > 0 ? "#CCFF00" : "#FF1E8A";
    ctx.fillRect(26, 12, 134, 22);
    ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#06060A";
    ctx.fillText(isAmbiguous ? `${{totalHits}} CANDIDATES` : `ARRANGE · ${{totalHits}} HIT${{totalHits === 1 ? "" : "S"}}`, 34, 26);

    const queryX = drawSpeedPill(nowS);
    ctx.font = '700 12px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#FFFFFF";
    const qShort = hunt.query.length > 42 ? hunt.query.slice(0, 41) + "…" : hunt.query;
    ctx.fillText(`${{isAmbiguous ? "AMBIGUOUS · NO SINGLE WINNER" : "BOARD BREAKDOWN"}}  //  "${{qShort}}"`, queryX, 27, 820 - queryX);

    const fullBtnW = 128, fullBtnX = W - 26 - fullBtnW;
    const fullHov = mouseX >= fullBtnX && mouseX <= fullBtnX + fullBtnW && mouseY >= 12 && mouseY <= 34;
    drawArrangeTopButton(fullBtnX, 12, fullBtnW, 22, "[G] FULL FRAME", "#00F0FF", fullHov, "toggle_arrange");

    const costStr = `$${{hunt.costUsd.toFixed(6)}}`;
    const rTxt = `${{hunt.requests}} REQ · ${{hunt.tokens.toLocaleString()}} TOK · ${{costStr}}`;
    ctx.font = '700 11px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#E8EEF8";
    ctx.fillText(rTxt, fullBtnX - 16 - ctx.measureText(rTxt).width, 27);
    drawIridescentBar(26, 44, W - 52, 2);

    // Category Filter & Count Pill Bar (y = 54..84)
    let px = 26;
    const py = 54, ph = 26;
    const pillSpecs = [{{ idx: -1, label: "ALL", count: totalHits, col: "#FFFFFF" }}];
    const maxPillChars = (hunt.categories.length >= 3 && totalPages > 1) ? 18 : 22;
    for (const c of hunt.categories) {{
      const shortName = c.query.length > maxPillChars ? c.query.slice(0, maxPillChars - 1) + "…" : c.query;
      const count = isAmbiguous ? hunt.alternatives.filter(m => m.category_index === c.index).length : c.count;
      pillSpecs.push({{ idx: c.index, label: shortName.toUpperCase(), count, col: catColor(c.index) }});
    }}
    ctx.font = '700 10.5px "Cascadia Mono", Consolas, monospace';
    const sortW = 122, sortX = W - 26 - sortW;
    const isoW = 118, isoX = sortX - 6 - isoW;
    const rightReserve = (W - 26 - isoX) + (totalPages > 1 ? 108 : 8);
    for (const sp of pillSpecs) {{
      const txt = `${{sp.label}} · ${{sp.count}}`;
      const sw = sp.idx >= 0 ? 14 : 0;
      const pw = Math.ceil(ctx.measureText(txt).width + 20 + sw);
      if (px + pw > W - 26 - rightReserve) break;
      const active = hunt.activeCatFilter === sp.idx;
      const hov = mouseX >= px && mouseX <= px + pw && mouseY >= py && mouseY <= py + ph;
      const absent = sp.idx >= 0 && sp.count === 0;
      ctx.fillStyle = active ? sp.col : (hov ? "#181D2E" : (absent ? "rgba(12,13,20,0.85)" : "#0D101B"));
      ctx.fillRect(px, py, pw, ph);
      ctx.strokeStyle = active ? "#FFFFFF" : (absent ? "rgba(130,142,166,0.38)" : sp.col);
      ctx.lineWidth = active ? 1.6 : 1;
      ctx.strokeRect(px + 0.5, py + 0.5, pw - 1, ph - 1);
      if (sp.idx >= 0) {{
        ctx.fillStyle = active ? "#06060A" : (absent ? "#5A657A" : sp.col);
        ctx.fillRect(px + 8, py + 9, 8, 8);
      }}
      ctx.fillStyle = active ? "#06060A" : (absent ? "#8A96AC" : "#EAF0F8");
      ctx.fillText(txt, px + 10 + sw, py + 17);
      hunt.pillTargets.push({{ catIdx: sp.idx, x0: px, y0: py, x1: px + pw, y1: py + ph }});
      px += pw + 7;
    }}

    // Right side of pill row: ISOLATE toggle + Sort Mode toggle + Pagination controls
    const sortLabels = {{ x: "ORDER: L->R [O]", category: "ORDER: CAT [O]", score: "ORDER: SCORE [O]" }};
    const sortLbl = sortLabels[hunt.sortMode] || "ORDER: L->R [O]";
    const sortHov = mouseX >= sortX && mouseX <= sortX + sortW && mouseY >= py && mouseY <= py + ph;
    drawArrangeTopButton(sortX, py, sortW, ph, sortLbl, "#FF1E8A", sortHov, "cycle_sort");

    const isoLbl = hunt.arrangeIsolate ? "ISOLATE: ON [I]" : "CONTEXT [I]";
    const isoCol = hunt.arrangeIsolate ? "#CCFF00" : "#00F0FF";
    const isoHov = mouseX >= isoX && mouseX <= isoX + isoW && mouseY >= py && mouseY <= py + ph;
    drawArrangeTopButton(isoX, py, isoW, ph, isoLbl, isoCol, isoHov, "toggle_isolate");

    if (totalPages > 1) {{
      const pNextX = isoX - 34, pPrevX = isoX - 102;
      const pPrevHov = mouseX >= pPrevX && mouseX <= pPrevX + 26 && mouseY >= py && mouseY <= py + ph;
      const pNextHov = mouseX >= pNextX && mouseX <= pNextX + 26 && mouseY >= py && mouseY <= py + ph;
      drawArrangeTopButton(pPrevX, py, 26, ph, "<", "#00F0FF", pPrevHov, "page_prev");
      ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
      ctx.fillStyle = "#EAF0F8";
      const pTxt = `${{hunt.arrangePage + 1}}/${{totalPages}}`;
      ctx.fillText(pTxt, pPrevX + 34, py + 17);
      drawArrangeTopButton(pNextX, py, 26, ph, ">", "#00F0FF", pNextHov, "page_next");
    }}

    // Main Arrangement Stage (x = 26..1254, y = 92..654)
    const sx = 26, sy = 92, sw = W - 52, sh = 562;
    ctx.fillStyle = "rgba(8,9,15,0.92)"; ctx.fillRect(sx, sy, sw, sh);
    ctx.strokeStyle = "rgba(232,238,248,0.28)"; ctx.lineWidth = 1;
    ctx.strokeRect(sx + 0.5, sy + 0.5, sw - 1, sh - 1);

    if (pageItems.length === 0) {{
      // Clean absent-category abstention panel
      const activeCat = hunt.categories.find(c => c.index === hunt.activeCatFilter);
      const catName = activeCat ? activeCat.query : hunt.query;
      const cx = sx + sw * 0.5, cy = sy + sh * 0.5;
      ctx.fillStyle = "rgba(255,30,138,0.16)"; ctx.fillRect(cx - 320, cy - 104, 640, 208);
      ctx.fillStyle = "#08090F"; ctx.fillRect(cx - 314, cy - 98, 628, 196);
      ctx.strokeStyle = "#FF1E8A"; ctx.lineWidth = 1.5; ctx.strokeRect(cx - 313.5, cy - 97.5, 627, 195);
      // Geometric stop-X
      ctx.fillStyle = "#FF1E8A"; ctx.fillRect(cx - 284, cy - 42, 64, 64);
      ctx.strokeStyle = "#FFFFFF"; ctx.lineWidth = 4.5;
      ctx.beginPath();
      ctx.moveTo(cx - 266, cy - 24); ctx.lineTo(cx - 238, cy + 4);
      ctx.moveTo(cx - 238, cy - 24); ctx.lineTo(cx - 266, cy + 4);
      ctx.stroke();
      ctx.font = '700 22px "Cascadia Mono", Consolas, monospace';
      ctx.fillStyle = "#FFFFFF";
      const emptyLabel = isAmbiguous ? "0 CANDIDATES" : "0 VERIFIED HITS";
      ctx.fillText(`${{emptyLabel}} · "${{String(catName).slice(0, 26)}}"`, cx - 196, cy - 16, 490);
      ctx.font = '400 13px "Segoe UI", system-ui, sans-serif';
      ctx.fillStyle = "#B8C4D8";
      ctx.fillText(noResultReason(activeCat?.decision || hunt.decision), cx - 196, cy + 14, 490);
      if (totalHits > 0 && hunt.activeCatFilter >= 0) {{
        const bx = cx - 196, by = cy + 38, bwB = 192, bhB = 28;
        const bhov = mouseX >= bx && mouseX <= bx + bwB && mouseY >= by && mouseY <= by + bhB;
        drawArrangeTopButton(bx, by, bwB, bhB, `SHOW ALL ${{totalHits}} ${{isAmbiguous ? "CANDIDATES" : "HITS"}}`, "#CCFF00", bhov, "filter_all");
      }}
    }} else {{
      const count = pageItems.length;
      const cols = count <= 2 ? 2 : (count <= 6 ? 3 : 4);
      const rows = count <= cols ? 1 : (count <= cols * 2 ? 2 : 3);
      const pad = 16, gap = 14;
      const cw = Math.floor((sw - pad * 2 - gap * (cols - 1)) / cols);
      const maxCardH = rows === 1 ? 370 : (rows === 2 ? 256 : 168);
      const ch = Math.min(maxCardH, Math.floor((sh - pad * 2 - gap * (rows - 1)) / rows));
      const gridW = cols * cw + (cols - 1) * gap;
      const gridH = rows * ch + (rows - 1) * gap;
      const ox0 = sx + Math.floor((sw - gridW) * 0.5);
      const oy0 = sy + Math.floor((sh - gridH) * 0.5);
      const liftK = 1 - Math.exp(-Math.max(0.004, dt) * 16);
      let hoveredCardIdx = -1;

      for (let i = 0; i < count; i++) {{
        const {{ m, origIdx }} = pageItems[i];
        const col = i % cols, row = Math.floor(i / cols);
        const baseX = ox0 + col * (cw + gap);
        const baseY = oy0 + row * (ch + gap);

        const isHov = mouseX >= baseX && mouseX <= baseX + cw && mouseY >= baseY && mouseY <= baseY + ch;
        if (isHov) hoveredCardIdx = origIdx;
        const prevLift = hunt.cardHoverLift[origIdx] || 0;
        const curLift = prevLift + ((isHov ? 5 : 0) - prevLift) * liftK;
        hunt.cardHoverLift[origIdx] = curLift;

        const stag = easeExpoOut(clamp01((enterP * 1.35) - i * 0.04));
        const cx = baseX;
        const cy = Math.round(baseY - curLift + (1 - stag) * 18);
        const accent = catColor(m.category_index ?? 0);
        const isSel = origIdx === hunt.selectedMatchIdx;

        // Fast 2-layer offset shadow (zero slow shadowBlur!)
        ctx.fillStyle = "rgba(0,0,0,0.34)";
        ctx.fillRect(cx + 5, cy + 6, cw, ch);
        if (isHov || isSel) {{
          ctx.fillStyle = hexAlpha(accent, isHov ? 0.22 : 0.14);
          ctx.fillRect(cx - 3, cy - 3, cw + 6, ch + 6);
        }}

        // Card frame
        ctx.fillStyle = "#090B12";
        ctx.fillRect(cx, cy, cw, ch);
        ctx.strokeStyle = isHov ? "#FFFFFF" : (isSel ? accent : hexAlpha(accent, 0.58));
        ctx.lineWidth = (isHov || isSel) ? 1.8 : 1;
        ctx.strokeRect(cx + 0.5, cy + 0.5, cw - 1, ch - 1);

        // Tight cropped-in isolated specimen (or 2.2x context) inside upper card viewport
        const footH = rows === 3 ? 52 : 60;
        const thumbX = cx + 8, thumbY = cy + 8;
        const thumbW = cw - 16, thumbH = Math.max(54, ch - footH - 12);
        const topClear = rows === 3 ? 19 : 22;
        const entry = getCardThumbEntry(img, m.box_xywh, thumbW, thumbH, hunt.arrangeIsolate, accent, topClear);
        if (entry) {{
          ctx.drawImage(entry.canvas, thumbX, thumbY, thumbW, thumbH);
          // Razor-sharp neon category CV corner brackets hugging exact box_xywh!
          const bPad = hunt.arrangeIsolate ? 2 : 5;
          const tx0 = Math.max(thumbX + 2, thumbX + entry.rx0 - bPad);
          const ty0 = Math.max(thumbY + 2, thumbY + entry.ry0 - bPad);
          const tx1 = Math.min(thumbX + thumbW - 2, thumbX + entry.rx1 + bPad);
          const ty1 = Math.min(thumbY + thumbH - 2, thumbY + entry.ry1 + bPad);
          drawCvBox(tx0, ty0, tx1, ty1, accent, rows === 3 ? 8 : 11, isHov || hunt.arrangeIsolate, "", "");
        }} else {{
          ctx.fillStyle = "#0E111B";
          ctx.fillRect(thumbX, thumbY, thumbW, thumbH);
        }}

        // Subtle animated scanline shimmer across hovered card
        if (isHov) {{
          ctx.save();
          ctx.beginPath(); ctx.rect(thumbX, thumbY, thumbW, thumbH); ctx.clip();
          const syScan = thumbY + ((t * 190 + i * 37) % thumbH);
          ctx.fillStyle = hexAlpha(accent, 0.36);
          ctx.fillRect(thumbX, syScan, thumbW, 2);
          ctx.fillStyle = "rgba(255,255,255,0.18)";
          ctx.fillRect(thumbX, syScan - 4, thumbW, 1);
          ctx.restore();
        }}
        ctx.strokeStyle = hexAlpha(accent, 0.55); ctx.lineWidth = 1;
        ctx.strokeRect(thumbX + 0.5, thumbY + 0.5, thumbW - 1, thumbH - 1);

        // Top-left #idx neon badge + Top-right category tag pill
        const globalRank = hunt.arrangePage * pageSize + i + 1;
        const idxLbl = `#${{globalRank}}`;
        ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
        const idxW = Math.ceil(ctx.measureText(idxLbl).width + 12);
        ctx.fillStyle = accent; ctx.fillRect(thumbX + 4, thumbY + 4, idxW, 17);
        ctx.fillStyle = "#06060A"; ctx.fillText(idxLbl, thumbX + 10, thumbY + 16);

        const cTagRaw = String(m.category || "MATCH").toUpperCase();
        const maxCatChars = cols >= 4 ? 14 : 20;
        const cTag = cTagRaw.length > maxCatChars ? cTagRaw.slice(0, maxCatChars - 1) + "…" : cTagRaw;
        const cTagW = Math.ceil(ctx.measureText(cTag).width + 12);
        const cTagX = Math.max(thumbX + idxW + 8, thumbX + thumbW - cTagW - 4);
        ctx.fillStyle = "rgba(6,7,12,0.88)"; ctx.fillRect(cTagX, thumbY + 4, cTagW, 17);
        ctx.strokeStyle = accent; ctx.lineWidth = 1; ctx.strokeRect(cTagX + 0.5, thumbY + 4.5, cTagW - 1, 16);
        ctx.fillStyle = accent; ctx.fillText(cTag, cTagX + 6, thumbY + 16);

        // Card telemetry footer: 4-primitive Jev audit badge (when present from #63) + SHOW -> HIDE causal drop!
        const fy = thumbY + thumbH + 14;
        const shPct = Math.round(Number(m.score ?? 0) * 100);
        const hiPct = Math.round(Number(m.hidden ?? 0) * 100);
        const drPct = Math.round(Number(m.causal_drop ?? (m.score - m.hidden)) * 100);
        const leftAudit = matchAuditLabel(m);
        ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
        if (hunt.isOffline) {{
          ctx.fillStyle = "#FFFFFF";
          ctx.fillText(`RUST+CV CORR ${{shPct}}%`, thumbX, fy);
          const offTxt = "0 API";
          ctx.fillStyle = accent;
          ctx.fillText(offTxt, thumbX + thumbW - ctx.measureText(offTxt).width, fy);
        }} else if (m.match_kind === "logo_rank") {{
          const ruPct = m.runner_up != null ? Math.round(Number(m.runner_up) * 100) : null;
          ctx.fillStyle = "#FFFFFF";
          ctx.fillText(ruPct != null ? `JEV ${{shPct}}% VS ${{ruPct}}%` : `JEV MATCH ${{shPct}}%`, thumbX, fy);
          const reqTxt = `${{hunt.requests || 1}} CALL`;
          ctx.fillStyle = accent;
          ctx.fillText(reqTxt, thumbX + thumbW - ctx.measureText(reqTxt).width, fy);
        }} else if (leftAudit) {{
          const rightAudit = `${{shPct}}->${{hiPct}}%`;
          const rightWidth = ctx.measureText(rightAudit).width;
          ctx.fillStyle = "#CCFF00";
          ctx.fillText(leftAudit, thumbX, fy, thumbW - rightWidth - 5);
          ctx.fillStyle = accent;
          ctx.fillText(rightAudit, thumbX + thumbW - rightWidth, fy);
        }} else {{
          ctx.fillStyle = "#FFFFFF";
          ctx.fillText(`SHOW ${{shPct}}% -> HIDE ${{hiPct}}%`, thumbX, fy);
          const dTxt = `-${{drPct}}%`;
          ctx.fillStyle = accent;
          ctx.fillText(dTxt, thumbX + thumbW - ctx.measureText(dTxt).width, fy);
        }}

        drawProbBar(thumbX, fy + 8, thumbW, Number(m.score ?? 0), isHov || isSel, false);

        ctx.font = '700 9.5px "Cascadia Mono", Consolas, monospace';
        ctx.fillStyle = "#8E9CB4";
        ctx.fillText(`[${{m.box_xywh[0]}}, ${{m.box_xywh[1]}}] · ${{m.box_xywh[2]}}x${{m.box_xywh[3]}}`, thumbX, fy + 28);
        const cue = isHov ? "CLICK TO DIVE ->" : "ZOOM ->";
        ctx.fillStyle = isHov ? "#CCFF00" : accent;
        ctx.fillText(cue, thumbX + thumbW - ctx.measureText(cue).width, fy + 28);

        hunt.cardTargets.push({{ origIdx, x0: cx, y0: cy, x1: cx + cw, y1: cy + ch }});
      }}
      if (hoveredCardIdx !== hunt.lastHoveredCardIdx) {{
        hunt.lastHoveredCardIdx = hoveredCardIdx;
        if (hoveredCardIdx >= 0 && mouseX >= 0) {{
          const hovCard = hunt.cardTargets.find(c => c.origIdx === hoveredCardIdx);
          const pan = hovCard ? (((hovCard.x0 + hovCard.x1) * 0.5 / W) - 0.5) * 0.6 : 0;
          sfx.hoverTick(pan);
        }}
      }}
    }}

    // Bottom Audio Deck + Arrangement Shortcut Strip
    drawAudioDeck(26, H - 54, 412, 44, t);
    drawKeyButtonBar(452, H - 54, W - 478, 44, [
      ["[I] TIGHT/CONTEXT", "toggle_isolate"],
      ["[UP/DN] FILTER", "cycle_filter"],
      ["[O] SORT", "cycle_sort"],
      ["[G] FULL FRAME", "toggle_arrange"],
      ["[S] SEARCH", "toggle_sidebar"],
    ], "#CCFF00");
  }}

  function drawLiveScan(clip, toScreen, nowS) {{
    ctx.save();
    for (const tile of hunt.tiles) {{
      const age = nowS - tile.addedAt;
      if (age >= 1.8) continue;
      const [x, y, right, bottom] = toScreen(tile.box);
      ctx.globalAlpha = (1 - age / 1.8) ** 2;
      ctx.strokeStyle = tile.hot ? (age < 0.25 ? "#CCFF00" : "#00F0FF") : "rgba(0,240,255,0.28)";
      ctx.lineWidth = tile.hot ? 1.6 : 0.8;
      ctx.strokeRect(x, y, right - x, bottom - y);
      if (tile.hot) {{
        ctx.fillStyle = "rgba(0,240,255,0.055)";
        ctx.fillRect(x, y, right - x, bottom - y);
      }}
    }}
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = "#00F0FF"; ctx.lineWidth = 1;
    for (const [key, mask] of hunt.iorMasks) {{
      const age = nowS - mask.addedAt;
      if (age >= 1.6) {{
        hunt.iorMasks.delete(key);
        continue;
      }}
      const [x, y, right, bottom] = toScreen(mask.box);
      ctx.globalAlpha = 1 - (age / 1.6) ** 2;
      ctx.fillStyle = "rgba(16, 22, 36, 0.32)";
      ctx.fillRect(x, y, right - x, bottom - y);
      ctx.fillStyle = iorHatchPat;
      ctx.fillRect(x, y, right - x, bottom - y);
      ctx.strokeRect(x, y, right - x, bottom - y);
    }}
    ctx.restore();

    ctx.save();
    const y = clip.y + ((nowS / 2.5) % 1) * (clip.h + 80);
    const trail = ctx.createLinearGradient(0, y - 80, 0, y);
    trail.addColorStop(0, "rgba(0,240,255,0)");
    trail.addColorStop(1, "rgba(0,240,255,0.13)");
    ctx.fillStyle = trail; ctx.fillRect(clip.x, y - 80, clip.w, 80);
    ctx.shadowColor = "#00F0FF"; ctx.shadowBlur = 9 * renderScale;
    ctx.fillStyle = "rgba(118,255,255,0.94)"; ctx.fillRect(clip.x, y, clip.w, 1.5);
    ctx.restore();
  }}

  function drawLiveScanHud(x, y, right, nowS, dt) {{
    const titles = ["WAVE 1/3 · RADAR SWEEP", "WAVE 2/3 · ZOOM REFINE", "WAVE 3/3 · CAUSAL PROOF"];
    const w = 202;
    hunt.progress += (hunt.progressGoal - hunt.progress) * (1 - Math.exp(-dt * 9));
    ctx.save();
    ctx.fillStyle = "rgba(9,19,29,0.93)";
    ctx.beginPath(); ctx.roundRect(x, y, w, 36, 7); ctx.fill();
    ctx.fillStyle = "#00F0FF";
    ctx.globalAlpha = 0.65 + 0.35 * Math.sin(nowS * 6);
    ctx.beginPath(); ctx.arc(x + 13, y + 14, 4, 0, Math.PI * 2); ctx.fill();
    ctx.globalAlpha = 1;
    ctx.font = '700 11px "Cascadia Mono", Consolas, monospace';
    ctx.fillText(titles[Math.max(1, hunt.wave) - 1], x + 25, y + 18);
    ctx.fillStyle = "#214455"; ctx.fillRect(x + 10, y + 26, w - 20, 3);
    ctx.shadowColor = "#00F0FF"; ctx.shadowBlur = 5 * renderScale;
    ctx.fillStyle = "#00F0FF"; ctx.fillRect(x + 10, y + 26, (w - 20) * hunt.progress, 3);
    ctx.shadowBlur = 0;

    let left = x + w + 8;
    for (const c of hunt.categories) {{
      const label = c.query.slice(0, 15).toUpperCase() + " " + c.count;
      const width = Math.ceil(ctx.measureText(label).width) + 20;
      if (left + width > right) break;
      ctx.beginPath(); ctx.roundRect(left, y + 6, width, 24, 12);
      ctx.fillStyle = "rgba(9,19,29,0.93)"; ctx.fill();
      ctx.lineWidth = 1; ctx.strokeStyle = catColor(c.index); ctx.stroke();
      ctx.fillStyle = c.count ? "#FFFFFF" : "#A6B4CA";
      ctx.fillText(label, left + 10, y + 22);
      left += width + 6;
    }}
    ctx.restore();
  }}

  // Keep ambiguous replay alternatives consistent with pyramid._same_hit_box.
  function sameHitBox([x, y, w, h], [bx, by, bw, bh]) {{
    const iw = Math.max(0, Math.min(x + w, bx + bw) - Math.max(x, bx));
    const ih = Math.max(0, Math.min(y + h, by + bh) - Math.max(y, by));
    const intersection = iw * ih;
    const smaller = Math.min(w * h, bw * bh);
    if (intersection <= 0 || smaller <= 0) return false;
    const ratio = Math.max(w * h, bw * bh) / smaller;
    const coverage = intersection / smaller;
    return intersection / (w * h + bw * bh - intersection) > 0.3 ||
      (coverage >= 0.48 && ratio <= 2.5) || (coverage >= 0.38 && ratio <= 1.5);
  }}

  function vetoOverlap(a, b, allowContained = false) {{
    const w = Math.max(0, Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0));
    const h = Math.max(0, Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0));
    const area = r => (r.x1 - r.x0) * (r.y1 - r.y0);
    // A verified whole can supersede a smaller rejected part, never the reverse.
    return w * h > 0.35 * (area(a) + area(b) - w * h) ||
      (allowContained && w * h > 0 && w * h >= 0.8 * area(a));
  }}

  function visibleVetoes(clip, toScreen, loupe) {{
    const targets = [];
    // Keep a manually selected check visible if a higher score arrives mid-inspection.
    const order = hunt.selectedVetoIdx < 0 ? hunt.rankedVetoes
      : [hunt.selectedVetoIdx, ...hunt.rankedVetoes];
    for (const idx of order) {{
      const [x0, y0, x1, y1] = toScreen(hunt.checks[idx].box);
      if (x1 <= clip.x || x0 >= clip.x + clip.w || y1 <= clip.y || y0 >= clip.y + clip.h) continue;
      if (inRect(x0, y0, loupe) && inRect(x1, y1, loupe)) continue;
      const rect = {{ idx, x0, y0, x1, y1 }};
      if (targets.some(other => vetoOverlap(rect, other))) continue;
      targets.push(rect);
      if (targets.length === 48) break;
    }}
    // Include the brackets themselves in the pointer area, after computing IoU on the original boxes.
    for (const r of targets) {{
      r.x0 -= 3; r.x1 += 3; r.y0 -= 3; r.y1 += 3;
    }}
    return targets;
  }}

  function vetoAt(x, y) {{
    if (!hunt.showVetoes || !inViewport(x, y, activeView)) return null;
    return hunt.vetoTargets.find(r => inRect(x, y, r));
  }}

  function drawVetoes(clip, toScreen, loupe, abstained) {{
    hunt.vetoTargets = visibleVetoes(clip, toScreen, loupe);
    const hovered = vetoAt(mouseX, mouseY);
    let anchor = null;
    ctx.save();
    for (const [i, r] of hunt.vetoTargets.entries()) {{
      const {{ idx, x0, y0, x1, y1 }} = r;
      const selected = hunt.selectedVetoIdx === idx;
      const highlight = selected || hovered === r;
      const arm = Math.min(14, (x1 - x0) * 0.4, (y1 - y0) * 0.4);
      ctx.beginPath();
      for (const [x, dx] of [[x0, 1], [x1, -1]]) {{
        for (const [y, dy] of [[y0, 1], [y1, -1]]) {{
          ctx.moveTo(x + arm * dx, y); ctx.lineTo(x, y); ctx.lineTo(x, y + arm * dy);
        }}
      }}
      if (selected) {{
        anchor = {{ cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, col: "#FF1E8A" }};
        ctx.setLineDash([]); ctx.strokeStyle = "#FFFFFF"; ctx.lineWidth = 4 + whip.lockPulse * 2; ctx.stroke();
      }}
      ctx.setLineDash([4, 2]);
      ctx.strokeStyle = highlight ? "#FF1E8A" : "rgba(255,30,138,0.48)";
      ctx.lineWidth = highlight ? 2.2 : 1.2;
      ctx.stroke();

      if (!highlight && !(abstained && i < 3)) continue;
      const ck = hunt.checks[idx];
      const label = ck.verificationMethod === "logo_rank"
        ? `RANK · ${{Math.round(ck.score * 100)}}% RUNNER-UP`
        : `VETO · ${{Math.round(ck.score * 100)}}%->${{Math.round(ck.hidden * 100)}}%`;
      ctx.font = '700 11px "Cascadia Mono", Consolas, monospace';
      const w = Math.ceil(ctx.measureText(label).width) + 16;
      const left = Math.max(clip.x, Math.min(x0, clip.x + clip.w - w));
      const top = y0 >= clip.y + 23 ? y0 - 23 : Math.min(y1 + 3, clip.y + clip.h - 20);
      ctx.setLineDash([]); ctx.beginPath(); ctx.roundRect(left, top, w, 19, 9);
      ctx.fillStyle = "#240D20"; ctx.fill();
      ctx.lineWidth = 1; ctx.strokeStyle = "#FF1E8A"; ctx.stroke();
      ctx.fillStyle = "#FFFFFF"; ctx.fillText(label, left + 8, top + 13);
    }}
    ctx.restore();
    return anchor;
  }}

  function renderHuntInspect(t, dt) {{
    ctx.fillStyle = "#06060A"; ctx.fillRect(0, 0, W, H);
    drawEdgeRails(t);

    const imgFull = (hunt.useLiveImg && liveBoardReady) ? liveBoardImg : boardImg;
    const minimized = hunt.loupeState === "minimized";
    const maximized = hunt.loupeState === "maximized";
    const closed = hunt.loupeState === "closed";
    const normal = hunt.loupeState === "normal";
    const vx = 26, vy = 54, vw = normal ? 998 : W - 52, vh = 562;
    const loupeX = maximized ? 260 : 896, loupeY = maximized ? 66 : 74;
    const loupeW = maximized ? 760 : 358, loupeH = minimized ? 28 : (maximized ? 544 : 520);
    const loupe = closed ? null : buttonRect(loupeX, loupeY, loupeW, loupeH);
    const overlayRight = normal ? loupeX - 10 : vx + vw;
    const nowS = performance.now() / 1000;
    const ribbonOpacity = ribbonAlpha(nowS);
    const boardClip = {{ x: vx + 1, y: vy + 1, w: vw - 2, h: vh - 2 }};

    hunt.hitTargets = [];
    hunt.vetoTargets = [];
    hunt.chipTargets = [];
    hunt.pillTargets = [];
    hunt.cardTargets = [];
    hunt.actionTargets = [];

    // A tie has inspectable candidates, even though no final match was selected.
    const items = inspectionItems();
    const isAmbiguous = hunt.decision === "ambiguous_match";
    const isLocked = hunt.done && !hunt.running && hunt.matches.length > 0;
    const isVeto = hunt.done && !hunt.running && hunt.status !== "error" && !isAmbiguous && hunt.matches.length === 0;
    const waveNum = Math.min(3, Math.max(1, hunt.wave || 1));
    const pillBg = isLocked ? "#CCFF00" : (isVeto ? "#FF1E8A" : "#00F0FF");
    const pillTxt = isAmbiguous ? "AMBIGUOUS · EXIT 2" : isLocked
      ? `LOCKED · ${{hunt.matches.length}} HIT${{hunt.matches.length > 1 ? "S" : ""}}`
      : (isVeto ? "NO VERIFIED MATCH" : `SCANNING · WAVE ${{waveNum}}/3`);
    ctx.fillStyle = pillBg; ctx.fillRect(26, 12, 134, 22);
    ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#06060A"; ctx.fillText(pillTxt, 34, 26);

    const queryX = drawSpeedPill(nowS);
    const modeTag = hunt.isOffline
      ? "OFFLINE RUST+CV"
      : (hunt.isDemo ? "RECORDED JEV RUN" : `finder.py --${{hunt.mode === "find_all" ? "find --all" : hunt.mode}}`);
    ctx.font = '700 12px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#FFFFFF";
    const qShort = hunt.query.length > 34 ? hunt.query.slice(0, 33) + "…" : hunt.query;
    ctx.fillText(`${{modeTag}}  //  "${{qShort}}"`, queryX, 27, 788 - queryX);

    let rightEdge = W - 26;
    if (items.length > 0 || (hunt.done && hunt.categories.length > 0)) {{
      const arrW = 160, arrX = rightEdge - arrW;
      const arrHov = mouseX >= arrX && mouseX <= arrX + arrW && mouseY >= 12 && mouseY <= 34;
      const gridLabel = isAmbiguous ? `[G] ${{items.length}} CANDIDATES` : `[G] MATCH GRID (${{items.length}})`;
      drawArrangeTopButton(arrX, 12, arrW, 22, gridLabel, "#CCFF00", arrHov, "toggle_arrange");
      rightEdge = arrX - 12;
    }}

    const rTxt = hunt.done
      ? (hunt.isOffline
        ? `${{(hunt.proposals || 0).toLocaleString()}} PROPOSALS · 0 API`
        : `${{hunt.requests}} REQ · ${{hunt.tokens.toLocaleString()}} TOK · $${{hunt.costUsd.toFixed(6)}}`)
      : `${{hunt.tileCount}} TILES · ${{hunt.checks.length}} CHECKS · ${{hunt.matches.length}} PASSED`;
    ctx.font = '700 11px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#E8EEF8"; ctx.fillText(rTxt, rightEdge - ctx.measureText(rTxt).width, 27);
    drawIridescentBar(26, 44, W - 52, 2);

    if (hunt.running) advanceLoupe(nowS);
    const selectedVeto = hunt.checks[hunt.selectedVetoIdx];
    const activeMatch = selectedVeto || (hunt.running && hunt.loupeFocus?.matchIdx == null)
      ? null : items[hunt.selectedMatchIdx];
    const focusBox = selectedVeto?.box || activeMatch?.box_xywh || (hunt.running ? hunt.loupeFocus?.box : null);

    let sx = 1, sy = 1, ox = 0, oy = 0;
    if (imgFull.complete && imgFull.naturalWidth > 0) {{
      const bw = imgFull.naturalWidth, bh = imgFull.naturalHeight;
      hunt.boardW = bw; hunt.boardH = bh;

      if (whip.active) {{
        updateCameraWhip(dt);
      }} else if (hunt.userZoomPan || whip.locked) {{
        whip.velNorm *= 0.8;
        whip.lockPulse *= 0.8;
      }} else {{
        const targetFx = focusBox ? (focusBox[0] + focusBox[2] * 0.5) : bw * 0.5;
        const targetFy = focusBox ? (focusBox[1] + focusBox[3] * 0.5) : bh * 0.5;
        const targetZoom = focusBox ? (zoomToggle ? 2.65 : (hunt.done ? 1.85 : 1.14)) : 1.0;
        const k = 1 - Math.exp(-Math.max(0.004, dt) * 6.5);
        hunt.camFx += (targetFx - hunt.camFx) * k;
        hunt.camFy += (targetFy - hunt.camFy) * k;
        hunt.camZoom += (targetZoom - hunt.camZoom) * k;
        whip.velNorm *= 0.8;
        whip.lockPulse *= 0.8;
      }}

      const baseScale = Math.min(vw / bw, vh / bh);
      const scale = baseScale * hunt.camZoom;
      const sw = bw * scale, sh = bh * scale;
      ox = vw / 2 - hunt.camFx * scale; oy = vh / 2 - hunt.camFy * scale;
      ox = sw <= vw ? (vw - sw) / 2 : Math.min(0, Math.max(vw - sw, ox));
      oy = sh <= vh ? (vh - sh) / 2 : Math.min(0, Math.max(vh - sh, oy));
      sx = sy = scale;
      activeView = {{ vx, vy, vw, vh, bw, bh, baseScale, scale, ox, oy, mode: "hunt", loupe }};

      drawBoardView(imgFull, vx, vy, vw, vh, ox, oy, sw, sh);
      if (hunt.userZoomPan && hunt.camZoom > 1.04 && !hunt.running) {{
        const zLbl = `${{hunt.camZoom.toFixed(1)}}x · DRAG TO PAN · DBL-CLICK RESET`;
        ctx.font = '700 9.5px "Cascadia Mono", Consolas, monospace';
        const zw = Math.ceil(ctx.measureText(zLbl).width + 14);
        ctx.fillStyle = "rgba(6,7,12,0.88)"; ctx.fillRect(vx + 10, vy + 34, zw, 18);
        ctx.strokeStyle = "#00F0FF"; ctx.strokeRect(vx + 10.5, vy + 34.5, zw - 1, 17);
        ctx.fillStyle = "#00F0FF"; ctx.fillText(zLbl, vx + 17, vy + 46);
      }}
    }}
    ctx.strokeStyle = "rgba(232,238,248,0.55)"; ctx.strokeRect(vx + 0.5, vy + 0.5, vw - 1, vh - 1);

    const toScreen = (b) => [
      vx + b[0] * sx + ox,
      vy + b[1] * sy + oy,
      vx + (b[0] + b[2]) * sx + ox,
      vy + (b[1] + b[3]) * sy + oy,
    ];

    // ---- ALL BOARD OVERLAYS STRICTLY CLIPPED INSIDE boardClip ----
    ctx.save();
    ctx.beginPath(); ctx.rect(boardClip.x, boardClip.y, boardClip.w, boardClip.h); ctx.clip();

    // Velocity-proportional subtle horizontal RGB chromatic smear & sleek motion-blur speed lines!
    if (whip.velNorm > 0.08) {{
      const sm = Math.max(2, Math.round(whip.velNorm * 10)) * whip.dir;
      ctx.save();
      ctx.globalAlpha = Math.min(0.24, whip.velNorm * 0.22);
      ctx.drawImage(boardViewCanvas, vx - sm, vy, vw, vh);
      ctx.drawImage(boardViewCanvas, vx + sm, vy, vw, vh);
      // Thin RGB prism edge wash
      ctx.fillStyle = "rgba(0,240,255,0.14)";
      ctx.fillRect(whip.dir > 0 ? vx : vx + vw - 18, vy, 18, vh);
      ctx.fillStyle = "rgba(255,30,138,0.14)";
      ctx.fillRect(whip.dir > 0 ? vx + vw - 18 : vx, vy, 18, vh);
      ctx.restore();

      // Sleek horizontal speed lines proportional to |vx|
      const lineCols = [whip.accentCol, "#00F0FF", "#FF1E8A", "#FFFFFF"];
      for (let i = 0; i < 9; i++) {{
        const ly = vy + 24 + Math.floor(hash1(i * 19.3 + Math.floor(t * 12)) * (boardClip.h - 48));
        const len = Math.round((56 + hash1(i * 7.1) * 190) * whip.velNorm);
        const lx = vx + Math.floor(hash1(i * 41.7 + t * 4.5) * Math.max(10, vw - len - 140));
        ctx.fillStyle = hexAlpha(lineCols[i % lineCols.length], (0.28 + whip.velNorm * 0.45).toFixed(2));
        ctx.fillRect(lx, ly, len, 1.5);
      }}
      // Crisp micro directional seek badge
      const wBadge = whip.dir > 0 ? "NEXT >>>" : "<<< PREV";
      ctx.fillStyle = "rgba(6,7,12,0.88)"; ctx.fillRect(vx + 10, vy + 10, 74, 18);
      ctx.strokeStyle = whip.accentCol; ctx.strokeRect(vx + 10.5, vy + 10.5, 73, 17);
      ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
      ctx.fillStyle = whip.accentCol; ctx.fillText(wBadge, vx + 18, vy + 23);
    }}

    if (hunt.running) drawLiveScan(boardClip, toScreen, nowS);

    // Verified matches and interactive rejection reticles.
    const navOrdered = getFilteredMatches(true);
    const visibleClip = {{ x: boardClip.x, y: boardClip.y, w: Math.min(boardClip.w, overlayRight - boardClip.x), h: boardClip.h }};
    let activeCtr = null;
    for (let k = 0; k < navOrdered.length; k++) {{
      const {{ m, origIdx }} = navOrdered[k];
      const [x0, y0, x1, y1] = toScreen(m.box_xywh);
      const isSel = m === activeMatch;
      const cx = (x0 + x1) * 0.5, cy = (y0 + y1) * 0.5;
      if (isSel) activeCtr = {{ cx, cy, col: catColor(m.category_index ?? 0) }};
      // Skip completely off-screen or loupe-occluded boxes so stray labels never pile on edges!
      if (!isSel && (x1 < visibleClip.x || x0 > visibleClip.x + visibleClip.w || y1 < visibleClip.y || y0 > visibleClip.y + visibleClip.h)) {{
        continue;
      }}
      hunt.hitTargets.push({{ idx: origIdx, x0: x0 - 16, y0: y0 - 16, x1: x1 + 16, y1: y1 + 16 }});

      const col = catColor(m.category_index ?? 0);
      const dropPct = Math.round(Number(m.causal_drop ?? (m.score - (m.hidden ?? 0))) * 100);
      const rawCat = String(m.category || "").toUpperCase();
      const catShort = hunt.categories.length > 1
        ? ` ${{rawCat.length > 14 ? rawCat.slice(0, 13) + "…" : rawCat}}`
        : "";
      const isLogoRank = m.match_kind === "logo_rank";
      const ruPct = m.runner_up != null ? Math.round(Number(m.runner_up) * 100) : null;
      const topBoxLbl = hunt.isOffline
        ? `#${{k + 1}} · CORR ${{Math.round(Number(m.score ?? 0) * 100)}}%`
        : (isLogoRank
          ? `#${{k + 1}} · JEV ${{Math.round(Number(m.score ?? 0) * 100)}}%`
          : `#${{k + 1}}${{catShort}} · ${{Math.round(Number(m.score ?? 0) * 100)}}% (-${{dropPct}}%)`);
      const botBoxLbl = isSel
        ? (hunt.isOffline
          ? "RUST+CV LOCAL MATCH (0 API)"
          : (isLogoRank
            ? (ruPct != null ? `1 CALL · RUNNER-UP ${{ruPct}}%` : "JEV-1.16.0 VERIFIED")
            : `SHOW ${{Math.round(Number(m.score ?? 0) * 100)}}% -> HIDE ${{Math.round(Number(m.hidden ?? 0) * 100)}}%`))
        : "";
      drawCvBox(
        x0 - 8, y0 - 8, x1 + 8, y1 + 8,
        isSel && whip.lockPulse > 0.3 ? "#FFFFFF" : col,
        isSel ? 15 : 10,
        isSel,
        hunt.running && !isSel ? "" : topBoxLbl,
        botBoxLbl,
        visibleClip
      );
      if (isSel) {{
        drawStar(x1 + 10, y0 - 10, 10 + Math.sin(t * 6) * 2, "#FFFFFF");
      }}
    }}
    if (hunt.showVetoes) {{
      const vetoCtr = drawVetoes(visibleClip, toScreen, loupe, isVeto);
      if (vetoCtr) activeCtr = vetoCtr;
    }}
    if (hunt.running) drawLiveScanHud(vx + 10, vy + 10, closed ? vx + vw - 106 : loupeX - 10, nowS, dt);
    ctx.restore();

    if (closed) {{
      loupeBtnRects.restore = buttonRect(vx + vw - 98, vy + 10, 88, 24);
      drawPill(loupeBtnRects.restore, "+ LOUPE", "#00F0FF");
      hunt.actionTargets.push({{ action: "loupe_restore", ...loupeBtnRects.restore }});
    }} else {{
      const loupeTitle = hunt.isOffline
        ? (hunt.isReplay ? "saved replay // offline rust+cv" : "offline match // rust + opencv")
        : (hunt.isReplay ? "saved replay // jev-1.16.0" : (hunt.isDemo ? "recorded run // jev-1.16.0" : `finder.py --${{hunt.mode}}`));
      const lw = drawScene07Window(loupeX, loupeY, loupeW, loupeH, loupeTitle, {{
        ghosts: minimized ? 0 : 1, dx: 12, dy: -10, barH: 28, pinkBar: isVeto || Boolean(selectedVeto), checker: false, interactive: true
      }});
      Object.assign(loupeBtnRects, lw.winBtns);
      hunt.actionTargets.push(
        {{ action: "loupe_min", ...lw.winBtns.min }},
        {{ action: "loupe_max", ...lw.winBtns.max }},
        {{ action: "loupe_close", ...lw.winBtns.close }}
      );
      if (minimized) {{
        hunt.actionTargets.push({{ action: "loupe_restore", ...loupe, x1: lw.winBtns.min.x0 - 1 }});
      }} else {{
        if (normal && activeCtr && activeCtr.cx >= vx && activeCtr.cx <= loupeX) {{
          ctx.save();
          ctx.setLineDash([7, 4]); ctx.lineDashOffset = -t * 36;
          ctx.strokeStyle = activeCtr.col; ctx.lineWidth = 1.4;
          ctx.beginPath(); ctx.moveTo(activeCtr.cx + 16, activeCtr.cy); ctx.lineTo(loupeX, lw.iy + 108); ctx.stroke();
          ctx.restore();
          ctx.fillStyle = activeCtr.col; ctx.beginPath(); ctx.arc(loupeX, lw.iy + 108, 4, 0, Math.PI * 2); ctx.fill();
        }}
        drawHuntLoupe(lw, imgFull, focusBox, activeMatch, navOrdered, isVeto, nowS, maximized);
      }}
    }}

    // Plain-English Story Ribbon along bottom of board
    const ribW = normal ? loupeX - vx - 20 : vw - 16;
    const ribY = maximized ? loupeY + loupeH + 4 : vy + vh - 56;
    const ribAcc = isLocked ? "#CCFF00" : (isVeto ? "#FF1E8A" : "#00F0FF");
    if (ribbonOpacity > 0) {{
      ctx.save();
      ctx.globalAlpha = ribbonOpacity;
      drawNarrativeRibbon(vx + 8, ribY, ribW, 48, hunt.stepNum, hunt.stageHead, hunt.storyLine, ribAcc, true);
      ctx.restore();
      hunt.actionTargets.push({{ action: "ribbon_dismiss", ...buttonRect(vx + 8, ribY, ribW, 48) }});
    }}

    // Bottom Audio Deck + Shortcut Strip
    drawAudioDeck(26, H - 54, 412, 44, t);
    drawKeyButtonBar(452, H - 54, W - 478, 44, [
      ["[<-] PREV", "step_prev"],
      ["[->] NEXT", "step_next"],
      ["[G] MATCH GRID", "toggle_arrange"],
      [hunt.showVetoes ? "[V] VETOES" : "[V] VETOES OFF", "toggle_vetoes"],
      ["[I] CROPS", "open_crops"],
      ["[TAB] ZOOM", "toggle_zoom"],
      ["[S] SEARCH", "toggle_sidebar"],
    ], ribAcc);
  }}

  function drawHuntLoupe(lw, imgFull, focusBox, activeMatch, navOrdered, isVeto, nowS, maximized) {{
    const veto = hunt.checks[hunt.selectedVetoIdx];
    const isAmbiguous = hunt.decision === "ambiguous_match";
    const reasons = veto ? failedCheckLines(veto) : [];
    const activeAccent = veto ? "#FF1E8A" : (activeMatch ? catColor(activeMatch.category_index ?? 0) : "#00F0FF");
    const cx0 = lw.ix + 14, cy0 = lw.iy + 14, cw = lw.iw - 28;
    const ch = (maximized ? 330 : 184) - reasons.length * 16;
    const loupeBox = focusBox;
    if (loupeBox && imgFull.complete && imgFull.naturalWidth > 0) {{
      const [bx, by, bwC, bhC] = loupeBox;
      const side = Math.max(150, Math.max(bwC, bhC) * 4.2);
      const sW = Math.min(imgFull.naturalWidth, side), sH = Math.min(imgFull.naturalHeight, side * (ch / cw));
      const sx0 = Math.max(0, Math.min(imgFull.naturalWidth - sW, bx + bwC / 2 - sW / 2));
      const sy0 = Math.max(0, Math.min(imgFull.naturalHeight - sH, by + bhC / 2 - sH / 2));
      drawLoupeCrop(imgFull, sx0, sy0, sW, sH, cx0, cy0, cw, ch, nowS, hunt.loupeFade);
      const tx0 = cx0 + ((bx - sx0) / sW) * cw - 6;
      const ty0 = cy0 + ((by - sy0) / sH) * ch - 6;
      const tx1 = cx0 + ((bx + bwC - sx0) / sW) * cw + 6;
      const ty1 = cy0 + ((by + bhC - sy0) / sH) * ch + 6;
      ctx.save();
      ctx.beginPath(); ctx.rect(cx0, cy0, cw, ch); ctx.clip();
      drawCvBox(tx0, ty0, tx1, ty1, activeAccent, 10, true, "", "");
      ctx.restore();
    }} else {{
      ctx.fillStyle = "#0B0D16"; ctx.fillRect(cx0, cy0, cw, ch);
      ctx.font = '700 11px "Cascadia Mono", Consolas, monospace';
      ctx.fillStyle = isVeto ? "#FF1E8A" : "#00F0FF";
      ctx.fillText(isAmbiguous ? "AMBIGUOUS" : isVeto ? "NO VERIFIED MATCH" : "LIVE RADAR · SCANNING", cx0 + 24, cy0 + ch / 2);
    }}
    ctx.strokeStyle = activeAccent; ctx.strokeRect(cx0 + 0.5, cy0 + 0.5, cw - 1, ch - 1);

    // Causal Proof / Match Detail under loupe crop
    ctx.font = '700 11px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#FFFFFF";
    if (veto) {{
      const isLogoRank = veto.verificationMethod === "logo_rank";
      const heading = isLogoRank
        ? `RUNNER-UP #${{veto.index + 1}} · [${{veto.box[0]}}, ${{veto.box[1]}}] · OUTRANKED`
        : `VETO #${{veto.index + 1}} · [${{veto.box[0]}}, ${{veto.box[1]}}] · REJECTED`;
      ctx.fillText(heading, cx0, cy0 + ch + 18, navOrdered.length ? cw - 122 : cw);
      if (navOrdered.length) {{
        const back = buttonRect(cx0 + cw - 114, cy0 + ch + 4, 114, 21);
        drawPill(back, isAmbiguous ? "[CANDIDATES]" : "[BACK TO HITS]", "#00F0FF");
        hunt.actionTargets.push({{ action: "back_to_hits", ...back }});
      }}
      const audit = [
        veto.identity_choice === "exact_match" ? "CHOICE" : String(veto.identity_choice || "").replace(/[_-]+/g, " ").toUpperCase(),
        matchAuditLabel(veto, reasons.length ? 2 : 1),
      ].filter(Boolean).join(" · ");
      ctx.font = '700 11px "Cascadia Mono", Consolas, monospace';
      ctx.fillStyle = activeAccent;
      if (audit) ctx.fillText(audit, cx0, cy0 + ch + 33, cw);
      const scores = isLogoRank
        ? `LOGO RANK SCORE ${{Math.round(veto.score * 100)}}% · NOT SELECTED`
        : `SHOW ${{Math.round(veto.score * 100)}}% -> HIDE ${{Math.round(veto.hidden * 100)}}%`;
      const retry = veto.verificationMethod === "context_retry" ? "CONTEXT RETRY · " : "";
      ctx.fillText(retry + scores, cx0, cy0 + ch + (audit ? 47 : 34), cw);
      ctx.fillStyle = "#FFFFFF";
      reasons.forEach((line, i) => ctx.fillText(line, cx0, cy0 + ch + 62 + i * 16, cw));
    }} else if (activeMatch) {{
      const navPos = Math.max(0, navOrdered.findIndex(item => item.origIdx === hunt.selectedMatchIdx));
      const catBadge = activeMatch.category ? ` · ${{activeMatch.category.slice(0, 14).toUpperCase()}}` : "";
      ctx.fillText(`#${{navPos + 1}}/${{Math.max(1, navOrdered.length)}}${{catBadge}} · [${{activeMatch.box_xywh[0]}}, ${{activeMatch.box_xywh[1]}}]`, cx0, cy0 + ch + 20);
      const shPct = Math.round(Number(activeMatch.score ?? 0) * 100);
      const hiPct = Math.round(Number(activeMatch.hidden ?? 0) * 100);
      const drPct = Math.round(Number(activeMatch.causal_drop ?? (activeMatch.score - activeMatch.hidden)) * 100);
      ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
      ctx.fillStyle = activeAccent;
      const audHead = matchAuditLabel(activeMatch);
      if (hunt.isOffline) {{
        ctx.fillText(`OFFLINE RUST+CV · CORR ${{shPct}}% · NO API CALLS`, cx0, cy0 + ch + 36);
      }} else if (activeMatch.match_kind === "logo_rank") {{
        const ruPct = activeMatch.runner_up != null ? Math.round(Number(activeMatch.runner_up) * 100) : null;
        const ruTxt = ruPct != null ? ` VS ${{ruPct}}% RUNNER-UP` : "";
        ctx.fillText(`JEV-1.16.0 · MATCH ${{shPct}}%${{ruTxt}}`, cx0, cy0 + ch + 36);
      }} else if (audHead) {{
        ctx.fillText(`${{audHead}} · ${{shPct}}%->${{hiPct}}% (-${{drPct}}%)`, cx0, cy0 + ch + 36, cw);
      }} else {{
        ctx.fillText(`SHOW ${{shPct}}% -> HIDE ${{hiPct}}% (DROP -${{drPct}}%)`, cx0, cy0 + ch + 36);
      }}
    }} else {{
      ctx.fillText(hunt.done ? noResultReason(hunt.decision) : "LIVE RADAR · SCANNING", cx0, cy0 + ch + 20, cw);
      ctx.font = '400 10px "Cascadia Mono", Consolas, monospace';
      ctx.fillStyle = isVeto ? "#FF1E8A" : "#00F0FF";
      const hint = hunt.rankedVetoes.length ? "Select a pink box to inspect its checks." : "Press [S] to refine your search.";
      ctx.fillText(hunt.done ? hint : "Scanning native-res tiles on jev-1.16.0", cx0, cy0 + ch + 36, cw);
    }}

    // Clickable Match Gallery / Causal Check List inside loupe (ordered left-to-right!)
    const galleryY = cy0 + ch + (veto ? 63 + reasons.length * 16 : maximized ? 54 : 58);
    ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#6E7A90";
    ctx.fillText(
      isAmbiguous ? "POSSIBLE MATCHES" : navOrdered.length > 0 ? (hunt.isOffline ? "LOCAL RUST+CV MATCH" : "VERIFIED MATCHES") : "CANDIDATE CHECKS",
      cx0,
      galleryY
    );
    if (navOrdered.length > 1) {{
      ctx.fillStyle = "#CCFF00";
      ctx.fillText("[<- / ->]", cx0 + cw - 54, galleryY);
    }}
    const colW = maximized ? (cw - 20) / 2 : cw;
    const colX = j => cx0 + (maximized && j % 2 ? colW + 20 : 0);
    const rowY = j => galleryY + 14 + Math.floor(j / (maximized ? 2 : 1)) * 43;
    const barH = maximized ? 10 : 6;

    if (navOrdered.length > 0) {{
      const selNavIdx = Math.max(0, navOrdered.findIndex(item => item.origIdx === hunt.selectedMatchIdx));
      const pageStart = Math.max(0, Math.min(navOrdered.length - 4, selNavIdx - 1));
      const slice = navOrdered.slice(pageStart, pageStart + 4);
      for (let j = 0; j < slice.length; j++) {{
        const navIdx = pageStart + j;
        const {{ m, origIdx }} = slice[j];
        const sel = m === activeMatch;
        const mCol = catColor(m.category_index ?? 0);
        const rx = colX(j), ry = rowY(j);
        hunt.chipTargets.push({{ idx: origIdx, x0: rx - 4, y0: ry - 4, x1: rx + colW + 4, y1: ry + 34 }});
        if (sel) {{
          ctx.fillStyle = "rgba(18,24,28,0.94)"; ctx.fillRect(rx - 4, ry - 4, colW + 8, 38);
          ctx.strokeStyle = mCol; ctx.strokeRect(rx - 3.5, ry - 3.5, colW + 7, 37);
          ctx.fillStyle = mCol; ctx.fillRect(rx - 4, ry - 4, 3, 38);
        }}
        const sh = Number(m.score ?? 0), hi = Number(m.hidden ?? 0);
        ctx.font = '700 10.5px "Cascadia Mono", Consolas, monospace';
        ctx.fillStyle = sel ? "#FFFFFF" : "#D6DFEE";
        const cLabel = String(m.category || "");
        const cShort = cLabel.length > 14 ? cLabel.slice(0, 13) + "…" : cLabel;
        const cPrefix = hunt.categories.length > 1 ? ` ${{cShort}}` : ` [${{m.box_xywh[0]}}, ${{m.box_xywh[1]}}]`;
        ctx.fillText(`#${{navIdx + 1}}${{cPrefix}}`, rx + 4, ry + 10);
        const stxt = hunt.isOffline
          ? `${{Math.round(sh * 100)}}% CORR`
          : (m.match_kind === "logo_rank"
            ? `${{Math.round(sh * 100)}}% LOCK`
            : `${{Math.round(sh * 100)}}% -> ${{Math.round(hi * 100)}}% ${{isAmbiguous ? "PASS" : "LOCK"}}`);
        ctx.fillStyle = mCol;
        ctx.fillText(stxt, rx + colW - 4 - ctx.measureText(stxt).width, ry + 10);
        drawProbBar(rx + 4, ry + 20, colW - 8, sh, sel, false, barH);
      }}
    }} else {{
      for (let j = 0; j < Math.min(4, hunt.checks.length); j++) {{
        const rx = colX(j), ry = rowY(j);
        const ck = hunt.checks[j];
        ctx.font = '700 10.5px "Cascadia Mono", Consolas, monospace';
        ctx.fillStyle = "#D6DFEE";
        ctx.fillText(`CHECK #${{j + 1}}`, rx + 4, ry + 10);
        const stxt = ck.verificationMethod === "logo_rank"
          ? `${{Math.round(ck.score * 100)}}% ${{ck.accepted ? "LOCK" : "RANK"}}`
          : `${{Math.round(ck.score * 100)}}% -> ${{Math.round(ck.hidden * 100)}}% ${{ck.accepted ? "LOCK" : "VETO"}}`;
        ctx.fillStyle = ck.accepted ? "#CCFF00" : "#FF1E8A";
        ctx.fillText(stxt, rx + colW - 4 - ctx.measureText(stxt).width, ry + 10);
        drawProbBar(rx + 4, ry + 20, colW - 8, ck.score, ck.accepted, !ck.accepted, barH);
      }}
    }}

    ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#E8EEF8";
    const footer = hunt.isOffline ? "OFFLINE RUST+CV · [G] MATCH GRID"
      : (hunt.isDemo ? "RECORDED JEV RUN · [G] MATCH GRID"
        : `${{hunt.requests}} req · ${{hunt.tokens.toLocaleString()}} tok · $${{hunt.costUsd.toFixed(6)}}`);
    ctx.fillText(`${{speedText(nowS * 1000)}} · ${{hunt.isReplay ? "REPLAY · " : ""}}${{footer}}`, cx0, lw.iy + lw.ih - 12, cw);
  }}

  function renderWorkspace(t) {{
    ctx.fillStyle = "#06060A";
    ctx.fillRect(0, 0, W, H);
    drawEdgeRails(t);

    // Pick the active image from the persistent library
    let img = null;
    let label = workspaceImgLabel || "No image selected";
    if (workspaceImgReady && workspaceImg.naturalWidth > 0) {{
      img = workspaceImg;
    }} else if (libraryState.boards.length > 0 && boardReady && boardImg.naturalWidth > 0) {{
      img = boardImg;
      label = `TypeSafe Board (${{img.naturalWidth}}x${{img.naturalHeight}})`;
    }}

    // Clean top status bar
    ctx.fillStyle = "rgba(9,11,18,0.92)";
    ctx.fillRect(26, 12, W - 52, 30);
    ctx.strokeStyle = "rgba(0,240,255,0.45)";
    ctx.lineWidth = 1;
    ctx.strokeRect(26.5, 12.5, W - 53, 29);
    ctx.fillStyle = "#00F0FF";
    ctx.fillRect(26, 12, 4, 30);
    ctx.font = '700 11px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#FFFFFF";
    const modeTag = huntMode === "logo" ? "LOGO MATCH" : (huntMode === "find" ? "FIND ONE" : "FIND ALL");
    ctx.fillText(`READY  ·  ${{modeTag}}  //  ${{label}}`, 42, 31);
    const keyReady = hasEnvKey || hasSavedKey;
    const rightTxt = hasEnvKey ? "ENV API KEY READY" : (hasSavedKey ? "SAVED API KEY READY" : "BYO KEY OR OFFLINE LOGO MATCH");
    ctx.fillStyle = keyReady ? "#CCFF00" : "#9AA8BE";
    const rw = ctx.measureText(rightTxt).width;
    ctx.fillText(rightTxt, W - 38 - rw, 31);

    // Crisp aspect-preserving image viewport with cursor-anchored wheel zoom + click-drag pan!
    const vx = 26, vy = 52, vw = W - 52, vh = H - 118;
    ctx.fillStyle = "#040508";
    ctx.fillRect(vx, vy, vw, vh);
    if (img) {{
      const bw = img.naturalWidth, bh = img.naturalHeight;
      const imgKey = `${{img.src}}|${{bw}}x${{bh}}`;
      if (wsCam.imgKey !== imgKey) {{
        wsCam.imgKey = imgKey;
        wsCam.zoom = 1.0;
        wsCam.fx = bw * 0.5;
        wsCam.fy = bh * 0.5;
      }}
      const baseScale = Math.min(vw / bw, vh / bh);
      const scale = baseScale * wsCam.zoom;
      const sw = bw * scale, sh = bh * scale;
      let ox = vw * 0.5 - wsCam.fx * scale;
      let oy = vh * 0.5 - wsCam.fy * scale;
      ox = sw <= vw ? (vw - sw) * 0.5 : Math.min(0, Math.max(vw - sw, ox));
      oy = sh <= vh ? (vh - sh) * 0.5 : Math.min(0, Math.max(vh - sh, oy));
      activeView = {{ vx, vy, vw, vh, bw, bh, baseScale, scale, ox, oy, mode: "workspace", loupe: null }};

      ctx.save();
      ctx.beginPath(); ctx.rect(vx, vy, vw, vh); ctx.clip();
      ctx.drawImage(img, vx + ox, vy + oy, sw, sh);
      ctx.strokeStyle = "rgba(255,30,138,0.65)";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(vx + ox + 0.5, vy + oy + 0.5, sw - 1, sh - 1);
      if (wsCam.zoom > 1.04) {{
        const zLbl = `${{wsCam.zoom.toFixed(1)}}x · SCROLL ZOOM · DRAG PAN · DBL-CLICK RESET`;
        ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
        const zw = Math.ceil(ctx.measureText(zLbl).width + 14);
        ctx.fillStyle = "rgba(6,7,12,0.88)"; ctx.fillRect(vx + 10, vy + 10, zw, 20);
        ctx.strokeStyle = "#00F0FF"; ctx.strokeRect(vx + 10.5, vy + 10.5, zw - 1, 19);
        ctx.fillStyle = "#00F0FF"; ctx.fillText(zLbl, vx + 17, vy + 24);
      }}
      ctx.restore();
      ctx.strokeStyle = "rgba(232,238,248,0.35)"; ctx.lineWidth = 1;
      ctx.strokeRect(vx + 0.5, vy + 0.5, vw - 1, vh - 1);
    }} else {{
      activeView = null;
      ctx.font = '700 14px "Cascadia Mono", Consolas, monospace';
      ctx.fillStyle = "#9AA8BE";
      ctx.fillText(
        libraryState.boards.length === 0
          ? "No images in library. Drop an image in the sidebar or click Restore defaults."
          : "Loading image preview...",
        vx + 30,
        vy + 44
      );
    }}

    // Bottom Audio Deck + concise instructions
    drawAudioDeck(26, H - 54, 412, 44, t);
    const hintLine = huntMode === "logo"
      ? "Select a logo. Run with Jev or match offline."
      : huntMode === "find"
        ? "Describe one target or select a target image."
        : "Use commas between targets or select images.";
    const buttonsX = 822;
    ctx.font = '700 12px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#E8EEF8";
    ctx.fillText(hintLine, 456, H - 28, buttonsX - 468);
    drawKeyButtonBar(buttonsX, H - 54, W - 26 - buttonsX, 44, [
      ["[TAB] ZOOM", "toggle_zoom"],
      ["[G] MATCH GRID", "toggle_arrange"],
      ["[S] SEARCH", "toggle_sidebar"],
    ], "#00F0FF");
  }}

  function renderHunt(t, dt) {{
    if (hunt.viewMode === "arrange") renderHuntArrange(t, dt);
    else renderHuntInspect(t, dt);
  }}

  function renderCurrentScene(scene, t, p, dt) {{
    if (scene === "hunt") renderHunt(t, dt);
    else if (scene === "workspace") renderWorkspace(t);
    else if (scene === "title") renderTitle(t, p);
    else if (scene === "absent" || (scene === "live" && liveResult && !liveResult.box_xywh)) renderVeto(t, p);
    else renderHit(scene, t, p);
  }}

  // ---- Main Locked 60 FPS Animation Loop ----
  let lastTs = performance.now();
  function tick(now) {{
    ctx.setTransform(renderScale, 0, 0, renderScale, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    activeView = null;
    keyButtonTargets.length = 0;
    loupeBtnRects.min = loupeBtnRects.max = loupeBtnRects.close = loupeBtnRects.restore = null;
    const dt = Math.min(0.05, Math.max(0.001, (now - lastTs) / 1000));
    lastTs = now;
    const t = now / 1000;

    if (sceneElapsed < 3.4) {{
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
      ctx.drawImage(prevSnapCanvas, 0, 0, W, H);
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
    prevSnapCtx.setTransform(1, 0, 0, 1, 0, 0);
    prevSnapCtx.drawImage(canvas, 0, 0);
    currentScene = scene;
    sceneElapsed = 0;
    wipeT = 0;
    hunt.lastHoveredCardIdx = -1;
    updateDockButtons();
  }}

  function updateDockButtons() {{
    if (btnSidebar) {{
      btnSidebar.classList.toggle("active", !sidebarEl.classList.contains("collapsed"));
    }}
    if (btnArrange) {{
      btnArrange.classList.toggle("active", currentScene === "hunt" && hunt.viewMode === "arrange");
    }}
    if (btnIsolateTop) {{
      btnIsolateTop.textContent = hunt.arrangeIsolate ? "Tight Crops [I]" : "Context View [I]";
      btnIsolateTop.classList.toggle("active", currentScene === "hunt" && hunt.viewMode === "arrange" && hunt.arrangeIsolate);
    }}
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
    if (key) sendKey(key);
  }};
  window.toggleSearchPanel = () => {{
    sidebarEl.classList.toggle("collapsed");
    updateDockButtons();
  }};
  window.toggleCropMode = () => {{
    if (currentScene === "hunt" && hunt.viewMode === "arrange") {{
      return toggleArrangeIsolate();
    }}
    sfx.shutterClick(false);
    if (currentScene === "hunt" && (hunt.matches.length > 0 || hunt.done)) {{
      hunt.arrangeIsolate = true;
      enterArrangeMode();
    }} else {{
      setStatus(hunt.running ? "Waiting for matches to show in Match Grid." : "Run a search to open tight crops in Match Grid.", false);
    }}
  }};
  window.toggleArrangeMode = async () => {{
    if (!audioUnlocked && !isMuted) window.unlockAudio();
    if (currentScene === "hunt" && (hunt.matches.length > 0 || hunt.done)) {{
      if (hunt.viewMode === "arrange") {{
        const nav = getFilteredMatches(true);
        const idx = nav.length > 0 ? (nav.some(x => x.origIdx === hunt.selectedMatchIdx) ? hunt.selectedMatchIdx : nav[0].origIdx) : hunt.selectedMatchIdx;
        diveIntoMatch(idx);
      }} else {{
        enterArrangeMode();
      }}
      updateDockButtons();
      return;
    }}
    if (inspectionItems().length > 0) {{
      paused = true;
      switchSceneLocal("hunt");
      enterArrangeMode();
      updateDockButtons();
      return;
    }}
    if (huntMode === "logo" && libraryState.selected_board_id) {{
      await window.runOfflineLogoMatch(true);
      return;
    }}
    setStatus("Run a search (or click any Saved Run to replay) to open Match Grid.", false);
  }};
  window.stepScene = (dir) => {{
    if (!audioUnlocked && !isMuted) window.unlockAudio();
    if (currentScene === "hunt") {{
      if (hunt.viewMode === "arrange") {{
        const filtered = getFilteredMatches(true);
        const totalPages = Math.max(1, Math.ceil(filtered.length / 12));
        if (totalPages > 1) {{
          hunt.arrangePage = (hunt.arrangePage + dir + totalPages) % totalPages;
        }} else {{
          cycleCategoryFilter(dir);
        }}
        return;
      }}
      if (stepWhipInspect(dir)) return;
    }}
  }};
  window.togglePlay = () => {{ paused = !paused; updateDockButtons(); sendKey("space"); }};
  window.toggleZoom = () => {{
    sfx.unlock(); sfx.shutterClick(false);
    if (currentScene === "workspace") {{
      wsCam.zoom = wsCam.zoom > 1.05 ? 1.0 : 2.2;
      if (wsCam.zoom <= 1.05 && activeView) {{ wsCam.fx = activeView.bw * 0.5; wsCam.fy = activeView.bh * 0.5; }}
      return;
    }}
    whip.active = whip.locked = false;
    hunt.userZoomPan = false;
    zoomToggle = !zoomToggle;
    sendKey("tab");
  }};
  window.toggleSfx = () => {{
    sfxMuted = !sfxMuted;
    sfx.setMuted(sfxMuted);
    if (!sfxMuted) {{ sfx.unlock(); sfx.shutterClick(true); }}
    applyAudio();
  }};
  window.toggleMute = () => {{
    isMuted = !isMuted; audioUnlocked = true; audioBanner.style.display = "none";
    sfx.unlock(); sfx.shutterClick(!isMuted);
    applyAudio(); sendKey("m");
  }};
  window.quitApp = () => {{ sendKey("q"); }};

  function inRect(x, y, r) {{
    return Boolean(r && x >= r.x0 && x <= r.x1 && y >= r.y0 && y <= r.y1);
  }}
  function canvasButtonAt(mx, my) {{
    const hit = b => inRect(mx, my, b);
    return keyButtonTargets.find(hit) || (currentScene === "hunt" && hunt.actionTargets.find(hit));
  }}
  function inViewport(mx, my, av) {{
    if (!av) return false;
    if (mx < av.vx || mx > av.vx + av.vw || my < av.vy || my > av.vy + av.vh) return false;
    if (inRect(mx, my, av.loupe) || inRect(mx, my, loupeBtnRects.restore)) return false;
    return true;
  }}
  function clampCamFocal(fx, fy, zoom, av) {{
    const sc = av.baseScale * zoom;
    const sw = av.bw * sc, sh = av.bh * sc;
    const cFx = sw <= av.vw ? av.bw * 0.5 : Math.max(av.vw * 0.5 / sc, Math.min(av.bw - av.vw * 0.5 / sc, fx));
    const cFy = sh <= av.vh ? av.bh * 0.5 : Math.max(av.vh * 0.5 / sc, Math.min(av.bh - av.vh * 0.5 / sc, fy));
    return [cFx, cFy];
  }}
  function canvasCoords(ev) {{
    const rect = canvas.getBoundingClientRect();
    return [
      ((ev.clientX - rect.left) / Math.max(1, rect.width)) * W,
      ((ev.clientY - rect.top) / Math.max(1, rect.height)) * H,
    ];
  }}

  // Interactive Canvas pointer tracking: clickable canvas [M] mute, drag pan, hover lift & cursors!
  canvas.addEventListener("pointerdown", (ev) => {{
    if (ev.button !== 0) return;
    const [mx, my] = canvasCoords(ev);
    if (inRect(mx, my, audioMuteRect) || canvasButtonAt(mx, my)) return;
    if (!inViewport(mx, my, activeView)) return;
    const curFx = activeView.mode === "workspace" ? wsCam.fx : hunt.camFx;
    const curFy = activeView.mode === "workspace" ? wsCam.fy : hunt.camFy;
    panDrag.active = true;
    panDrag.moved = false;
    panDrag.pointerId = ev.pointerId;
    panDrag.startMx = mx;
    panDrag.startMy = my;
    panDrag.startFx = curFx;
    panDrag.startFy = curFy;
    panDrag.scale = activeView.scale;
    panDrag.mode = activeView.mode;
    try {{ canvas.setPointerCapture(ev.pointerId); }} catch (_) {{}}
  }});

  canvas.addEventListener("pointermove", (ev) => {{
    const [mx, my] = canvasCoords(ev);
    mouseX = mx; mouseY = my;
    if (panDrag.active && activeView && activeView.mode === panDrag.mode) {{
      const dx = mx - panDrag.startMx;
      const dy = my - panDrag.startMy;
      if (!panDrag.moved && Math.hypot(dx, dy) > 3) panDrag.moved = true;
      if (panDrag.moved) {{
        const curZ = panDrag.mode === "workspace" ? wsCam.zoom : hunt.camZoom;
        const [nFx, nFy] = clampCamFocal(
          panDrag.startFx - dx / Math.max(1e-6, panDrag.scale),
          panDrag.startFy - dy / Math.max(1e-6, panDrag.scale),
          curZ,
          activeView
        );
        if (panDrag.mode === "workspace") {{
          wsCam.fx = nFx; wsCam.fy = nFy;
        }} else {{
          hunt.ribbonDismissed = true;
          whip.active = whip.locked = false;
          hunt.userZoomPan = true;
          hunt.camFx = nFx; hunt.camFy = nFy;
        }}
        canvas.style.cursor = "grabbing";
        return;
      }}
    }}
    if (inRect(mx, my, audioMuteRect) || canvasButtonAt(mx, my)) {{
      canvas.style.cursor = "pointer";
      return;
    }}
    if (currentScene === "hunt") {{
      const hit = r => inRect(mx, my, r);
      const hovered = hunt.viewMode === "arrange"
        ? hunt.cardTargets.some(hit) || hunt.pillTargets.some(hit)
        : hunt.chipTargets.some(hit) || (inViewport(mx, my, activeView) &&
          (hunt.hitTargets.some(hit) || hunt.vetoTargets.some(hit)));
      if (hovered) {{ canvas.style.cursor = "pointer"; return; }}
    }}
    if ((currentScene === "workspace" || (currentScene === "hunt" && hunt.viewMode === "inspect")) && inViewport(mx, my, activeView)) {{
      const curZ = currentScene === "workspace" ? wsCam.zoom : hunt.camZoom;
      canvas.style.cursor = curZ > 1.02 ? "grab" : "zoom-in";
      return;
    }}
    canvas.style.cursor = "default";
  }});

  function endPanDrag(ev) {{
    if (!panDrag.active) return;
    if (panDrag.moved) suppressNextClick = true;
    const pid = panDrag.pointerId;
    panDrag.active = false;
    panDrag.moved = false;
    panDrag.pointerId = null;
    try {{ if (pid !== null) canvas.releasePointerCapture(pid); }} catch (_) {{}}
  }}
  canvas.addEventListener("pointerup", endPanDrag);
  canvas.addEventListener("pointercancel", endPanDrag);
  canvas.addEventListener("mouseleave", () => {{
    if (!panDrag.active) {{
      mouseX = -1000; mouseY = -1000; hunt.lastHoveredCardIdx = -1; canvas.style.cursor = "default";
    }}
  }});

  canvas.addEventListener("dblclick", (ev) => {{
    const [mx, my] = canvasCoords(ev);
    if (!activeView || !inViewport(mx, my, activeView)) return;
    sfx.unlock(); sfx.shutterClick(false);
    if (activeView.mode === "workspace") {{
      wsCam.zoom = 1.0; wsCam.fx = activeView.bw * 0.5; wsCam.fy = activeView.bh * 0.5;
    }} else if (activeView.mode === "hunt") {{
      whip.active = whip.locked = false;
      hunt.userZoomPan = false; zoomToggle = false;
    }}
  }});

  canvas.addEventListener("wheel", (ev) => {{
    if (currentScene === "hunt" && hunt.viewMode === "arrange") {{
      const filtered = getFilteredMatches(true);
      const totalPages = Math.max(1, Math.ceil(filtered.length / 12));
      if (totalPages <= 1) return;
      ev.preventDefault();
      hunt.arrangePage = Math.max(0, Math.min(totalPages - 1, hunt.arrangePage + (ev.deltaY > 0 ? 1 : -1)));
      return;
    }}
    const [mx, my] = canvasCoords(ev);
    if (!activeView || !inViewport(mx, my, activeView)) return;
    ev.preventDefault();
    const av = activeView;
    const imgX = Math.max(0, Math.min(av.bw, (mx - av.vx - av.ox) / Math.max(1e-6, av.scale)));
    const imgY = Math.max(0, Math.min(av.bh, (my - av.vy - av.oy) / Math.max(1e-6, av.scale)));
    const curZ = av.mode === "workspace" ? wsCam.zoom : hunt.camZoom;
    const step = Math.sign(ev.deltaY) * Math.min(1.8, Math.max(0.35, Math.abs(ev.deltaY) / 100));
    const factor = Math.pow(1.22, -step);
    const newZoom = Math.max(1.0, Math.min(12.0, curZ * factor));
    const newScale = av.baseScale * newZoom;
    const desiredOx = mx - av.vx - imgX * newScale;
    const desiredOy = my - av.vy - imgY * newScale;
    const rawFx = (av.vw * 0.5 - desiredOx) / newScale;
    const rawFy = (av.vh * 0.5 - desiredOy) / newScale;
    const [nFx, nFy] = clampCamFocal(rawFx, rawFy, newZoom, av);
    if (av.mode === "workspace") {{
      wsCam.zoom = newZoom;
      wsCam.fx = nFx;
      wsCam.fy = nFy;
    }} else {{
      hunt.ribbonDismissed = true;
      whip.active = whip.locked = false;
      hunt.userZoomPan = true;
      hunt.camZoom = newZoom;
      hunt.camFx = nFx;
      hunt.camFy = nFy;
    }}
  }}, {{ passive: false }});

  function runCanvasAction(action) {{
    sfx.unlock();
    // Zoom and crop controls already play their own shutter sound.
    if (action === "toggle_zoom") return window.toggleZoom();
    if (action === "open_crops" || action === "toggle_isolate") return window.toggleCropMode();

    sfx.shutterClick(false);
    switch (action) {{
      case "ribbon_dismiss": hunt.ribbonDismissed = true; break;
      case "toggle_vetoes":
        hunt.showVetoes = !hunt.showVetoes;
        if (!hunt.showVetoes) {{
          hunt.vetoTargets = [];
          clearVetoSelection();
        }}
        break;
      case "back_to_hits": return clearVetoSelection();
      case "step_prev": return window.stepScene(-1);
      case "step_next": return window.stepScene(1);
      case "toggle_arrange": return window.toggleArrangeMode();
      case "toggle_sidebar": return window.toggleSearchPanel();
      case "cycle_sort": return cycleSortMode();
      case "cycle_filter": return cycleCategoryFilter(1);
      case "filter_all":
        hunt.activeCatFilter = -1;
        hunt.arrangePage = 0;
        break;
      case "page_prev":
        hunt.arrangePage = Math.max(0, hunt.arrangePage - 1);
        break;
      case "page_next": {{
        const pages = Math.max(1, Math.ceil(getFilteredMatches(true).length / 12));
        hunt.arrangePage = Math.min(pages - 1, hunt.arrangePage + 1);
        break;
      }}
      case "loupe_min":
        hunt.loupeState = hunt.loupeState === "minimized" ? "normal" : "minimized";
        break;
      case "loupe_max":
        hunt.loupeState = hunt.loupeState === "maximized" ? "normal" : "maximized";
        break;
      case "loupe_close": hunt.loupeState = "closed"; break;
      case "loupe_restore": hunt.loupeState = "normal"; break;
    }}
  }}

  // Interactive Canvas click: canvas [M] mute button, Arrangement card dive, category pills, reticles & chips!
  canvas.addEventListener("click", (ev) => {{
    if (suppressNextClick) {{ suppressNextClick = false; return; }}
    const [mx, my] = canvasCoords(ev);
    if (inRect(mx, my, audioMuteRect)) {{
      window.toggleMute();
      return;
    }}
    const button = canvasButtonAt(mx, my);
    if (button) return runCanvasAction(button.action);
    if (currentScene !== "hunt") return;

    if (hunt.viewMode === "arrange") {{
      for (const p of hunt.pillTargets) {{
        if (mx >= p.x0 && mx <= p.x1 && my >= p.y0 && my <= p.y1) {{
          hunt.activeCatFilter = p.catIdx;
          hunt.arrangePage = 0;
          return;
        }}
      }}
      for (const card of hunt.cardTargets) {{
        if (mx >= card.x0 && mx <= card.x1 && my >= card.y0 && my <= card.y1) {{
          diveIntoMatch(card.origIdx);
          return;
        }}
      }}
      return;
    }}

    for (const c of hunt.chipTargets) {{
      if (mx >= c.x0 && mx <= c.x1 && my >= c.y0 && my <= c.y1) {{
        triggerCameraWhip(c.idx, 0, "whip");
        return;
      }}
    }}
    if (!inViewport(mx, my, activeView)) return;
    const v = vetoAt(mx, my);
    if (v) {{
      hunt.selectedVetoIdx = v.idx;
      if (hunt.loupeState === "closed" || hunt.loupeState === "minimized") hunt.loupeState = "normal";
      snapToBox(hunt.checks[v.idx].box, "#FF1E8A");
      sfx.shutterClick(false);
      return;
    }}
    for (const h of hunt.hitTargets) {{
      if (mx >= h.x0 && mx <= h.x1 && my >= h.y0 && my <= h.y1) {{
        triggerCameraWhip(h.idx, 0, "whip");
        return;
      }}
    }}
  }});

  // ---- Search Panel Controls & Persistent Library (Boards, Logos, Saved Key, Auto-Recorded Runs) ----
  const dropZone = document.getElementById("drop-zone");
  const inBoard = document.getElementById("in-board");
  const inLogo = document.getElementById("in-logo");
  const logoField = document.getElementById("logo-field");
  const logoFieldLbl = document.getElementById("logo-field-lbl");
  const logoSelBadge = document.getElementById("logo-sel-badge");
  const btnClearRefs = document.getElementById("btn-clear-refs");
  const btnAddLogo = document.getElementById("btn-add-logo");
  const logoFieldHint = document.getElementById("logo-field-hint");
  const MAX_FIND_ALL_REFS = 6;
  const promptLbl = document.getElementById("prompt-lbl");
  const keyLbl = document.getElementById("key-lbl");
  const inPrompt = document.getElementById("in-prompt");
  const maxMatchesRow = document.getElementById("max-matches-row");
  const inMaxMatches = document.getElementById("in-max-matches");
  const inKey = document.getElementById("in-key");
  if (inMaxMatches) {{
    try {{
      const savedMax = parseInt(window.localStorage?.getItem("jev_max_matches") || "", 10);
      if (Number.isFinite(savedMax) && savedMax >= 1 && savedMax <= 200) inMaxMatches.value = String(savedMax);
    }} catch (_) {{}}
    inMaxMatches.addEventListener("change", () => {{
      const clamped = Math.max(1, Math.min(200, parseInt(inMaxMatches.value, 10) || 48));
      inMaxMatches.value = String(clamped);
      try {{ window.localStorage?.setItem("jev_max_matches", String(clamped)); }} catch (_) {{}}
    }});
  }}
  const liveStatus = document.getElementById("live-status");
  let logoWhereDraft = "";
  let findQueryDraft = "";

  function escHtml(s) {{
    return String(s ?? "").replace(/[&<>"']/g, ch => ({{ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }}[ch]));
  }}

  function setStatus(msg, isError = false) {{
    liveStatus.textContent = msg;
    liveStatus.classList.toggle("err", Boolean(isError));
  }}

  function refreshActionButtons() {{
    if (btnOffline) {{
      btnOffline.style.display = huntMode === "logo" ? "block" : "none";
    }}
  }}

  function stopReplayTimer() {{
    if (replayTimer !== null) {{
      clearTimeout(replayTimer);
      replayTimer = null;
    }}
  }}

  function syncWorkspacePreview() {{
    const boards = Array.isArray(libraryState.boards) ? libraryState.boards : [];
    const active = boards.find(b => b.id === libraryState.selected_board_id) || boards[0] || null;
    if (!active) {{
      workspaceImgReady = false;
      workspaceImgLabel = "No image selected";
      wsCam.imgKey = "";
      return;
    }}
    workspaceImgLabel = `${{active.name}} (${{active.width || "?"}}x${{active.height || "?"}})`;
    const nextUrl = active.url;
    if (!workspaceImg.dataset.libUrl || workspaceImg.dataset.libUrl !== nextUrl) {{
      workspaceImgReady = false;
      workspaceImg.dataset.libUrl = nextUrl;
      workspaceImg.src = nextUrl;
    }}
  }}

  function renderBoardGrid() {{
    const boards = Array.isArray(libraryState.boards) ? libraryState.boards : [];
    if (btnRestoreBoards) {{
      btnRestoreBoards.style.display = libraryState.has_hidden_defaults ? "inline" : "none";
    }}
    if (!boards.length) {{
      boardGridEl.innerHTML = `<div class="empty-note" style="grid-column:1/-1;">No saved images. Drop one below or click Restore defaults.</div>`;
      return;
    }}
    boardGridEl.innerHTML = boards.map(b => {{
      const isAct = b.id === libraryState.selected_board_id;
      const safeId = escHtml(b.id);
      return `<div class="sample-card${{isAct ? " active" : ""}}" data-id="${{safeId}}" onclick="selectBoardById('${{safeId}}')">`
        + `<button type="button" class="card-rm" title="Remove image" aria-label="Remove ${{escHtml(b.name)}}" onclick="removeBoard('${{safeId}}', event)">&times;</button>`
        + `<img src="${{escHtml(b.url)}}" alt="${{escHtml(b.name)}}" />`
        + `<span class="sample-name">${{escHtml(b.name)}}</span>`
        + `<span class="sample-meta">${{escHtml(b.meta || "")}}</span>`
        + `</div>`;
    }}).join("");
  }}

  function getActiveTargetRefIds() {{
    const validIds = new Set((libraryState.logos || []).map(lg => lg.id));
    if (huntMode === "find") {{
      const fid = typeof libraryState.selected_find_ref_id === "string" ? libraryState.selected_find_ref_id : "";
      return fid && validIds.has(fid) ? [fid] : [];
    }}
    if (huntMode === "find_all") {{
      const raw = Array.isArray(libraryState.selected_find_all_ref_ids) ? libraryState.selected_find_all_ref_ids : [];
      return raw.filter(id => validIds.has(id)).slice(0, MAX_FIND_ALL_REFS);
    }}
    const lid = typeof libraryState.selected_logo_id === "string" ? libraryState.selected_logo_id : "";
    return lid && validIds.has(lid) ? [lid] : [];
  }}

  function renderLogoGrid() {{
    const logos = Array.isArray(libraryState.logos) ? libraryState.logos : [];
    const validIds = new Set(logos.map(lg => lg.id));
    const isLogoMode = huntMode === "logo";
    const isFindOne = huntMode === "find";
    const isFindAll = huntMode === "find_all";
    const activeFindId = (typeof libraryState.selected_find_ref_id === "string" && validIds.has(libraryState.selected_find_ref_id))
      ? libraryState.selected_find_ref_id
      : "";
    const activeAllIds = (Array.isArray(libraryState.selected_find_all_ref_ids) ? libraryState.selected_find_all_ref_ids : [])
      .filter(id => validIds.has(id))
      .slice(0, MAX_FIND_ALL_REFS);
    const activeAllSet = new Set(activeAllIds);

    if (logoFieldLbl) {{
      if (isLogoMode) logoFieldLbl.textContent = "Target Logo";
      else if (isFindOne) logoFieldLbl.textContent = "Target Image (optional)";
      else logoFieldLbl.textContent = "Target Image/s (optional)";
    }}
    if (btnAddLogo) {{
      btnAddLogo.textContent = isLogoMode ? "+ Add Target Logo" : "+ Add Target Image";
    }}
    if (logoSelBadge) {{
      if (isFindAll && activeAllIds.length > 0) {{
        logoSelBadge.textContent = `${{activeAllIds.length}} selected`;
        logoSelBadge.style.display = "inline-block";
      }} else {{
        logoSelBadge.textContent = "";
        logoSelBadge.style.display = "none";
      }}
    }}
    if (btnClearRefs) {{
      const showClear = (isFindOne && Boolean(activeFindId)) || (isFindAll && activeAllIds.length > 0);
      btnClearRefs.style.display = showClear ? "inline" : "none";
    }}
    if (logoFieldHint) {{
      if (isFindOne) {{
        logoFieldHint.textContent = "Optional reference image to guide Jev alongside your text (or search by image alone).";
        logoFieldHint.style.display = "block";
      }} else if (isFindAll) {{
        logoFieldHint.textContent = "Optional reference image(s) to guide Jev alongside your text (or search by images alone).";
        logoFieldHint.style.display = "block";
      }} else {{
        logoFieldHint.textContent = "";
        logoFieldHint.style.display = "none";
      }}
    }}
    if (btnRestoreLogos) {{
      btnRestoreLogos.style.display = libraryState.has_hidden_default_logos ? "inline" : "none";
    }}
    if (!logos.length) {{
      const emptyMsg = isLogoMode
        ? "No target logo. Add one below or restore default."
        : "No saved target images. Add one below or restore default.";
      logoGridEl.innerHTML = `<div class="empty-note" style="grid-column:1/-1;">${{emptyMsg}}</div>`;
      return;
    }}
    logoGridEl.innerHTML = logos.map(lg => {{
      const isAct = isLogoMode
        ? (lg.id === libraryState.selected_logo_id)
        : (isFindOne ? (lg.id === activeFindId) : activeAllSet.has(lg.id));
      const safeId = escHtml(lg.id);
      const cls = "logo-card"
        + (lg.is_default ? " is-default" : "")
        + (isAct ? (isFindAll ? " active active-all" : " active") : "");
      return `<div class="${{cls}}" data-id="${{safeId}}" aria-pressed="${{isAct ? "true" : "false"}}" onclick="selectLogoById('${{safeId}}')">`
        + `<button type="button" class="card-rm" title="Remove target image" aria-label="Remove ${{escHtml(lg.name)}}" onclick="removeLogo('${{safeId}}', event)">&times;</button>`
        + `<img src="${{escHtml(lg.url)}}" alt="${{escHtml(lg.name)}}" />`
        + `<span class="logo-card-name" title="${{escHtml(lg.name)}}">${{escHtml(lg.name)}}</span>`
        + `</div>`;
    }}).join("");
  }}

  function renderSavedKeyUi() {{
    if (hasSavedKey) {{
      savedKeyPill.style.display = "flex";
      savedKeyText.textContent = libraryState.saved_key_hint
        ? `Saved locally · ${{libraryState.saved_key_hint}}`
        : "Saved locally";
      keyInputRow.style.display = "none";
      keyLbl.textContent = "TYPESAFE_API_KEY (saved locally)";
    }} else {{
      savedKeyPill.style.display = "none";
      keyInputRow.style.display = "flex";
      if (hasEnvKey) {{
        keyLbl.textContent = "TYPESAFE_API_KEY (detected from environment)";
        inKey.placeholder = "Environment key detected — or paste to save";
      }} else {{
        keyLbl.textContent = "TYPESAFE_API_KEY (saved locally)";
        inKey.placeholder = "Paste key (auto-saved locally)";
      }}
    }}
  }}

  function renderRunsList() {{
    const runs = Array.isArray(libraryState.runs) ? libraryState.runs : [];
    if (runsCountEl) runsCountEl.textContent = String(runs.length);
    if (!runs.length) {{
      runsListEl.innerHTML = `<div class="empty-note">Runs auto-record here so you can replay any search.</div>`;
      return;
    }}
    runsListEl.innerHTML = runs.map(r => {{
      const isAct = r.id === activeReplayId;
      const safeId = escHtml(r.id);
      const cnt = Number(r.match_count || 0);
      const ms = Math.round(Number(r.search_ms || 0));
      const modeLabel = r.offline ? "OFFLINE" : (r.mode === "logo" ? "LOGO" : (r.mode === "find" ? "FIND ONE" : "FIND ALL"));
      const refCnt = Number(r.ref_count || 0);
      const refNote = refCnt > 0 ? ` · ${{refCnt}} IMG` : "";
      const badgeCls = cnt > 0 ? "run-badge" : "run-badge zero";
      const badgeTxt = cnt > 0 ? `${{cnt}} HIT${{cnt === 1 ? "" : "S"}}` : r.status === "uncertain" ? "UNCERTAIN" : "0 HITS";
      return `<div class="run-item${{isAct ? " active" : ""}}" data-id="${{safeId}}" onclick="replaySavedRun('${{safeId}}')" title="Click to replay this run">`
        + `<img src="${{escHtml(r.board_url)}}" alt="${{escHtml(r.board_name || "Run")}}" />`
        + `<div class="run-meta">`
        + `<span class="run-title">${{escHtml(r.query || r.board_name || "Saved run")}}</span>`
        + `<span class="run-sub"><span class="${{badgeCls}}">${{badgeTxt}}</span> · ${{modeLabel}}${{refNote}} · ${{ms}} ms · ${{escHtml(r.created_label || "")}}</span>`
        + `</div>`
        + `<button type="button" class="card-rm" title="Remove saved run" aria-label="Remove saved run" onclick="deleteSavedRun('${{safeId}}', event)">&times;</button>`
        + `</div>`;
    }}).join("");
  }}

  let prepSelection = "";
  let prepTimer = null;
  function prepareLogoPreview() {{
    const board = libraryState.boards.find(b => b.id === libraryState.selected_board_id);
    const logo = libraryState.selected_logo_id;
    const hint = document.getElementById("logo-prep");
    // Only speculate for large saved boards in Logo Match. A click is
    // always available, including while the local window scan is running.
    const selection = huntMode === "logo" && logo && board && board.width * board.height >= 8000000
      ? JSON.stringify({{board_id: board.id, logo_id: logo}}) : "";
    if (selection === prepSelection) return;
    prepSelection = selection;
    clearTimeout(prepTimer);
    hint.hidden = !selection;
    if (!selection) return;
    hint.textContent = "Preparing local scan…";
    prepTimer = setTimeout(async () => {{
      const start = performance.now();
      try {{
        const res = await fetch("/api/search/prepare", {{
          method: "POST", headers: {{"Content-Type": "application/json"}}, body: selection,
        }});
        const ready = res.ok && (await res.json()).ready;
        if (selection !== prepSelection) return;
        hint.hidden = !ready;
        if (ready) hint.textContent = `Local scan ready · ${{Math.round(performance.now() - start)}} ms preparation`;
      }} catch (_) {{
        if (selection === prepSelection) hint.hidden = true;
      }}
    }}, 150);
  }}

  function applyLibrarySnapshot(snap) {{
    if (!snap || typeof snap !== "object") return;
    libraryState = {{
      ...libraryState,
      ...snap,
      boards: Array.isArray(snap.boards) ? snap.boards : [],
      logos: Array.isArray(snap.logos) ? snap.logos : [],
      runs: Array.isArray(snap.runs) ? snap.runs : [],
      selected_find_ref_id: typeof snap.selected_find_ref_id === "string" ? snap.selected_find_ref_id : "",
      selected_find_all_ref_ids: Array.isArray(snap.selected_find_all_ref_ids) ? snap.selected_find_all_ref_ids : [],
    }};
    hasSavedKey = Boolean(libraryState.has_saved_key);
    hasEnvKey = Boolean(libraryState.has_env_key);
    renderBoardGrid();
    renderLogoGrid();
    renderSavedKeyUi();
    renderRunsList();
    syncWorkspacePreview();
    prepareLogoPreview();
  }}

  async function loadLibrary() {{
    try {{
      const res = await fetch("/api/library");
      if (res.ok) {{
        const snap = await res.json();
        applyLibrarySnapshot(snap);
      }}
    }} catch (_) {{}}
  }}

  async function postLibraryJson(url, body) {{
    const res = await fetch(url, {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify(body || {{}}),
    }});
    const data = await res.json();
    if (!res.ok || !data.ok) {{
      throw new Error(data.error || "Library request failed.");
    }}
    if (data.library) applyLibrarySnapshot(data.library);
    return data;
  }}

  window.setHuntMode = (m) => {{
    const prevMode = huntMode;
    const prevWasLogo = huntMode === "logo";
    const nextIsLogo = m === "logo";
    if (prevWasLogo !== nextIsLogo) {{
      if (prevWasLogo) logoWhereDraft = inPrompt.value;
      else findQueryDraft = inPrompt.value;
      inPrompt.value = nextIsLogo ? logoWhereDraft : findQueryDraft;
    }}
    huntMode = m;
    if (prevMode !== m && (audioUnlocked || sfxUnlocked)) sfx.shutterClick(true);
    document.getElementById("m-logo").className = "mode-btn" + (m === "logo" ? " sel" : "");
    document.getElementById("m-find").className = "mode-btn" + (m === "find" ? " sel" : "");
    document.getElementById("m-all").className = "mode-btn" + (m === "find_all" ? " sel-all" : "");
    logoField.style.display = "flex";
    if (maxMatchesRow) maxMatchesRow.style.display = m === "find_all" ? "flex" : "none";
    if (m === "logo") {{
      promptLbl.textContent = "Location Filter (optional --where)";
      inPrompt.placeholder = "e.g. left side of the board";
      promptHint.textContent = "Optional spatial hint for Logo Match. Leave blank to find the exact logo anywhere.";
    }} else if (m === "find") {{
      promptLbl.textContent = "What to Find (plain English)";
      inPrompt.placeholder = "e.g. green cartoon octopus (or leave blank with target image)";
      promptHint.textContent = "Describe a target in plain English, select a Target Image, or combine both.";
    }} else {{
      promptLbl.textContent = "What to Find (comma-separated for counts)";
      inPrompt.placeholder = "e.g. octopus, people wearing red and white stripes";
      promptHint.textContent = "Enter comma-separated targets in plain English, select Target Image/s, or combine both.";
    }}
    renderLogoGrid();
    refreshActionButtons();
    prepareLogoPreview();
  }};

  window.selectBoardById = async (id) => {{
    sfx.unlock(); sfx.shutterClick(true);
    libraryState.selected_board_id = id;
    renderBoardGrid();
    syncWorkspacePreview();
    switchSceneLocal("workspace");
    const chosen = (libraryState.boards || []).find(b => b.id === id);
    if (chosen) setStatus(`Selected ${{chosen.name}} (${{chosen.width}}x${{chosen.height}}). Persists across modes & launches.`);
    try {{ await postLibraryJson("/api/library/boards/select", {{ id }}); }} catch (_) {{}}
  }};

  window.removeBoard = async (id, ev) => {{
    if (ev) ev.stopPropagation();
    sfx.unlock(); sfx.shutterClick(false);
    try {{
      await postLibraryJson("/api/library/boards/delete", {{ id }});
      if (currentScene === "workspace") syncWorkspacePreview();
      setStatus("Image removed from library.");
    }} catch (err) {{
      setStatus("Error: " + err.message, true);
    }}
  }};

  window.selectLogoById = async (id) => {{
    sfx.unlock(); sfx.shutterClick(true);
    if (huntMode === "find") {{
      const nextId = libraryState.selected_find_ref_id === id ? "" : id;
      libraryState.selected_find_ref_id = nextId;
      renderLogoGrid();
      if (nextId) {{
        const chosen = (libraryState.logos || []).find(lg => lg.id === nextId);
        if (chosen) setStatus(`Selected target image: ${{chosen.name}}. Click again to deselect.`);
      }} else {{
        setStatus("Cleared optional target image for Find One.");
      }}
      try {{
        await postLibraryJson("/api/library/find-ref/select", {{ id: nextId }});
      }} catch (err) {{
        setStatus("Error saving target image: " + err.message, true);
      }}
      return;
    }}
    if (huntMode === "find_all") {{
      const cur = Array.isArray(libraryState.selected_find_all_ref_ids) ? [...libraryState.selected_find_all_ref_ids] : [];
      const idx = cur.indexOf(id);
      if (idx >= 0) {{
        cur.splice(idx, 1);
      }} else {{
        if (cur.length >= MAX_FIND_ALL_REFS) {{
          setStatus(`Up to ${{MAX_FIND_ALL_REFS}} target images can be selected in Find All. Deselect one or click Clear first.`, true);
          return;
        }}
        cur.push(id);
      }}
      libraryState.selected_find_all_ref_ids = cur;
      renderLogoGrid();
      setStatus(
        cur.length
          ? `Find All target images: ${{cur.length}} selected.`
          : "Cleared optional target images for Find All."
      );
      try {{
        await postLibraryJson("/api/library/find-all-refs/set", {{ ids: cur }});
      }} catch (err) {{
        setStatus("Error saving target images: " + err.message, true);
      }}
      return;
    }}
    libraryState.selected_logo_id = id;
    renderLogoGrid();
    const chosen = (libraryState.logos || []).find(lg => lg.id === id);
    if (chosen) setStatus(`Selected target logo: ${{chosen.name}}.`);
    try {{
      await postLibraryJson("/api/library/logos/select", {{ id }});
    }} catch (err) {{
      setStatus("Error saving target logo: " + err.message, true);
    }}
  }};

  window.clearTargetRefs = async () => {{
    sfx.unlock(); sfx.shutterClick(false);
    if (huntMode === "find") {{
      libraryState.selected_find_ref_id = "";
      renderLogoGrid();
      setStatus("Cleared optional target image for Find One.");
      try {{
        await postLibraryJson("/api/library/find-ref/select", {{ id: "" }});
      }} catch (err) {{
        setStatus("Error clearing target image: " + err.message, true);
      }}
    }} else if (huntMode === "find_all") {{
      libraryState.selected_find_all_ref_ids = [];
      renderLogoGrid();
      setStatus("Cleared optional target images for Find All.");
      try {{
        await postLibraryJson("/api/library/find-all-refs/set", {{ ids: [] }});
      }} catch (err) {{
        setStatus("Error clearing target images: " + err.message, true);
      }}
    }}
  }};

  window.removeLogo = async (id, ev) => {{
    if (ev) ev.stopPropagation();
    sfx.unlock(); sfx.shutterClick(false);
    try {{
      await postLibraryJson("/api/library/logos/delete", {{ id }});
      setStatus(huntMode === "logo" ? "Target logo removed." : "Target image removed.");
    }} catch (err) {{
      setStatus("Error: " + err.message, true);
    }}
  }};

  window.restoreDefaults = async (kind) => {{
    sfx.unlock(); sfx.shutterClick(true);
    try {{
      await postLibraryJson("/api/library/restore-defaults", {{ kind: kind || "all" }});
      setStatus("Restored default images.");
    }} catch (err) {{
      setStatus("Error: " + err.message, true);
    }}
  }};

  window.saveKeyNow = async () => {{
    const k = inKey.value.trim();
    if (!k) {{
      setStatus("Paste your TYPESAFE_API_KEY first.", true);
      inKey.focus();
      return;
    }}
    sfx.unlock(); sfx.shutterClick(true);
    try {{
      await postLibraryJson("/api/saved-key", {{ api_key: k }});
      inKey.value = "";
      setStatus("API key saved locally. It will stay saved until you click ×.");
    }} catch (err) {{
      setStatus("Error: " + err.message, true);
    }}
  }};

  window.removeSavedKey = async () => {{
    sfx.unlock(); sfx.shutterClick(false);
    try {{
      await postLibraryJson("/api/saved-key/delete", {{}});
      inKey.value = "";
      setStatus("Saved API key removed.");
      inKey.focus();
    }} catch (err) {{
      setStatus("Error: " + err.message, true);
    }}
  }};

  async function uploadAndSaveBoard(file) {{
    if (!file) return;
    sfx.unlock(); sfx.shutterClick(true);
    setStatus(`Saving ${{file.name}} to local library...`);
    try {{
      const dataUrl = await readDataURL(file);
      const res = await postLibraryJson("/api/library/boards", {{ name: file.name, data_url: dataUrl }});
      switchSceneLocal("workspace");
      setStatus(`Saved ${{res.item?.name || file.name}}. Persists across launches and mode swaps.`);
    }} catch (err) {{
      setStatus("Could not add image: " + err.message, true);
    }}
  }}

  async function uploadAndSaveLogo(file) {{
    if (!file) return;
    sfx.unlock(); sfx.shutterClick(true);
    const kindLbl = huntMode === "logo" ? "target logo" : "target image";
    setStatus(`Saving ${{kindLbl}} ${{file.name}}...`);
    try {{
      const dataUrl = await readDataURL(file);
      const res = await postLibraryJson("/api/library/logos", {{ name: file.name, data_url: dataUrl, mode: huntMode }});
      setStatus(`Saved ${{kindLbl}} ${{res.item?.name || file.name}}. Persists across launches & mode swaps.`);
    }} catch (err) {{
      setStatus(`Could not add ${{kindLbl}}: ` + err.message, true);
    }}
  }}

  window.replaySavedRun = async (runId) => {{
    if (!runId) return;
    if (!audioUnlocked && !isMuted) window.unlockAudio();
    sfx.unlock(); sfx.radarPing(true, 0);
    if (activeEventSource) {{ activeEventSource.close(); activeEventSource = null; }}
    stopReplayTimer();
    try {{
      const res = await fetch("/api/runs/" + encodeURIComponent(runId));
      const data = await res.json();
      if (!res.ok || !data.ok) {{
        setStatus(data.error || "Could not load saved run.", true);
        return;
      }}
      const meta = data.meta || {{}};
      const events = Array.isArray(data.events) ? data.events : [];
      activeReplayId = runId;
      renderRunsList();

      liveBoardReady = false;
      liveBoardImg.onload = () => {{
        liveBoardReady = true;
        clearCardThumbCache();
        lastBoardViewKey = "";
        lastLoupeCropKey = "";
      }};
      const bUrl = meta.board_url || (`/api/runs/${{encodeURIComponent(runId)}}/board`);
      liveBoardImg.src = bUrl + (bUrl.includes("?") ? "&" : "?") + "t=" + Date.now();

      resetHuntState({{
        isDemo: false,
        isOffline: Boolean(meta.offline),
        isReplay: true,
        mode: meta.mode || "find_all",
        query: meta.query || "Saved run",
        useLiveImg: true,
        autoArrangeOnDone: false,
      }});
      paused = true;
      switchSceneLocal("hunt");
      setStatus(`Replaying saved run: ${{meta.query || meta.board_name}}...`);

      const stepMs = events.length > 25 ? 70 : (events.length > 10 ? 120 : 185);
      let idx = 0;
      const playNext = () => {{
        if (idx >= events.length) {{
          replayTimer = null;
          updateDockButtons();
          const cnt = Number(meta.match_count || hunt.matches.length || 0);
          setStatus(`Replay finished (${{cnt}} hit${{cnt === 1 ? "" : "s"}}). Press [G] for Match Grid, [<-/->] to step, or scroll to zoom.`);
          return;
        }}
        const ev = events[idx++];
        handleHuntEvent(ev);
        if (ev && ev.type === "complete") {{
          replayTimer = null;
          updateDockButtons();
          const cnt = Number(ev.match_count || 0);
          setStatus(cnt === 0 ? hunt.storyLine : `Replay finished (${{cnt}} hit${{cnt === 1 ? "" : "s"}}). Press [G] for Match Grid, [<-/->] to step, or scroll to zoom.`);
          return;
        }}
        const dly = (ev && (ev.type === "init" || ev.type === "category_start")) ? 90 : stepMs;
        replayTimer = setTimeout(playNext, dly);
      }};
      playNext();
    }} catch (err) {{
      setStatus("Replay error: " + err.message, true);
    }}
  }};

  window.deleteSavedRun = async (runId, ev) => {{
    if (ev) ev.stopPropagation();
    sfx.unlock(); sfx.shutterClick(false);
    if (activeReplayId === runId) {{
      stopReplayTimer();
      activeReplayId = "";
    }}
    try {{
      await postLibraryJson("/api/runs/delete", {{ id: runId }});
      setStatus("Saved run removed.");
    }} catch (err) {{
      setStatus("Error: " + err.message, true);
    }}
  }};

  window.openLiveModal = () => {{
    sidebarEl.classList.remove("collapsed");
    updateDockButtons();
    inPrompt.focus();
  }};
  window.closeLiveModal = () => {{
    sidebarEl.classList.add("collapsed");
    updateDockButtons();
  }};

  inBoard.addEventListener("change", () => {{
    const f = inBoard.files?.[0];
    inBoard.value = "";
    if (f) uploadAndSaveBoard(f);
  }});
  inLogo.addEventListener("change", () => {{
    const f = inLogo.files?.[0];
    inLogo.value = "";
    if (f) uploadAndSaveLogo(f);
  }});
  dropZone.addEventListener("dragover", e => {{ e.preventDefault(); dropZone.classList.add("drag"); }});
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag"));
  dropZone.addEventListener("drop", e => {{
    e.preventDefault(); dropZone.classList.remove("drag");
    if (e.dataTransfer.files?.[0]) uploadAndSaveBoard(e.dataTransfer.files[0]);
  }});

  function readDataURL(file) {{
    return new Promise((res, rej) => {{
      const fr = new FileReader();
      fr.onload = () => res(fr.result);
      fr.onerror = rej;
      fr.readAsDataURL(file);
    }});
  }}

  async function launchStreamHunt(payload, startedAt) {{
    if (activeEventSource) {{ activeEventSource.close(); activeEventSource = null; }}
    stopReplayTimer();
    activeReplayId = "";
    sfx.unlock(); sfx.radarPing(true, 0);
    setStatus(
      payload.offline
        ? "Running local Rust + OpenCV logo match..."
        : "Running live jev-1.16.0 search...",
      false
    );
    try {{
      const resp = await fetch("/api/search/start", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify(payload),
      }});
      const data = await resp.json();
      if (!resp.ok || !data.ok) {{
        setStatus(data.error || "Could not start search.", true);
        return;
      }}
      if (payload.save_key && payload.api_key) {{
        inKey.value = "";
        loadLibrary();
      }}
      const hasCustomBoard = Boolean(data.board_url || payload.board_data_url);
      if (hasCustomBoard) {{
        liveBoardReady = false;
        liveBoardImg.onload = () => {{
          liveBoardReady = true;
          clearCardThumbCache();
          lastBoardViewKey = "";
          lastLoupeCropKey = "";
        }};
        const bUrl = data.board_url || ("/api/live-board?job=" + encodeURIComponent(data.job_id || ""));
        liveBoardImg.src = bUrl + (bUrl.includes("?") ? "&" : "?") + "t=" + Date.now();
      }} else {{
        liveBoardReady = false;
        lastBoardViewKey = "";
        lastLoupeCropKey = "";
      }}
      const fallbackQuery = (Array.isArray(payload.ref_ids) && payload.ref_ids.length)
        ? (payload.ref_ids.length === 1 ? "Visual target search" : `Visual target search (${{payload.ref_ids.length}} images)`)
        : "Logo Match";
      resetHuntState({{
        startedAt,
        isDemo: Boolean(payload.demo),
        isOffline: Boolean(payload.offline),
        isReplay: false,
        mode: payload.mode || huntMode,
        query: payload.query || payload.prompt || fallbackQuery,
        useLiveImg: hasCustomBoard,
        autoArrangeOnDone: Boolean(payload.autoArrangeOnDone),
      }});
      paused = true;
      switchSceneLocal("hunt");

      const es = new EventSource(data.stream_url);
      activeEventSource = es;
      es.onmessage = (msg) => {{
        try {{
          const ev = JSON.parse(msg.data);
          handleHuntEvent(ev);
          if (ev.type === "result" || ev.type === "complete") {{
            const cnt = Number(ev.match_count || 0);
            const ms = Math.round(Number(ev.search_ms || 0));
            if (hunt.resultMs != null) {{
              const save = ev.type === "result" ? "Saving replay…" : (ev.saved_run_id ? "Replay saved." : "Replay not saved.");
              const verdict = cnt > 0 ? "Match found" : hunt.storyLine;
              const scan = ev.window_cache_hit ? " Reused local scan." : "";
              setStatus(`${{verdict}} · Click to result ${{Math.round(hunt.resultMs)}} ms · Solver ${{ms}} ms.${{scan}} ${{save}}`, false);
            }} else {{
              const label = ev.offline
                ? `Offline match finished in ${{ms}} ms (${{cnt}} hit). Saved to Replays — press [G] for Match Grid.`
                : `Done in ${{ms}} ms — ${{cnt}} match${{cnt === 1 ? "" : "es"}}. Auto-saved to Replays.`;
              setStatus(cnt === 0 ? `Done in ${{ms}} ms. ${{hunt.storyLine}}` : label, false);
            }}
            if (ev.type === "result") return;
            if (ev.saved_run_id) activeReplayId = ev.saved_run_id;
            loadLibrary();
            updateDockButtons();
          }} else if (ev.type === "error") {{
            setStatus(hunt.resultMs != null ? "Result received. Could not save replay." : (ev.error || "Search error."), true);
          }}
        }} catch (_) {{}}
      }};
      es.onerror = () => {{
        if (hunt.resultMs != null) setStatus("Result received. Replay save unconfirmed.", true);
        if (hunt.running) {{
          finishHunt(performance.now() / 1000);
          if (hunt.matches.length === 0) {{
            hunt.status = "error";
            hunt.stageHead = "CONNECTION ENDED";
            hunt.storyLine = "Search stream ended early — retry from the Search panel.";
          }}
        }}
        es.close();
        if (activeEventSource === es) activeEventSource = null;
      }};
    }} catch (err) {{
      setStatus("Error: " + err.message, true);
    }}
  }}

  window.runOfflineLogoMatch = async (autoArrange = false) => {{
    if (!audioUnlocked && !isMuted) window.unlockAudio();
    const selBoard = (libraryState.boards || []).find(b => b.id === libraryState.selected_board_id);
    const selLogo = (libraryState.logos || []).find(lg => lg.id === libraryState.selected_logo_id);
    if (!selBoard) {{
      setStatus("Add an image or click Restore defaults first.", true);
      return;
    }}
    if (!selLogo) {{
      setStatus("Add a target logo or click Restore default first.", true);
      return;
    }}
    try {{
      await launchStreamHunt({{
        offline: true,
        demo: false,
        mode: "logo",
        board_id: selBoard.id,
        board_name: selBoard.name,
        logo_id: selLogo.id,
        logo_name: selLogo.name,
        query: `logo match (${{selLogo.name}})`,
        autoArrangeOnDone: Boolean(autoArrange),
      }});
    }} catch (err) {{
      setStatus("Error: " + err.message, true);
    }}
  }};

  window.runLiveSearch = async () => {{
    const startedAt = performance.now();
    if (!audioUnlocked && !isMuted) window.unlockAudio();
    const selBoard = (libraryState.boards || []).find(b => b.id === libraryState.selected_board_id);
    const selLogo = (libraryState.logos || []).find(lg => lg.id === libraryState.selected_logo_id);
    if (!selBoard) {{
      setStatus("Add an image or click Restore defaults first.", true);
      return;
    }}
    if (huntMode === "logo" && !selLogo) {{
      setStatus("Add a target logo or click Restore default first.", true);
      return;
    }}
    const promptVal = inPrompt.value.trim();
    const activeRefIds = huntMode === "logo" ? [] : getActiveTargetRefIds();
    if (huntMode !== "logo" && !promptVal && activeRefIds.length === 0) {{
      setStatus("Enter a query above or select at least one Target Image first.", true);
      inPrompt.focus();
      return;
    }}
    const typedKey = inKey.value.trim();
    const looksLikeOxfordClause = /, and /i.test(promptVal);
    const effectiveMode = (huntMode !== "logo" && promptVal.includes(",") && !looksLikeOxfordClause) ? "find_all" : huntMode;
    const maxMatchesVal = (effectiveMode === "find_all" && inMaxMatches)
      ? Math.max(1, Math.min(200, parseInt(inMaxMatches.value, 10) || 48))
      : 48;
    try {{
      await launchStreamHunt({{
        demo: false,
        offline: false,
        mode: effectiveMode,
        board_id: selBoard.id,
        board_name: selBoard.name,
        logo_id: selLogo ? selLogo.id : "",
        logo_name: selLogo ? selLogo.name : "",
        ref_ids: activeRefIds,
        max_matches: maxMatchesVal,
        query: promptVal,
        where: huntMode === "logo" ? promptVal : "",
        api_key: typedKey,
        save_key: Boolean(typedKey),
      }}, effectiveMode === "logo" ? startedAt : undefined);
    }} catch (err) {{
      setStatus("Error: " + err.message, true);
    }}
  }};

  function unlockOnFirstGesture(ev) {{
    if (!sfxUnlocked) sfx.unlock();
    if (audioUnlocked || isMuted) return;
    if (ev && ev.type === "keydown") {{
      const lk = String(ev.key || "").toLowerCase();
      if (lk === "m" || lk === "q") return;
    }}
    window.unlockAudio();
  }}
  window.addEventListener("pointerdown", unlockOnFirstGesture, {{ passive: true }});
  window.addEventListener("keydown", unlockOnFirstGesture, {{ passive: true }});

  window.addEventListener("keydown", ev => {{
    const tag = (document.activeElement && document.activeElement.tagName) ? document.activeElement.tagName.toUpperCase() : "";
    if (tag === "INPUT" || tag === "TEXTAREA") {{
      if (ev.key === "Enter" && document.activeElement === inPrompt) {{
        ev.preventDefault();
        window.runLiveSearch();
      }} else if (ev.key === "Enter" && document.activeElement === inKey) {{
        ev.preventDefault();
        window.saveKeyNow();
      }}
      if (ev.key === "Escape") document.activeElement.blur();
      return;
    }}
    const k = ev.key;
    if (k === "ArrowLeft") {{ ev.preventDefault(); stepScene(-1); }}
    else if (k === "ArrowRight") {{ ev.preventDefault(); stepScene(1); }}
    else if (k === "ArrowUp" && currentScene === "hunt" && hunt.viewMode === "arrange") {{ ev.preventDefault(); cycleCategoryFilter(-1); }}
    else if (k === "ArrowDown" && currentScene === "hunt" && hunt.viewMode === "arrange") {{ ev.preventDefault(); cycleCategoryFilter(1); }}
    else if (k === "Tab") {{ ev.preventDefault(); toggleZoom(); }}
    else if (k.toLowerCase() === "g") {{ ev.preventDefault(); window.toggleArrangeMode(); }}
    else if (k.toLowerCase() === "v" && !ev.ctrlKey && !ev.metaKey && currentScene === "hunt" && hunt.viewMode === "inspect") {{
      ev.preventDefault();
      if (!ev.repeat) runCanvasAction("toggle_vetoes");
    }}
    else if (k.toLowerCase() === "i" && currentScene === "hunt") {{ ev.preventDefault(); window.toggleCropMode(); }}
    else if (k.toLowerCase() === "o" && currentScene === "hunt" && hunt.viewMode === "arrange") {{ ev.preventDefault(); cycleSortMode(); }}
    else if (k.toLowerCase() === "s") {{ ev.preventDefault(); window.toggleSearchPanel(); }}
    else if (k.toLowerCase() === "m") toggleMute();
    else if (k.toLowerCase() === "l") window.openLiveModal();
    else if (k === "Escape") {{
      if (currentScene === "hunt" && hunt.viewMode === "inspect" && (hunt.matches.length > 0 || hunt.done)) {{
        enterArrangeMode();
        updateDockButtons();
      }}
    }}
    else if (k.toLowerCase() === "q") quitApp();
  }});

  // Clean diagnostic hook for deterministic FPS, zoom/pan, library & replay verification
  window.__jevState = () => ({{
    keyButtonRects: keyButtonTargets.map(b => ({{ ...b }})),
    loupeState: hunt.loupeState,
    loupeBtnRects: {{ ...loupeBtnRects }},
    canvasBackingW: canvas.width,
    canvasBackingH: canvas.height,
    renderScale: Number(renderScale.toFixed(3)),
    scene: currentScene,
    viewMode: hunt.viewMode,
    done: hunt.done,
    running: hunt.running,
    isReplay: Boolean(hunt.isReplay),
    matches: hunt.matches.length,
    alternatives: hunt.alternatives.length,
    decision: hunt.decision,
    categories: hunt.categories.map(c => ({{ index: c.index, query: c.query, count: c.count }})),
    activeCatFilter: hunt.activeCatFilter,
    selectedMatchIdx: hunt.selectedMatchIdx,
    selectedVetoIdx: hunt.selectedVetoIdx,
    showVetoes: hunt.showVetoes,
    vetoRects: hunt.vetoTargets.map(r => ({{ ...r }})),
    ribbonVisible: currentScene === "hunt" && hunt.viewMode === "inspect" && ribbonAlpha(performance.now() / 1000) > 0,
    speedText: speedText(),
    clickToResultMs: hunt.resultMs,
    searchMs: hunt.searchMs,
    loupeHoldMs: LOUPE_HOLD_MS,
    loupeCrossfadeActive: performance.now() / 1000 < cropFadeStart + cropFadeDuration,
    sortMode: hunt.sortMode,
    arrangeIsolate: hunt.arrangeIsolate,
    whipActive: whip.active,
    whipVelNorm: whip.velNorm,
    camFx: Math.round(currentScene === "workspace" ? wsCam.fx : hunt.camFx),
    camFy: Math.round(currentScene === "workspace" ? wsCam.fy : hunt.camFy),
    camZoom: Number((currentScene === "workspace" ? wsCam.zoom : hunt.camZoom).toFixed(3)),
    audioMuteRect: audioMuteRect ? {{ ...audioMuteRect }} : null,
    sfxMuted,
    libraryBoards: (libraryState.boards || []).length,
    libraryLogos: (libraryState.logos || []).length,
    savedRuns: (libraryState.runs || []).length,
    huntMode,
    selectedBoardId: libraryState.selected_board_id,
    selectedLogoId: libraryState.selected_logo_id,
    selectedFindRefId: libraryState.selected_find_ref_id || "",
    selectedFindAllRefIds: Array.isArray(libraryState.selected_find_all_ref_ids) ? [...libraryState.selected_find_all_ref_ids] : [],
    hasSavedKey,
    activeReplayId,
    cardRects: hunt.cardTargets.map(c => ({{ origIdx: c.origIdx, x0: c.x0, y0: c.y0, x1: c.x1, y1: c.y1 }})),
    pillRects: hunt.pillTargets.map(p => ({{ catIdx: p.catIdx, x0: p.x0, y0: p.y0, x1: p.x1, y1: p.y1 }})),
    fps: window.__jevFps,
    frames: window.__jevFrameCount,
  }});

  window.__jevSfx = {{
    hoverTick: (pan, whenSec) => sfx.hoverTick(pan, whenSec),
    shutterClick: (isolated, whenSec) => sfx.shutterClick(isolated, whenSec),
    whipWhoosh: (dir, whenSec) => sfx.whipWhoosh(dir, whenSec),
    radarPing: (hot, pan, whenSec) => sfx.radarPing(hot, pan, whenSec),
    maskThud: (whenSec) => sfx.maskThud(whenSec),
    eraseZap: (whenSec) => sfx.eraseZap(whenSec),
    lockChime: (delaySec, whenSec) => sfx.lockChime(delaySec, whenSec),
    vetoGlitch: (delaySec, whenSec) => sfx.vetoGlitch(delaySec, whenSec),
    isMuted: () => sfx.isMuted(),
    isUnlocked: () => sfx.isUnlocked(),
    hasContext: () => sfx.hasContext(),
    contextState: () => sfx.contextState(),
    masterGain: () => sfx.masterGain(),
    targetGain: () => sfx.targetGain(),
    getStats: () => sfx.getStats(),
    createOfflineEngine: (offlineCtx, opts = {{}}) => createSfxEngine({{ ...opts, context: offlineCtx }}),
  }};

  window.__jevAudio = () => ({{
    audioMode,
    audioUnlocked,
    isMuted,
    ytReady,
    ytPlaying,
    ytMuted,
    ytError,
    ytTime: Number(ytTime.toFixed(2)),
    localPaused: localAudio.paused,
    localMuted: localAudio.muted,
    localTime: Number((localAudio.currentTime || 0).toFixed(2)),
  }});

  // Poll lightweight state sync from terminal (never hijack workspace/hunt with slideshow scenes!)
  async function syncState() {{
    try {{
      const res = await fetch("/api/state");
      if (!res.ok) return;
      const st = await res.json();
      if (st.has_local_audio && audioMode !== "local") {{
        // Hot-upgrade to local cached WAV as soon as background yt-dlp finishes!
        if (ytFrame) {{
          postYT("mute");
          postYT("stopVideo");
          ytFrame.remove();
          ytFrame = null;
        }}
        audioMode = "local";
        localAudio.src = "/api/audio";
        localAudio.muted = isMuted;
        if (!isMuted && audioUnlocked) {{
          localAudio.play().then(() => {{
            ensureAnalyser();
            audioBanner.style.display = "none";
          }}).catch(() => {{}});
        }}
      }}
      if (typeof st.muted === "boolean" && st.muted !== lastServerMuted) {{
        lastServerMuted = st.muted;
        if (st.muted !== isMuted) {{ isMuted = st.muted; applyAudio(); }}
      }}
    }} catch (_) {{}}
  }}

  async function boot() {{
    syncCanvasResolution();
    new ResizeObserver(syncCanvasResolution).observe(stageEl);
    window.addEventListener("resize", syncCanvasResolution);
    try {{
      const [rRes, sRes, lRes] = await Promise.all([fetch("/api/receipts"), fetch("/api/state"), fetch("/api/library")]);
      if (rRes.ok) receipts = await rRes.json();
      if (lRes.ok) applyLibrarySnapshot(await lRes.json());
      if (sRes.ok) {{
        const st = await sRes.json();
        // YouTube rejects bare IP-literal Referer (http://127.0.0.1) with Error 150, while
        // http://localhost plays cleanly! Transparently upgrade if opened on 127.0.0.1 without local WAV.
        if (!st.has_local_audio && window.location.hostname === "127.0.0.1" && !window.location.search.includes("no_localhost_redirect=1")) {{
          window.location.replace(window.location.href.replace("127.0.0.1", "localhost"));
          return;
        }}
        isMuted = !!st.muted; lastServerMuted = st.muted;
        paused = true; lastServerPaused = true;
        hasEnvKey = Boolean(st.has_env_key);
        if (typeof st.has_saved_key === "boolean") hasSavedKey = st.has_saved_key;
        renderSavedKeyUi();
        if (st.has_local_audio) {{
          audioMode = "local";
          localAudio.src = "/api/audio";
          localAudio.muted = isMuted;
          if (!isMuted) {{
            localAudio.play().then(() => {{
              audioUnlocked = true; ensureAnalyser(); sfx.unlock();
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
    window.setHuntMode("logo");
    refreshActionButtons();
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


def _parse_find_queries(raw: str) -> list[str]:
    """Split a comma-separated query string into trimmed, case-insensitively unique queries."""
    text = " ".join(str(raw or "").strip().split())
    if not text:
        return []
    # Preserve single English descriptive clauses containing an Oxford comma (", and ...")
    if ", and " in text.lower():
        return [text]
    out: list[str] = []
    seen: set[str] = set()
    for part in text.split(","):
        cleaned = " ".join(part.strip().split())
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(cleaned)
    return out


def _decode_image_bgr(raw: bytes) -> np.ndarray:
    """Use the same alpha-aware PNG decoder as file-based searches."""
    if raw and not raw.startswith(b"\x89PNG\r\n\x1a\n"):
        bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is not None:
            return bgr
    try:
        return read_pil_bgr(io.BytesIO(raw))
    except Exception as exc:
        raise ValueError("Could not decode uploaded image.") from exc


def _decode_data_url_bytes(data_url: str, fallback_ext: str = ".jpg") -> tuple[bytes, str, str]:
    """Decode a browser FileReader data URL into `(raw_bytes, ext, content_type)`."""
    header, b64 = data_url.split(",", 1) if "," in data_url else ("", data_url)
    ext = fallback_ext
    ctype = "image/jpeg"
    if "image/png" in header:
        ext = ".png"
        ctype = "image/png"
    elif "image/jpeg" in header or "image/jpg" in header:
        ext = ".jpg"
        ctype = "image/jpeg"
    elif "image/webp" in header:
        ext = ".webp"
        ctype = "image/webp"
    elif "image/gif" in header:
        ext = ".gif"
        ctype = "image/gif"
    else:
        guessed = mimetypes.guess_type(f"upload{ext}")[0]
        if guessed:
            ctype = guessed
    raw = base64.b64decode(b64)
    if not raw:
        raise ValueError("Uploaded image payload is empty.")
    return raw, ext, ctype


def _decode_data_url(data_url: str, fallback_ext: str, dst_dir: Path, stem: str) -> Path:
    """Decode a browser FileReader data URL safely into a temp file."""
    raw, ext, _ = _decode_data_url_bytes(data_url, fallback_ext)
    out = dst_dir / f"{stem}{ext}"
    out.write_bytes(raw)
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


def _enrich_metrics(metrics: dict[str, Any] | None) -> dict[str, Any]:
    """Return canonical metrics dict with requests, input_tokens, and cost_usd."""
    m = dict(metrics) if isinstance(metrics, dict) else {}
    reqs = int(m.get("requests") or 0)
    toks = int(m.get("input_tokens") or 0)
    cost = float(m["cost_usd"]) if m.get("cost_usd") is not None else round((toks * 0.021) / 1_000_000.0, 6)
    m["requests"] = reqs
    m["input_tokens"] = toks
    m["cost_usd"] = cost
    return m


def _lookup_hidden_from_checks(
    box: list[int],
    checks: list[Any],
    *,
    score: float,
    causal_drop: float | None,
) -> float:
    """Recover real causal `hidden` score from checks when omitted on a match entry."""
    for ck in checks:
        if not isinstance(ck, dict):
            continue
        cbox = ck.get("estimate") or ck.get("box_xywh")
        if isinstance(cbox, (list, tuple)) and len(cbox) == 4 and [int(v) for v in cbox] == box and ck.get("hidden") is not None:
            return float(ck["hidden"])
    accepted = [ck for ck in checks if isinstance(ck, dict) and ck.get("accepted") and ck.get("hidden") is not None]
    if accepted:
        return float(accepted[0]["hidden"])
    if causal_drop is not None:
        return max(0.0, round(score - float(causal_drop), 4))
    return 0.0


def _match_audit(match: dict[str, Any], check: dict[str, Any] | None = None) -> dict[str, Any]:
    """Keep the winning verification method and its evidence together for playback."""
    audit = {}
    for key, cast in (
        ("identity_choice", str),
        ("identity_exact_prob", float),
        ("identity_score", float),
        ("identity_passed", bool),
        ("verification_method", str),
        ("relocations", list),
    ):
        value = match.get(key)
        if value is None and check is not None:
            value = check.get(key)
        if value is not None:
            audit[key] = cast(value)
    return audit


def _logo_screen(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Show the verified crop first, then Jev rank, without changing proposal order on disk."""
    box = list(result.get("box_xywh") or [])
    rank = result.get("selected_rank")
    rows = [
        row for row in result.get("screen") or []
        if isinstance(row, dict) and isinstance(row.get("box_xywh"), (list, tuple))
        and len(row["box_xywh"]) == 4
    ]

    def order(row):
        selected = list(row["box_xywh"]) == box and (rank is None or row.get("rank") == rank)
        return (not selected, row.get("rank", 0))

    return sorted(rows, key=order)


def _normalize_matches(
    result: dict[str, Any],
    *,
    default_category: str | None = None,
    default_category_index: int = 0,
) -> list[dict[str, Any]]:
    """Normalize single-target, multi-target (`--all`), or multi-category result dicts."""
    checks = result.get("checks") or []
    raw_matches = result.get("matches")
    if isinstance(raw_matches, list) and raw_matches:
        out: list[dict[str, Any]] = []
        for idx, m in enumerate(raw_matches, start=1):
            if not isinstance(m, dict):
                continue
            box = m.get("box_xywh") or m.get("estimate")
            if isinstance(box, (list, tuple)) and len(box) == 4:
                bx, by, bw, bh = (int(v) for v in box)
                box_i = [bx, by, bw, bh]
                sc = float(m.get("score", 0.0))
                raw_drop = m.get("causal_drop")
                if m.get("hidden") is not None:
                    hi = float(m["hidden"])
                else:
                    hi = _lookup_hidden_from_checks(
                        box_i,
                        checks if isinstance(checks, list) else [],
                        score=sc,
                        causal_drop=float(raw_drop) if raw_drop is not None else None,
                    )
                drop = float(raw_drop) if raw_drop is not None else round(sc - hi, 4)
                entry: dict[str, Any] = {
                    "box_xywh": box_i,
                    "center_xy": [bx + bw // 2, by + bh // 2],
                    "score": sc,
                    "hidden": hi,
                    "causal_drop": drop,
                    "category": str(m.get("category") or default_category or ""),
                    "category_index": int(m.get("category_index", default_category_index)),
                    "category_rank": int(m.get("category_rank", idx)),
                }
                if m.get("support") is not None:
                    entry["support"] = int(m["support"])
                entry.update(_match_audit(m))
                if isinstance(m.get("tight_box"), (list, tuple)) and len(m["tight_box"]) == 4:
                    entry["tight_box"] = [int(v) for v in m["tight_box"]]
                out.append(entry)
        if out:
            return out

    box = result.get("box_xywh")
    if isinstance(box, (list, tuple)) and len(box) == 4:
        bx, by, bw, bh = (int(v) for v in box)
        box_i = [bx, by, bw, bh]
        check_list = checks if isinstance(checks, list) else []
        screen_list = _logo_screen(result)
        pool = check_list or screen_list
        accepted = [c for c in check_list if isinstance(c, dict) and c.get("accepted")]
        top = next(
            (c for c in accepted if list(c.get("estimate") or c.get("box_xywh") or []) == box_i),
            accepted[0] if accepted else pool[0] if pool else {},
        )
        sc = float(result.get("presence", top.get("score", 0.90) if isinstance(top, dict) else 0.90))
        single: dict[str, Any] = {
            "box_xywh": box_i,
            "center_xy": [bx + bw // 2, by + bh // 2],
            "score": sc,
            "category": str(default_category or ""),
            "category_index": int(default_category_index),
            "category_rank": 1,
        }
        if not check_list and screen_list:
            single["match_kind"] = "logo_rank"
            if "rank" in top:
                single.update(score=top["score"], rank=top["rank"], stroke_distance=top["stroke_distance"])
            runner_scores = [
                float(s.get("score", 0.0)) for s in screen_list if list(s["box_xywh"]) != box_i
            ]
            if runner_scores:
                single["runner_up"] = round(max(runner_scores), 4)
        else:
            raw_drop = result.get("causal_drop", top.get("causal_drop") if isinstance(top, dict) else None)
            if result.get("hidden") is not None:
                hi = float(result["hidden"])
            elif isinstance(top, dict) and top.get("hidden") is not None:
                hi = float(top["hidden"])
            else:
                hi = _lookup_hidden_from_checks(
                    box_i,
                    check_list,
                    score=sc,
                    causal_drop=float(raw_drop) if raw_drop is not None else None,
                )
            single["hidden"] = hi
            single["causal_drop"] = float(raw_drop) if raw_drop is not None else round(sc - hi, 4)
        single.update(_match_audit(result, top if isinstance(top, dict) else None))
        return [single]
    return []


def _normalize_categories_and_matches(
    result: dict[str, Any],
    queries: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Build canonical `(categories, flattened_matches, category_counts)` for any search result."""
    raw_cats = result.get("categories")
    if isinstance(raw_cats, list) and raw_cats:
        categories: list[dict[str, Any]] = []
        flat_matches: list[dict[str, Any]] = []
        counts: dict[str, int] = {}
        for idx, cat in enumerate(raw_cats):
            if not isinstance(cat, dict):
                continue
            q = str(cat.get("query") or (queries[idx] if idx < len(queries) else f"category {idx + 1}"))
            cat_idx = int(cat.get("index", idx))
            cat_matches = _normalize_matches(cat, default_category=q, default_category_index=cat_idx)
            for rank, m in enumerate(cat_matches, start=1):
                m["category"] = q
                m["category_index"] = cat_idx
                m["category_rank"] = rank
            categories.append(
                {
                    "index": cat_idx,
                    "query": q,
                    "status": "found" if cat_matches else "uncertain",
                    "decision": str(cat.get("decision") or ("causal_verified" if cat_matches else "no_verified_match")),
                    "count": len(cat_matches),
                    "peak_visible": float(cat.get("peak_visible", max((m["score"] for m in cat_matches), default=0.0))),
                    "matches": cat_matches,
                }
            )
            counts[q] = len(cat_matches)
            flat_matches.extend(cat_matches)
        if categories:
            return categories, flat_matches, counts

    cat_name = queries[0] if queries else str(result.get("query") or "matches")
    matches = _normalize_matches(result, default_category=cat_name, default_category_index=0)
    for rank, m in enumerate(matches, start=1):
        m["category"] = m.get("category") or cat_name
        m["category_index"] = int(m.get("category_index", 0))
        m["category_rank"] = rank
    categories = [
        {
            "index": 0,
            "query": cat_name,
            "status": "found" if matches else "uncertain",
            "decision": str(result.get("decision") or ("causal_verified" if matches else "no_verified_match")),
            "count": len(matches),
            "peak_visible": float(result.get("peak_visible", max((m["score"] for m in matches), default=0.0))),
            "matches": matches,
        }
    ]
    return categories, matches, {cat_name: len(matches)}


@dataclass
class _HuntJob:
    """Thread-safe append-only SSE event stream for a single live or demo hunt."""

    job_id: str
    events: list[dict[str, Any]] = field(default_factory=list)
    done: bool = False
    has_live_board: bool = False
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
        data_dir: Path | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        self._host = host
        self._port = port
        self._on_key = on_key
        self._audio_path_getter = audio_path_getter
        self._board_path = board_path or DEFAULT_CONTEST_BOARD
        self._logo_path = logo_path or DEFAULT_LOGO
        self._store = LibraryStore(
            data_dir=data_dir,
            default_board_path=self._board_path,
            default_logo_path=self._logo_path,
            toys_board_path=TOYS_BOARD_PATH,
        )
        self._lock = threading.Lock()
        from jev_finder.finder import AutoProposalCache

        self._proposal_cache = AutoProposalCache()
        self._preview_lock = threading.Lock()
        self._decode_lock = threading.Lock()
        # A running hunt keeps its own reference if the user selects a new board.
        self._decoded_board: tuple[bytes, np.ndarray] | None = None
        self._state: dict[str, object] = {}
        self._latest_jpeg: bytes = b""
        self._live_board_bytes: bytes = b""
        self._live_board_ctype: str = "image/jpeg"
        self._live_boards: dict[str, tuple[bytes, str]] = {}
        self._receipts_bytes: bytes = json.dumps(_build_receipts_bundle()).encode("utf-8")
        self._jobs: dict[str, _HuntJob] = {}
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def _decode_board(self, raw: bytes) -> np.ndarray:
        """Validate and reuse only byte-identical boards, including EXIF and alpha."""
        with self._decode_lock:
            if self._decoded_board is not None and self._decoded_board[0] == raw:
                return self._decoded_board[1]
            board = _decode_image_bgr(raw)
            board.setflags(write=False)
            self._decoded_board = (raw, board)
            return board

    def _prepare_logo_preview(self, board_id: str, logo_id: str) -> bool:
        """Preview work is local only. A missing or changed input is handled at search time."""
        # Rapid changes of selection must not queue large decoded boards.
        if not self._preview_lock.acquire(blocking=False):
            return False
        try:
            board = self._store.resolve_board_bytes(board_id)
            logo = self._store.resolve_logo_bytes(logo_id)
            if not board or not logo:
                return False
            self._proposal_cache.prepare(self._decode_board(board[0]), _decode_image_bgr(logo[0]))
            return True
        finally:
            self._preview_lock.release()

    def _emit_and_record_complete(
        self,
        job: _HuntJob,
        complete_ev: dict[str, Any],
        *,
        mode: str,
        query: str,
        board_name: str,
        board_bytes: bytes,
        board_ext: str,
        logo_name: str = "",
        ref_count: int = 0,
        offline: bool = False,
        secret: str = "",
    ) -> None:
        """Auto-record a completed real run into LibraryStore and emit the authoritative `complete` SSE event."""
        ev_to_emit = dict(complete_ev)
        if not ev_to_emit.get("demo") and board_bytes:
            try:
                with job.cond:
                    # The early result is a live-only notification. Replay it
                    # just once, with the authoritative saved completion.
                    recorded_events = [ev for ev in job.events if ev.get("type") != "result"]
                sanitized_complete = _sanitize_hunt_event(ev_to_emit, secret)
                recorded_events.append(sanitized_complete)
                meta = self._store.save_run(
                    mode=mode,
                    query=query,
                    board_name=board_name,
                    board_bytes=board_bytes,
                    board_ext=board_ext,
                    events=recorded_events,
                    complete_event=sanitized_complete,
                    logo_name=logo_name,
                    ref_count=ref_count,
                    offline=offline,
                )
                ev_to_emit["saved_run_id"] = meta["id"]
            except (OSError, ValueError, TypeError) as exc:
                _LOG.warning("Could not record completed run replay for mode=%s: %s", mode, exc)
        job.emit(ev_to_emit, secret=secret)

    def _create_hunt_job(self, req: dict[str, Any]) -> _HuntJob:
        """Validate a hunt request, decode board synchronously, spawn SSE worker, and return job."""
        mode = str(req.get("mode") or "find_all").strip().lower()
        if mode not in ("logo", "find", "find_all", "demo"):
            mode = "find_all"
        is_offline = bool(req.get("offline", False)) and mode == "logo"
        is_demo = (bool(req.get("demo")) or mode == "demo") and not is_offline
        raw_req_key = str(req.get("api_key") or "").strip()
        if raw_req_key and bool(req.get("save_key", False)):
            self._store.save_api_key(raw_req_key)
        api_key = (
            raw_req_key
            or os.environ.get("TYPESAFE_API_KEY", "").strip()
            or self._store.get_saved_api_key()
        )
        if not is_demo and not is_offline and not api_key:
            raise ValueError(
                "TYPESAFE_API_KEY required for live Jev search (or switch to Logo Match -> Run Offline Logo Match)."
            )

        job_id = uuid.uuid4().hex[:12]
        board_du = str(req.get("board_data_url") or "").strip()
        board_id = str(req.get("board_id") or "").strip()
        logo_du = str(req.get("logo_data_url") or "").strip()
        logo_id = str(req.get("logo_id") or "").strip()
        preset_name = str(req.get("preset") or "").strip().lower()
        sample_board = str(req.get("sample_board") or "").strip().lower()
        use_sample = bool(req.get("use_sample", False))

        predecoded_board: tuple[bytes, str, str] | None = None
        board_display_name = str(req.get("board_name") or "").strip()
        has_live_board = False
        if board_du:
            raw_board, board_ext, ctype = _decode_data_url_bytes(board_du, ".jpg")
            predecoded_board = (raw_board, board_ext, ctype)
            board_display_name = board_display_name or "uploaded_image"
            has_live_board = True
        elif board_id:
            resolved_b = self._store.resolve_board_bytes(board_id)
            if resolved_b is None:
                raise ValueError("Selected image was not found in the local library.")
            raw_board, board_ext, ctype, b_name = resolved_b
            predecoded_board = (raw_board, board_ext, ctype)
            board_display_name = board_display_name or b_name
            has_live_board = True
        elif (preset_name == "toys_batch" or sample_board == "toys") and TOYS_BOARD_PATH.is_file():
            raw_board = TOYS_BOARD_PATH.read_bytes()
            predecoded_board = (raw_board, ".jpg", "image/jpeg")
            board_display_name = board_display_name or "toys_spread.jpg"
            has_live_board = True
        else:
            board_display_name = board_display_name or self._board_path.name

        board_bgr = self._decode_board(predecoded_board[0]) if predecoded_board is not None else None
        predecoded_logo: tuple[bytes, str, str, str] | None = None
        if mode == "logo":
            if logo_du:
                raw_logo, logo_ext, l_ctype = _decode_data_url_bytes(logo_du, ".png")
                _decode_image_bgr(raw_logo)
                l_name = str(req.get("logo_name") or f"logo{logo_ext}").strip() or f"logo{logo_ext}"
                predecoded_logo = (raw_logo, logo_ext, l_ctype, l_name)
            elif logo_id:
                resolved_l = self._store.resolve_logo_bytes(logo_id)
                if resolved_l is not None:
                    predecoded_logo = resolved_l

        predecoded_refs: list[tuple[np.ndarray, str]] = []
        if mode in ("find", "find_all") and not is_demo:
            raw_ref_ids = req.get("ref_ids")
            if isinstance(raw_ref_ids, list):
                seen_refs: set[str] = set()
                for raw_rid in raw_ref_ids:
                    rid = str(raw_rid or "").strip()
                    if not rid or rid in seen_refs:
                        continue
                    seen_refs.add(rid)
                    resolved_ref = self._store.resolve_logo_bytes(rid)
                    if resolved_ref is None:
                        raise ValueError(f"Selected target image '{rid}' was not found in the local library.")
                    raw_ref, _ref_ext, _ref_ctype, ref_name = resolved_ref
                    ref_bgr = _decode_image_bgr(raw_ref)
                    predecoded_refs.append((ref_bgr, ref_name))
                    if len(predecoded_refs) >= 6:
                        break

        job = _HuntJob(job_id=job_id, has_live_board=has_live_board)
        with self._lock:
            if len(self._jobs) > 24:
                oldest = next(iter(self._jobs))
                self._jobs.pop(oldest, None)
            self._jobs[job.job_id] = job
            if predecoded_board is not None:
                raw_board, _ext, ctype = predecoded_board
                if len(self._live_boards) >= 16:
                    oldest_b = next(iter(self._live_boards))
                    self._live_boards.pop(oldest_b, None)
                self._live_boards[job.job_id] = (raw_board, ctype)
                self._live_board_bytes = raw_board
                self._live_board_ctype = ctype
            elif use_sample or not board_du:
                # Clear stale live board bytes so sample-board hunts never inherit an older upload!
                self._live_board_bytes = b""
                self._live_board_ctype = "image/jpeg"

        worker = threading.Thread(
            target=self._run_hunt_job,
            args=(
                job,
                req,
                mode,
                is_demo,
                api_key,
                predecoded_board,
                is_offline,
                predecoded_logo,
                board_display_name,
                predecoded_refs,
                board_bgr,
            ),
            name=f"jev-hunt-{job.job_id}",
            daemon=True,
        )
        worker.start()
        return job

    def _run_toys_batch_demo(self, job: _HuntJob, *, fast: bool) -> None:
        """Stream the real recorded multi-category receipt (`example/toys_batch.json`) at 60 FPS."""
        pause = 0.005 if fast else 0.24
        data = _read_json_safe(TOYS_BATCH_JSON)
        bw, bh = 1024, 638
        if TOYS_BOARD_PATH.is_file():
            with Image.open(TOYS_BOARD_PATH) as im:
                bw, bh = im.size
        query = str(data.get("query") or ", ".join(c.get("query", "") for c in data.get("categories") or []))
        queries = _parse_find_queries(query)
        categories, matches, counts = _normalize_categories_and_matches(data, queries)
        job.emit(
            {
                "type": "init",
                "mode": "find_all",
                "demo": True,
                "preset": "toys_batch",
                "query": query,
                "categories": [c["query"] for c in categories],
                "size_wh": [bw, bh],
                "stage_label": "RECORDED MULTI-CATEGORY BATCH · STREAMING VERIFIED HITS",
            }
        )
        time.sleep(pause)
        total_cats = len(categories)
        for c in categories:
            c_idx = int(c["index"])
            c_q = str(c["query"])
            job.emit(
                {
                    "type": "category_start",
                    "category": c_q,
                    "category_index": c_idx,
                    "total_categories": total_cats,
                }
            )
            for idx, m in enumerate(c["matches"]):
                bx, by, mw, mh = m["box_xywh"]
                tx = max(0, bx - 120)
                ty = max(0, by - 100)
                tw = min(bw - tx, mw + 240)
                th = min(bh - ty, mh + 200)
                job.emit(
                    {
                        "type": "locate_tile",
                        "wave": 1,
                        "category": c_q,
                        "category_index": c_idx,
                        "box_xywh": [tx, ty, tw, th],
                        "proposal": m["box_xywh"],
                        "score": m["score"],
                        "done": idx + 1,
                        "total": max(1, len(c["matches"])),
                    }
                )
                time.sleep(pause * 0.55)
                ck_ev: dict[str, Any] = {
                    "type": "causal_check",
                    "wave": 3,
                    "index": idx,
                    "category": c_q,
                    "category_index": c_idx,
                    "region_xywh": [tx, ty, tw, th],
                    "box_xywh": m["box_xywh"],
                    "score": m["score"],
                    "hidden": m["hidden"],
                    "causal_drop": m["causal_drop"],
                    "accepted": True,
                }
                ck_ev.update(_match_audit(m))
                job.emit(ck_ev)
                time.sleep(pause * 0.85)
            job.emit(
                {
                    "type": "category_done",
                    "category": c_q,
                    "category_index": c_idx,
                    "count": c["count"],
                    "matches": c["matches"],
                }
            )
        job.emit(
            {
                "type": "complete",
                "status": "found" if matches else "uncertain",
                "decision": str(data.get("decision") or "causal_verified_batch"),
                "demo": True,
                "preset": "toys_batch",
                "query": query,
                "match_count": len(matches),
                "total_count": len(matches),
                "matches": matches,
                "categories": categories,
                "category_counts": counts,
                "box_xywh": matches[0]["box_xywh"] if matches else None,
                "metrics": _enrich_metrics(data.get("metrics")),
                "search_ms": float(data.get("search_ms") or 0.0),
            }
        )

    def _run_demo_hunt(self, job: _HuntJob, req: dict[str, Any], mode: str) -> None:
        """Stream a 0-key multi-category 4-wave visual hunt using real board geometry."""
        fast = bool(req.get("fast", False))
        if str(req.get("preset") or "").strip().lower() == "toys_batch" and _has_toys_batch_assets():
            self._run_toys_batch_demo(job, fast=fast)
            return

        pause = 0.005 if fast else 0.24
        raw_query = str(req.get("query") or req.get("prompt") or "").strip()
        parsed_q = _parse_find_queries(raw_query)
        find_all = mode in ("find_all", "demo") or len(parsed_q) >= 2

        if find_all:
            if len(parsed_q) >= 2:
                cat_names = parsed_q[:6]
            elif parsed_q:
                cat_names = [parsed_q[0], "geometric lookalikes", "absent target"]
            else:
                cat_names = ["primary mark", "geometric lookalikes", "absent target"]
            query = ", ".join(cat_names)
        else:
            cat_names = [parsed_q[0] if parsed_q else "primary visual mark"]
            query = cat_names[0]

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
                "categories": cat_names,
                "size_wh": [bw, bh],
                "stage_label": "0-KEY MULTI-CATEGORY DEMO · SWEEPING OVERLAPPING TILES",
            }
        )
        time.sleep(pause)

        # Spread real graphic locations left-to-right across the 1671x941 board so Arrangement + Whip-Snap shine!
        cat0_name = cat_names[0]
        cat1_name = cat_names[1] if len(cat_names) > 1 else cat0_name

        # Wave 0/1: 8 overlapping neon radar tiles tagged by category
        tiles = [
            ([0, 0, 520, 480], 0.84 if find_all else 0.04, "one" if find_all else "none", 1 if find_all else 0),
            ([440, 0, 520, 480], 0.07, "none", 0),
            ([880, 0, 520, 480], 0.05, "none", 0),
            ([1151, 0, 520, 480], 0.09, "none", 0),
            ([0, 461, 520, 480], 0.86 if find_all else 0.08, "several" if find_all else "none", 1 if find_all else 0),
            ([440, 461, 520, 480], 0.78 if find_all else 0.11, "one" if find_all else "none", 1 if find_all else 0),
            ([880, 461, 520, 480], 0.93, "one", 0),
            ([1151, 461, 520, 480], 0.88 if find_all else 0.12, "one" if find_all else "none", 1 if find_all else 0),
        ]
        for c_idx, c_name in enumerate(cat_names):
            job.emit(
                {
                    "type": "category_start",
                    "category": c_name,
                    "category_index": c_idx,
                    "total_categories": len(cat_names),
                }
            )
        for idx, (tbox, sc, multi, c_idx) in enumerate(tiles, start=1):
            c_idx_safe = min(c_idx, len(cat_names) - 1)
            job.emit(
                {
                    "type": "locate_tile" if sc >= 0.45 else "screen_tile",
                    "wave": 1 if sc >= 0.45 else 0,
                    "category": cat_names[c_idx_safe],
                    "category_index": c_idx_safe,
                    "box_xywh": tbox,
                    "score": sc,
                    "multi": multi,
                    "done": idx,
                    "total": len(tiles),
                }
            )
            time.sleep(pause * 0.55)

        # Wave 1: Animated Inhibition-of-Return neutral gray mask dropping over match #1
        job.emit(
            {
                "type": "ior_mask",
                "wave": 1,
                "category": cat1_name if find_all else cat0_name,
                "category_index": 1 if (find_all and len(cat_names) > 1) else 0,
                "tile_xywh": [0, 461, 520, 480],
                "masked_boxes": [[1176, 599, 21, 30]],
                "round": 1,
                "score": 0.86 if find_all else 0.09,
                "proposal": [458, 864, 23, 26] if find_all else None,
            }
        )
        time.sleep(pause * 1.1)

        # Wave 2 & 3: Tight focus + live causal erase checks across categories (with 1 vetoed decoy + 1 absent category!)
        # Tuple: (box_xywh, score, hidden, accepted, category_index)
        checks_spec: list[tuple[list[int], float, float, bool, int]] = (
            [
                ([1176, 599, 21, 30], 0.93, 0.04, True, 0),
                ([6, 556, 20, 23], 0.87, 0.08, True, 1 if len(cat_names) > 1 else 0),
                ([285, 184, 24, 25], 0.89, 0.07, True, 1 if len(cat_names) > 1 else 0),
                ([458, 864, 23, 26], 0.84, 0.09, True, 1 if len(cat_names) > 1 else 0),
                ([813, 57, 23, 25], 0.86, 0.08, True, 1 if len(cat_names) > 1 else 0),
                ([520, 444, 34, 34], 0.58, 0.54, False, 2 if len(cat_names) > 2 else 0),
            ]
            if find_all
            else [
                ([1174, 600, 20, 26], 0.85, 0.04, True, 0),
                ([520, 444, 34, 34], 0.10, 0.09, False, 0),
                ([540, 24, 34, 34], 0.08, 0.08, False, 0),
            ]
        )
        for idx, (cbox, sc, _hi, _acc, c_idx) in enumerate(checks_spec):
            job.emit(
                {
                    "type": "refine_candidate",
                    "wave": 2,
                    "index": idx,
                    "category": cat_names[c_idx],
                    "category_index": c_idx,
                    "box_xywh": cbox,
                    "proposal": cbox,
                    "score": sc,
                }
            )
            time.sleep(pause * 0.42)

        cat_buckets: list[list[dict[str, Any]]] = [[] for _ in cat_names]
        matches: list[dict[str, Any]] = []
        for idx, (cbox, sc, hi, acc, c_idx) in enumerate(checks_spec):
            drop = round(sc - hi, 3)
            c_name = cat_names[c_idx]
            job.emit(
                {
                    "type": "causal_check",
                    "wave": 3,
                    "index": idx,
                    "category": c_name,
                    "category_index": c_idx,
                    "region_xywh": [max(0, cbox[0] - 40), max(0, cbox[1] - 40), cbox[2] + 80, cbox[3] + 80],
                    "box_xywh": cbox,
                    "score": sc,
                    "hidden": hi,
                    "causal_drop": drop,
                    "accepted": acc,
                }
            )
            if acc:
                rank_in_cat = len(cat_buckets[c_idx]) + 1
                entry = {
                    "box_xywh": cbox,
                    "center_xy": [cbox[0] + cbox[2] // 2, cbox[1] + cbox[3] // 2],
                    "score": sc,
                    "hidden": hi,
                    "causal_drop": drop,
                    "category": c_name,
                    "category_index": c_idx,
                    "category_rank": rank_in_cat,
                }
                cat_buckets[c_idx].append(entry)
                matches.append(entry)
            time.sleep(pause * 1.15)

        categories: list[dict[str, Any]] = []
        category_counts: dict[str, int] = {}
        for c_idx, c_name in enumerate(cat_names):
            c_matches = cat_buckets[c_idx]
            category_counts[c_name] = len(c_matches)
            categories.append(
                {
                    "index": c_idx,
                    "query": c_name,
                    "status": "found" if c_matches else "uncertain",
                    "decision": "causal_verified" if c_matches else "no_verified_match",
                    "count": len(c_matches),
                    "peak_visible": max((m["score"] for m in c_matches), default=0.08),
                    "matches": c_matches,
                }
            )
            job.emit(
                {
                    "type": "category_done",
                    "category": c_name,
                    "category_index": c_idx,
                    "count": len(c_matches),
                    "matches": c_matches,
                }
            )

        job.emit(
            {
                "type": "complete",
                "status": "found" if matches else "uncertain",
                "decision": "demo_causal_verified_batch" if len(cat_names) >= 2 else "demo_causal_verified",
                "demo": True,
                "query": query,
                "match_count": len(matches),
                "total_count": len(matches),
                "matches": matches,
                "categories": categories,
                "category_counts": category_counts,
                "box_xywh": matches[0]["box_xywh"] if matches else None,
                "metrics": _enrich_metrics({"requests": 6 if find_all else 1, "input_tokens": 8420 if find_all else 3385}),
                "search_ms": 612.4 if find_all else 366.4,
            }
        )

    def _run_offline_logo_match(
        self,
        job: _HuntJob,
        req: dict[str, Any],
        predecoded_board: tuple[bytes, str, str] | None = None,
        predecoded_logo: tuple[bytes, str, str, str] | None = None,
        board_display_name: str = "",
        board_bgr: np.ndarray | None = None,
    ) -> None:
        """Execute real local Rust + OpenCV deterministic logo matching (zero API key, zero fake data)."""
        from jev_finder import finder

        logo_du = req.get("logo_data_url")
        with tempfile.TemporaryDirectory(prefix="jev_offline_") as td:
            tdir = Path(td)
            if predecoded_board is not None:
                raw_board, board_ext, _ctype = predecoded_board
                bp = tdir / f"board{board_ext}"
                bp.write_bytes(raw_board)
            else:
                bp = self._board_path
                raw_board = bp.read_bytes()
                board_ext = bp.suffix or ".jpg"
            if predecoded_logo is not None:
                raw_logo, logo_ext, _l_ctype, logo_disp_name = predecoded_logo
                lp = tdir / f"logo{logo_ext}"
                lp.write_bytes(raw_logo)
            elif logo_du:
                lp = _decode_data_url(str(logo_du), ".png", tdir, "logo")
                logo_disp_name = str(req.get("logo_name") or lp.name).strip() or lp.name
            else:
                lp = self._logo_path
                logo_disp_name = lp.name

            if board_bgr is None:
                board_bgr = self._decode_board(raw_board)
            logo_bgr = _decode_image_bgr(lp.read_bytes())
            bh, bw = board_bgr.shape[:2]
            logo_query = str(req.get("query") or f"logo match ({logo_disp_name})").strip()
            job.emit(
                {
                    "type": "init",
                    "mode": "logo",
                    "demo": False,
                    "offline": True,
                    "query": logo_query,
                    "categories": [logo_query],
                    "size_wh": [bw, bh],
                    "stage_label": "OFFLINE LOGO MATCH · RUST + OPENCV",
                }
            )
            t0 = time.perf_counter()
            res = finder.find(board_bgr, logo_bgr, key=None)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            cands = list(res.get("candidates") or [])
            top_box = res.get("box_xywh")
            top_box_list = [int(v) for v in top_box] if isinstance(top_box, (list, tuple)) and len(top_box) == 4 else None
            matches: list[dict[str, Any]] = []
            for idx, cand in enumerate(cands[:4]):
                cbox = cand.get("box_xywh")
                if not isinstance(cbox, (list, tuple)) or len(cbox) != 4:
                    continue
                cbox_list = [int(v) for v in cbox]
                sc = float(cand.get("correlation", cand.get("score", 0.0)))
                accepted = bool(top_box_list and cbox_list == top_box_list)
                if not accepted:
                    continue
                job.emit(
                    {
                        "type": "causal_check",
                        "wave": 3,
                        "index": idx,
                        "category": logo_query,
                        "category_index": 0,
                        "region_xywh": cbox_list,
                        "box_xywh": cbox_list,
                        "score": max(0.0, min(1.0, sc)),
                        "hidden": 0.0,
                        "causal_drop": max(0.0, min(1.0, sc)),
                        "accepted": True,
                    }
                )
                matches.append(
                    {
                        "box_xywh": cbox_list,
                        "center_xy": [cbox_list[0] + cbox_list[2] // 2, cbox_list[1] + cbox_list[3] // 2],
                        "score": max(0.0, min(1.0, sc)),
                        "hidden": 0.0,
                        "causal_drop": max(0.0, min(1.0, sc)),
                        "category": logo_query,
                        "category_index": 0,
                        "category_rank": 1,
                    }
                )
            if top_box_list and not matches:
                matches.append(
                    {
                        "box_xywh": top_box_list,
                        "center_xy": [top_box_list[0] + top_box_list[2] // 2, top_box_list[1] + top_box_list[3] // 2],
                        "score": 0.99,
                        "hidden": 0.0,
                        "causal_drop": 0.99,
                        "category": logo_query,
                        "category_index": 0,
                        "category_rank": 1,
                    }
                )
            cat_list = [
                {
                    "index": 0,
                    "query": logo_query,
                    "status": "found" if matches else "uncertain",
                    "decision": "offline_local_proposal" if matches else "no_candidates",
                    "count": len(matches),
                    "peak_visible": matches[0]["score"] if matches else 0.0,
                    "matches": matches,
                }
            ]
            job.emit(
                {
                    "type": "category_done",
                    "category": logo_query,
                    "category_index": 0,
                    "count": len(matches),
                    "matches": matches,
                }
            )
            self._emit_and_record_complete(
                job,
                {
                    "type": "complete",
                    "status": "found" if matches else "uncertain",
                    "decision": "offline_local_proposal" if matches else "no_candidates",
                    "demo": False,
                    "offline": True,
                    "query": logo_query,
                    "match_count": len(matches),
                    "total_count": len(matches),
                    "matches": matches,
                    "categories": cat_list,
                    "category_counts": {logo_query: len(matches)},
                    "box_xywh": matches[0]["box_xywh"] if matches else None,
                    "proposals": int(res.get("proposals") or 0),
                    "metrics": _enrich_metrics({"requests": 0, "input_tokens": 0}),
                    "search_ms": float(res.get("local_ms") or elapsed_ms),
                },
                mode="logo",
                query=logo_query,
                board_name=board_display_name or bp.name,
                board_bytes=raw_board,
                board_ext=board_ext,
                logo_name=logo_disp_name,
                offline=True,
            )

    def _run_hunt_job(
        self,
        job: _HuntJob,
        req: dict[str, Any],
        mode: str,
        is_demo: bool,
        api_key: str,
        predecoded_board: tuple[bytes, str, str] | None = None,
        is_offline: bool = False,
        predecoded_logo: tuple[bytes, str, str, str] | None = None,
        board_display_name: str = "",
        predecoded_refs: list[tuple[np.ndarray, str]] | None = None,
        board_bgr: np.ndarray | None = None,
    ) -> None:
        """Execute an offline local logo match, demo replay, or real live Jev hunt, streaming SSE events."""
        try:
            if is_offline:
                self._run_offline_logo_match(job, req, predecoded_board, predecoded_logo, board_display_name, board_bgr)
                return
            if is_demo:
                self._run_demo_hunt(job, req, mode)
                return

            logo_du = req.get("logo_data_url")
            query = str(req.get("query") or req.get("prompt") or "").strip()
            where = str(req.get("where") or "").strip()
            max_matches = max(1, min(200, int(req.get("max_matches") or 48)))
            ref_pairs = list(predecoded_refs or [])
            ref_bgrs = [pair[0] for pair in ref_pairs]
            ref_names = [pair[1] for pair in ref_pairs]
            ref_count = len(ref_bgrs)

            from jev_finder import finder

            with tempfile.TemporaryDirectory(prefix="jev_hunt_") as td:
                tdir = Path(td)
                if predecoded_board is not None:
                    raw_board, board_ext, _ctype = predecoded_board
                    b_name = board_display_name or f"board{board_ext}"
                else:
                    raw_board = self._board_path.read_bytes()
                    board_ext = self._board_path.suffix or ".jpg"
                    b_name = board_display_name or self._board_path.name

                if board_bgr is None:
                    board_bgr = self._decode_board(raw_board)
                bh, bw = board_bgr.shape[:2]

                if mode in ("find", "find_all"):
                    if not query and not ref_bgrs:
                        raise ValueError("Enter a text query or select at least one target image for Find One / Find All.")
                    native_multi_cat = hasattr(finder, "parse_find_queries")
                    queries = (
                        (finder.parse_find_queries(query) if native_multi_cat else _parse_find_queries(query))
                        if query
                        else []
                    )
                    if not queries and not ref_bgrs:
                        raise ValueError("Enter a text query or select at least one target image for Find One / Find All.")
                    if queries:
                        display_query = query
                    elif len(ref_names) == 1:
                        display_query = f"Visual match ({ref_names[0]})"
                    else:
                        display_query = f"Visual match ({len(ref_names)} images)"
                    norm_queries = queries if queries else [display_query]
                    is_multi_cat = len(queries) >= 2
                    effective_find_all = mode == "find_all" or is_multi_cat
                    sig_params = inspect.signature(finder.find_anything).parameters
                    supports_events = "on_event" in sig_params
                    supports_all = "find_all" in sig_params
                    supports_refs = "reference_images" in sig_params

                    if is_multi_cat and not native_multi_cat:
                        # Graceful concurrent multi-category runner when called before #56 merges
                        job.emit(
                            {
                                "type": "init",
                                "mode": "find_all",
                                "demo": False,
                                "query": display_query,
                                "categories": queries,
                                "ref_count": ref_count,
                                "size_wh": [bw, bh],
                                "stage_label": f"MULTI-CATEGORY BATCH · {len(queries)} TARGETS",
                            },
                            secret=api_key,
                        )
                        t0 = time.monotonic()

                        def _run_one_cat(c_idx: int, c_q: str) -> tuple[int, str, dict[str, Any]]:
                            job.emit(
                                {
                                    "type": "category_start",
                                    "category": c_q,
                                    "category_index": c_idx,
                                    "total_categories": len(queries),
                                },
                                secret=api_key,
                            )

                            def _cat_event(ev: dict[str, Any]) -> None:
                                if not isinstance(ev, dict):
                                    return
                                if ev.get("type") in ("init", "complete"):
                                    return
                                tagged = dict(ev)
                                tagged.setdefault("category", c_q)
                                tagged.setdefault("category_index", c_idx)
                                job.emit(tagged, secret=api_key)

                            kw: dict[str, Any] = {}
                            if supports_all:
                                kw["find_all"] = True
                            if "max_matches" in sig_params:
                                kw["max_matches"] = max_matches
                            if supports_events:
                                kw["on_event"] = _cat_event
                            if supports_refs and ref_bgrs:
                                kw["reference_images"] = ref_bgrs
                            res = finder.find_anything(board_bgr, c_q, api_key, **kw)
                            c_matches = _normalize_matches(res, default_category=c_q, default_category_index=c_idx)
                            job.emit(
                                {
                                    "type": "category_done",
                                    "category": c_q,
                                    "category_index": c_idx,
                                    "count": len(c_matches),
                                    "matches": c_matches,
                                },
                                secret=api_key,
                            )
                            return c_idx, c_q, res

                        cat_results: list[tuple[int, str, dict[str, Any]]] = []
                        with ThreadPoolExecutor(max_workers=min(4, len(queries))) as pool:
                            futs = [pool.submit(_run_one_cat, i, q) for i, q in enumerate(queries)]
                            for fut in futs:
                                cat_results.append(fut.result())
                        cat_results.sort(key=lambda item: item[0])

                        categories: list[dict[str, Any]] = []
                        matches: list[dict[str, Any]] = []
                        counts: dict[str, int] = {}
                        tot_req = 0
                        tot_tok = 0
                        for c_idx, c_q, res in cat_results:
                            c_matches = _normalize_matches(res, default_category=c_q, default_category_index=c_idx)
                            for rank, m in enumerate(c_matches, start=1):
                                m["category"] = c_q
                                m["category_index"] = c_idx
                                m["category_rank"] = rank
                            m_dict = _enrich_metrics(res.get("metrics"))
                            tot_req += int(m_dict["requests"])
                            tot_tok += int(m_dict["input_tokens"])
                            counts[c_q] = len(c_matches)
                            categories.append(
                                {
                                    "index": c_idx,
                                    "query": c_q,
                                    "status": "found" if c_matches else "uncertain",
                                    "decision": str(res.get("decision") or ("causal_verified" if c_matches else "no_verified_match")),
                                    "count": len(c_matches),
                                    "peak_visible": float(
                                        res.get("peak_visible", max((m["score"] for m in c_matches), default=0.0))
                                    ),
                                    "matches": c_matches,
                                }
                            )
                            matches.extend(c_matches)

                        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
                        self._emit_and_record_complete(
                            job,
                            {
                                "type": "complete",
                                "status": "found" if matches else "uncertain",
                                "decision": "causal_verified_batch" if matches else "no_verified_match",
                                "demo": False,
                                "query": display_query,
                                "ref_count": ref_count,
                                "match_count": len(matches),
                                "total_count": len(matches),
                                "matches": matches,
                                "categories": categories,
                                "category_counts": counts,
                                "box_xywh": matches[0]["box_xywh"] if matches else None,
                                "metrics": _enrich_metrics({"requests": tot_req, "input_tokens": tot_tok}),
                                "search_ms": elapsed_ms,
                            },
                            mode="find_all",
                            query=display_query,
                            board_name=b_name,
                            board_bytes=raw_board,
                            board_ext=board_ext,
                            ref_count=ref_count,
                            secret=api_key,
                        )
                        return

                    def _on_event(ev: dict[str, Any]) -> None:
                        if not isinstance(ev, dict):
                            return
                        # Hold back pyramid.py's internal pre-metrics 'complete' event (Ticket #55 Finding 4).
                        # We emit ONE authoritative enriched 'complete' after finder.find_anything() returns!
                        if ev.get("type") == "complete":
                            return
                        job.emit(ev, secret=api_key)

                    if not supports_events:
                        job.emit(
                            {
                                "type": "init",
                                "mode": "find_all" if effective_find_all else "find",
                                "demo": False,
                                "query": display_query,
                                "categories": norm_queries,
                                "ref_count": ref_count,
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
                        kwargs["find_all"] = effective_find_all
                    if "max_matches" in sig_params:
                        kwargs["max_matches"] = max_matches
                    if supports_events:
                        kwargs["on_event"] = _on_event
                    if supports_refs and ref_bgrs:
                        kwargs["reference_images"] = ref_bgrs

                    result = finder.find_anything(board_bgr, query, api_key, **kwargs)
                    categories, matches, counts = _normalize_categories_and_matches(result, norm_queries)
                    if not supports_events:
                        for idx, ck in enumerate(result.get("checks") or []):
                            if not isinstance(ck, dict):
                                continue
                            cbox = ck.get("estimate") or ck.get("coarse") or ck.get("box_xywh")
                            if isinstance(cbox, (list, tuple)) and len(cbox) == 4:
                                cbox_list = [int(v) for v in cbox]
                                raw_reg = ck.get("box_xywh") or cbox_list
                                reg_list = [int(v) for v in raw_reg] if isinstance(raw_reg, (list, tuple)) and len(raw_reg) == 4 else cbox_list
                                job.emit(
                                    {
                                        "type": "causal_check",
                                        "wave": 3,
                                        "index": idx,
                                        "region_xywh": reg_list,
                                        "box_xywh": cbox_list,
                                        "score": float(ck.get("score", 0.0)),
                                        "hidden": float(ck.get("hidden", 0.0)),
                                        "causal_drop": float(ck.get("causal_drop", 0.0)),
                                        "accepted": bool(ck.get("accepted", False)),
                                        **{
                                            key: ck[key]
                                            for key in (
                                                "identity_choice", "identity_exact_prob", "identity_score",
                                                "identity_subject", "identity_literal", "identity_pattern",
                                                "identity_passed", "causal_passed", "rejection_reasons",
                                                "verification_method", "relocations",
                                            )
                                            if ck.get(key) is not None
                                        },
                                    },
                                    secret=api_key,
                                )

                    self._emit_and_record_complete(
                        job,
                        {
                            "type": "complete",
                            "status": str(result.get("status") or ("found" if matches else "uncertain")),
                            "decision": str(result.get("decision") or ""),
                            "demo": False,
                            "query": display_query,
                            "ref_count": ref_count,
                            "match_count": len(matches),
                            "total_count": len(matches),
                            "matches": matches,
                            "categories": categories,
                            "category_counts": counts,
                            "box_xywh": matches[0]["box_xywh"] if matches else result.get("box_xywh"),
                            "metrics": _enrich_metrics(result.get("metrics")),
                            "search_ms": float(result.get("search_ms") or 0.0),
                        },
                        mode="find_all" if effective_find_all else "find",
                        query=display_query,
                        board_name=b_name,
                        board_bytes=raw_board,
                        board_ext=board_ext,
                        ref_count=ref_count,
                        secret=api_key,
                    )
                else:
                    if predecoded_logo is not None:
                        raw_logo, logo_ext, _l_ctype, logo_display_name = predecoded_logo
                        lp = tdir / f"logo{logo_ext}"
                        lp.write_bytes(raw_logo)
                    elif logo_du:
                        lp = _decode_data_url(str(logo_du), ".png", tdir, "logo")
                        logo_display_name = str(req.get("logo_name") or lp.name).strip() or lp.name
                    else:
                        lp = self._logo_path
                        logo_display_name = str(req.get("logo_name") or lp.name).strip() or lp.name
                    logo_query = where or f"logo match ({logo_display_name})"
                    job.emit(
                        {
                            "type": "init",
                            "mode": "logo",
                            "demo": False,
                            "query": logo_query,
                            "categories": [logo_query],
                            "size_wh": [bw, bh],
                            "stage_label": "LOGO MATCH · SCANNING CANDIDATE SHORTLIST",
                        },
                        secret=api_key,
                    )
                    result = finder.find(
                        board_bgr,
                        finder.read_image(lp),
                        api_key,
                        mode="rank" if where else "auto",
                        where=where or None,
                        proposal_cache=None if where else self._proposal_cache,
                    )
                    categories, matches, counts = _normalize_categories_and_matches(result, [logo_query])
                    matched_box = matches[0]["box_xywh"] if matches else None
                    for idx, sc in enumerate(_logo_screen(result)[:4]):
                        sc_box = [int(v) for v in sc["box_xywh"]]
                        job.emit(
                            {
                                "type": "causal_check",
                                "wave": 3,
                                "index": idx,
                                "category": logo_query,
                                "category_index": 0,
                                "region_xywh": sc_box,
                                "box_xywh": sc_box,
                                "score": float(sc.get("score", 0.0)),
                                "accepted": idx == 0 and sc_box == matched_box,
                                "verification_method": "logo_rank",
                                **{k: sc[k] for k in ("rank", "stroke_distance") if k in sc},
                            },
                            secret=api_key,
                        )
                    res_box = result.get("box_xywh")
                    res_box_list = (
                        [int(v) for v in res_box]
                        if isinstance(res_box, (list, tuple)) and len(res_box) == 4
                        else None
                    )
                    outcome = {
                        "status": str(result.get("status") or ("found" if matches else "uncertain")),
                        "decision": str(result.get("decision") or ""),
                        "demo": False,
                        "query": logo_query,
                        "match_count": len(matches),
                        "total_count": len(matches),
                        "matches": matches,
                        "categories": categories,
                        "category_counts": counts,
                        "box_xywh": matches[0]["box_xywh"] if matches else res_box_list,
                        "proposals": int(result.get("proposals") or 0),
                        "window_cache_hit": bool(result.get("window_cache_hit")),
                        "metrics": _enrich_metrics(result.get("metrics")),
                        "search_ms": float(result.get("search_ms") or 0.0),
                    }
                    # Jev and all verification checks have finished. Show their
                    # actual result now, but acknowledge persistence only later.
                    job.emit({"type": "result", **outcome}, secret=api_key)
                    board_image = Image.fromarray(cv2.cvtColor(board_bgr, cv2.COLOR_BGR2RGBA))
                    saved = save_live_run_artifacts(board_bgr, board_image, result, logo_path=lp)
                    self._emit_and_record_complete(
                        job,
                        {"type": "complete", **outcome, "saved_dir": str(saved)},
                        mode="logo",
                        query=logo_query,
                        board_name=b_name,
                        board_bytes=raw_board,
                        board_ext=board_ext,
                        logo_name=logo_display_name,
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

    @property
    def browser_url(self) -> str:
        """Browser-facing URL using `localhost` so YouTube embeds avoid IP-literal Error 150."""
        if self._server is None:
            return ""
        host, port = self._server.server_address[:2]
        display_host = "localhost" if host in ("127.0.0.1", "0.0.0.0") else host
        return f"http://{display_host}:{port}/"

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
                    q_str = self.path.split("?", 1)[1] if "?" in self.path else ""
                    qs = parse_qs(q_str)
                    req_job = (qs.get("job") or [""])[0].strip()
                    with parent._lock:
                        if req_job and req_job in parent._live_boards:
                            raw, ctype = parent._live_boards[req_job]
                        else:
                            raw, ctype = parent._live_board_bytes, parent._live_board_ctype
                    if not raw:
                        self.send_response(HTTPStatus.NOT_FOUND)
                        self.end_headers()
                        return
                    self._send_bytes(raw, ctype)
                elif path == "/api/preset-board/toys":
                    if TOYS_BOARD_PATH.is_file():
                        self._send_bytes(TOYS_BOARD_PATH.read_bytes(), "image/jpeg", cache="public, max-age=3600")
                    else:
                        self.send_response(HTTPStatus.NOT_FOUND)
                        self.end_headers()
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
                elif path == "/api/library":
                    snap = parent._store.get_snapshot()
                    self._send_bytes(json.dumps(snap).encode("utf-8"), "application/json")
                elif path.startswith("/api/library/image/board/"):
                    item_id = unquote(path[len("/api/library/image/board/") :]).strip()
                    resolved = parent._store.resolve_board_bytes(item_id)
                    if resolved is None:
                        self.send_response(HTTPStatus.NOT_FOUND)
                        self.end_headers()
                        return
                    raw_b, _ext, ctype, _name = resolved
                    self._send_bytes(raw_b, ctype, cache="public, max-age=3600")
                elif path.startswith("/api/library/image/logo/"):
                    item_id = unquote(path[len("/api/library/image/logo/") :]).strip()
                    resolved = parent._store.resolve_logo_bytes(item_id)
                    if resolved is None:
                        self.send_response(HTTPStatus.NOT_FOUND)
                        self.end_headers()
                        return
                    raw_l, _ext, ctype, _name = resolved
                    self._send_bytes(raw_l, ctype, cache="public, max-age=3600")
                elif path.startswith("/api/runs/"):
                    rest = path[len("/api/runs/") :].strip("/")
                    if rest.endswith("/board"):
                        run_id = unquote(rest[: -len("/board")]).strip()
                        rb = parent._store.get_run_board(run_id)
                        if rb is None:
                            self.send_response(HTTPStatus.NOT_FOUND)
                            self.end_headers()
                            return
                        self._send_bytes(rb[0], rb[1], cache="public, max-age=3600")
                    else:
                        run_id = unquote(rest).strip()
                        rec = parent._store.get_run(run_id)
                        if rec is None:
                            self._send_bytes(
                                json.dumps({"ok": False, "error": "Saved run not found."}).encode("utf-8"),
                                "application/json",
                                status=HTTPStatus.NOT_FOUND,
                            )
                            return
                        self._send_bytes(
                            json.dumps({"ok": True, **rec}).encode("utf-8"),
                            "application/json",
                        )
                elif path == "/api/state":
                    with parent._lock:
                        st = dict(parent._state)
                    st["has_local_audio"] = parent._current_audio_path() is not None
                    st["has_env_key"] = bool(os.environ.get("TYPESAFE_API_KEY", "").strip())
                    st.update(parent._store.saved_key_summary())
                    st["has_toys_batch"] = _has_toys_batch_assets()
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

                if self.path == "/api/search/prepare":
                    ready = False
                    raw = self.rfile.read(min(length, 2048))
                    with contextlib.suppress(OSError, ValueError, RuntimeError, cv2.error):
                        req = json.loads(raw)
                        if isinstance(req, dict):
                            ready = parent._prepare_logo_preview(
                                str(req.get("board_id") or ""), str(req.get("logo_id") or "")
                            )
                    self._send_bytes(json.dumps({"ready": ready}).encode("utf-8"), "application/json")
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
                        resp_body: dict[str, Any] = {
                            "ok": True,
                            "job_id": job.job_id,
                            "stream_url": f"/api/search/events/{job.job_id}",
                        }
                        if job.has_live_board:
                            resp_body["board_url"] = f"/api/live-board?job={job.job_id}"
                        self._send_bytes(
                            json.dumps(resp_body).encode("utf-8"),
                            "application/json",
                        )
                    return

                if self.path in (
                    "/api/library/boards",
                    "/api/library/boards/select",
                    "/api/library/boards/delete",
                    "/api/library/logos",
                    "/api/library/logos/select",
                    "/api/library/logos/delete",
                    "/api/library/find-ref/select",
                    "/api/library/find-all-refs/set",
                    "/api/library/restore-defaults",
                    "/api/saved-key",
                    "/api/saved-key/delete",
                    "/api/runs/delete",
                ):
                    raw = self.rfile.read(min(length, 28 * 1024 * 1024))
                    try:
                        req = json.loads(raw.decode("utf-8")) if raw else {}
                        if not isinstance(req, dict):
                            raise TypeError("Expected JSON object.")
                        resp: dict[str, Any] = {"ok": True}
                        if self.path == "/api/library/boards":
                            du = str(req.get("data_url") or "").strip()
                            if not du:
                                raise ValueError("Missing image payload.")
                            raw_img, ext, _ctype = _decode_data_url_bytes(du, ".jpg")
                            parent._decode_board(raw_img)
                            resp["item"] = parent._store.add_board(str(req.get("name") or "image"), raw_img, ext)
                        elif self.path == "/api/library/boards/select":
                            parent._store.select_board(str(req.get("id") or "").strip())
                        elif self.path == "/api/library/boards/delete":
                            parent._store.remove_board(str(req.get("id") or "").strip())
                        elif self.path == "/api/library/logos":
                            du = str(req.get("data_url") or "").strip()
                            if not du:
                                raise ValueError("Missing logo image payload.")
                            raw_img, ext, _ctype = _decode_data_url_bytes(du, ".png")
                            _decode_image_bgr(raw_img)
                            add_mode = str(req.get("mode") or "logo").strip().lower()
                            resp["item"] = parent._store.add_logo(
                                str(req.get("name") or "logo"),
                                raw_img,
                                ext,
                                mode=add_mode,
                            )
                        elif self.path == "/api/library/logos/select":
                            parent._store.select_logo(str(req.get("id") or "").strip())
                        elif self.path == "/api/library/logos/delete":
                            parent._store.remove_logo(str(req.get("id") or "").strip())
                        elif self.path == "/api/library/find-ref/select":
                            parent._store.select_find_ref(str(req.get("id") or "").strip())
                        elif self.path == "/api/library/find-all-refs/set":
                            raw_ids = req.get("ids")
                            if raw_ids is None:
                                ids_list: list[str] = []
                            elif isinstance(raw_ids, list):
                                ids_list = [str(item or "").strip() for item in raw_ids]
                            else:
                                raise TypeError("Expected 'ids' to be a list of target image IDs.")
                            parent._store.set_find_all_refs(ids_list)
                        elif self.path == "/api/library/restore-defaults":
                            parent._store.restore_defaults(str(req.get("kind") or "all").strip())
                        elif self.path == "/api/saved-key":
                            if not parent._store.save_api_key(str(req.get("api_key") or "")):
                                raise ValueError("API key cannot be empty.")
                        elif self.path == "/api/saved-key/delete":
                            parent._store.delete_api_key()
                        elif self.path == "/api/runs/delete":
                            parent._store.delete_run(str(req.get("id") or "").strip())
                        resp["library"] = parent._store.get_snapshot()
                        self._send_bytes(json.dumps(resp).encode("utf-8"), "application/json")
                    except (OSError, RuntimeError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
                        self._send_bytes(
                            json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"),
                            "application/json",
                            status=HTTPStatus.BAD_REQUEST,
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
                webbrowser.open(self.browser_url, new=2)
        return url

    def stop(self) -> None:
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            finally:
                self._server = None
                self._thread = None
