(() => {
  const W = 1280, H = 720;
  const YT_ID = "__DEFAULT_YOUTUBE_ID__";

  const CSRF_PLACEHOLDER = "%%" + "JEV_CSRF_TOKEN" + "%%";
  function readCsrfToken() {
    if (typeof window.__JEV_CSRF__ === "string" && window.__JEV_CSRF__ && window.__JEV_CSRF__ !== CSRF_PLACEHOLDER) {
      return window.__JEV_CSRF__;
    }
    if (typeof document.querySelector === "function") {
      const meta = document.querySelector('meta[name="jev-csrf"]');
      const val = meta && typeof meta.getAttribute === "function" ? meta.getAttribute("content") : "";
      if (val && val !== CSRF_PLACEHOLDER) return val;
    }
    return "";
  }
  function csrfHeaders(extra = {}) {
    const token = readCsrfToken();
    return token ? { ...extra, "X-Jev-CSRF": token } : { ...extra };
  }

  const stageEl = document.getElementById("stage");
  const canvas = document.getElementById("canvas");
  let renderScale = 1;
  const ctx = canvas.getContext("2d", { alpha: false });
  const localAudio = document.getElementById("local-audio");
  const audioBanner = document.getElementById("audio-banner");
  const sfxBtn = document.getElementById("btn-sfx");
  const fpsPill = document.getElementById("fps-pill");
  const sidebarEl = document.getElementById("search-panel");
  const btnSidebar = document.getElementById("btn-sidebar");
  const btnToysDemo = document.getElementById("btn-toys-demo");
  const btnOpenReplay = document.getElementById("btn-open-replay");
  const btnQuit = document.getElementById("btn-quit");
  const btnOffline = document.getElementById("btn-offline");
  const btnCancelHunt = document.getElementById("btn-cancel-hunt");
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
  let boardLoadError = false;
  let workspaceImgLabel = "TypeSafe Board";
  let libraryState = {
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
  };
  let activeReplayId = "";
  let activeReplayUrl = "";
  let replayTimer = null;
  let hasEnvKey = false;
  let hasSavedKey = false;
  let hasToysBatch = false;
  let hasTerminalHost = false;
  let huntGen = 0;
  let libraryGen = 0;
  let boardListGen = 0;
  let logoListGen = 0;
  let runsListGen = 0;
  let savedKeySeq = 0;
  let boardSelectionGen = 0;
  let logoSelectionGen = 0;
  let findRefSelectionGen = 0;
  let findAllRefsSelectionGen = 0;
  let hasLocalBoardSelection = false;
  let hasLocalLogoSelection = false;
  let hasLocalFindRefSelection = false;
  let hasLocalFindAllSelection = false;
  let activeJobId = "";
  const clientSessionId = "s_" + Math.random().toString(36).slice(2, 10) + "_" + Date.now().toString(36);

  // Offscreen GPU-cached buffers
  const boardImg = new Image();
  const liveBoardImg = new Image();
  let boardReady = false, liveBoardReady = false;
  let boardImgError = "", liveBoardError = "", workspaceImgError = "";

  const prevSnapCanvas = document.createElement("canvas");
  prevSnapCanvas.width = W; prevSnapCanvas.height = H;
  const prevSnapCtx = prevSnapCanvas.getContext("2d");

  // Cache the source-cropped board slice and loupe crop between camera moves.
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
  function clearCardThumbCache() { cardThumbCache.clear(); }

  function syncCanvasResolution() {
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
  }

  function drawBoardView(imgFull, vx, vy, vw, vh, ox, oy, sw, sh) {
    const width = Math.round(vw * renderScale), height = Math.round(vh * renderScale);
    const camera = [ox, oy, sw, sh].map(v => Math.round(v * renderScale)).join(",");
    const viewKey = `${imgFull.src}|${renderScale}|${vw}x${vh}|${camera}`;
    if (viewKey !== lastBoardViewKey) {
      if (boardViewCanvas.width !== width || boardViewCanvas.height !== height) {
        boardViewCanvas.width = width; boardViewCanvas.height = height;
      }
      boardViewCtx.setTransform(renderScale, 0, 0, renderScale, 0, 0);
      boardViewCtx.imageSmoothingEnabled = true;
      boardViewCtx.imageSmoothingQuality = "high";
      boardViewCtx.fillStyle = "#06060A";
      boardViewCtx.fillRect(0, 0, vw, vh);
      const nw = imgFull.naturalWidth || 0;
      const nh = imgFull.naturalHeight || 0;
      const dx0 = Math.max(0, ox);
      const dy0 = Math.max(0, oy);
      const dx1 = Math.min(vw, ox + sw);
      const dy1 = Math.min(vh, oy + sh);
      const dw = dx1 - dx0;
      const dh = dy1 - dy0;
      if (dw > 0 && dh > 0 && nw > 0 && nh > 0 && sw > 0 && sh > 0) {
        const scaleX = nw / sw;
        const scaleY = nh / sh;
        const srcX = Math.max(0, (dx0 - ox) * scaleX);
        const srcY = Math.max(0, (dy0 - oy) * scaleY);
        const srcW = Math.min(nw - srcX, dw * scaleX);
        const srcH = Math.min(nh - srcY, dh * scaleY);
        if (srcW > 0 && srcH > 0) {
          boardViewCtx.drawImage(imgFull, srcX, srcY, srcW, srcH, dx0, dy0, dw, dh);
        }
      }
      lastBoardViewKey = viewKey;
    }
    ctx.drawImage(boardViewCanvas, vx, vy, vw, vh);
  }

  function drawLoupeCrop(imgFull, sx0, sy0, sW, sH, cx0, cy0, cw, ch, nowS = 0, fade = 0) {
    const cropKey = `${imgFull.src}|${renderScale}|${sx0},${sy0},${sW},${sH}|${cw}x${ch}`;
    if (cropKey !== lastLoupeCropKey) {
      const width = Math.round(cw * renderScale), height = Math.round(ch * renderScale);
      const resized = loupeCropCanvas.width !== width || loupeCropCanvas.height !== height;
      if (resized) {
        loupeCropCanvas.width = prevLoupeCropCanvas.width = width;
        loupeCropCanvas.height = prevLoupeCropCanvas.height = height;
      }
      if (fade && lastLoupeCropKey && !resized) {
        prevLoupeCropCtx.globalAlpha = cropFadeDuration ? clamp01((nowS - cropFadeStart) / cropFadeDuration) : 1;
        prevLoupeCropCtx.drawImage(loupeCropCanvas, 0, 0);
        cropFadeDuration = fade;
        cropFadeStart = nowS;
      } else {
        cropFadeDuration = 0;
      }
      loupeCropCtx.imageSmoothingEnabled = true;
      loupeCropCtx.imageSmoothingQuality = "high";
      loupeCropCtx.clearRect(0, 0, width, height);
      loupeCropCtx.drawImage(imgFull, sx0, sy0, sW, sH, 0, 0, width, height);
      lastLoupeCropKey = cropKey;
    }
    const alpha = cropFadeDuration ? clamp01((nowS - cropFadeStart) / cropFadeDuration) : 1;
    ctx.save();
    if (alpha < 1) {
      ctx.drawImage(prevLoupeCropCanvas, cx0, cy0, cw, ch);
      ctx.globalAlpha *= alpha;
    }
    ctx.drawImage(loupeCropCanvas, cx0, cy0, cw, ch);
    ctx.restore();
  }

  // General 6-color '07 neon category palette
  const CAT_PALETTE = ["#00F0FF", "#FF1E8A", "#CCFF00", "#FFB800", "#B366FF", "#FF5E5B"];
  function catColor(idx) {
    const n = CAT_PALETTE.length;
    return CAT_PALETTE[(((Number(idx) || 0) % n) + n) % n];
  }
  function hexAlpha(hex, a) {
    const h = hex.replace("#", "");
    const r = parseInt(h.slice(0, 2), 16), g = parseInt(h.slice(2, 4), 16), b = parseInt(h.slice(4, 6), 16);
    return `rgba(${r},${g},${b},${a})`;
  }

  // Exact cubic-bezier(x1, y1, x2, y2) solver for non-linear whip-snap camera curves
  function cubicBezier(x1, y1, x2, y2, x) {
    x = clamp01(x);
    if (x <= 0 || x >= 1) return x;
    let t = x;
    for (let i = 0; i < 5; i++) {
      const u = 1 - t;
      const cx = 3 * u * u * t * x1 + 3 * u * t * t * x2 + t * t * t;
      const dx = 3 * u * u * x1 + 6 * u * t * (x2 - x1) + 3 * t * t * (1 - x2);
      if (Math.abs(dx) < 1e-5) break;
      t = clamp01(t - (cx - x) / dx);
    }
    const u = 1 - t;
    return 3 * u * u * t * y1 + 3 * u * t * t * y2 + t * t * t;
  }
  function easeWhip(x) { return cubicBezier(0.16, 1, 0.3, 1, x); }

  // Pointer coordinates in 1280x720 canvas space for smooth Arrangement hover lift
  let mouseX = -1000, mouseY = -1000;

  const checkerPatternCanvas = document.createElement("canvas");
  checkerPatternCanvas.width = 8; checkerPatternCanvas.height = 8;
  const ckCtx = checkerPatternCanvas.getContext("2d");
  ckCtx.fillStyle = "#FFFFFF"; ckCtx.fillRect(0, 0, 4, 4); ckCtx.fillRect(4, 4, 4, 4);
  ckCtx.fillStyle = "#06060A"; ckCtx.fillRect(4, 0, 4, 4); ckCtx.fillRect(0, 4, 4, 4);
  const checkerPat = ctx.createPattern(checkerPatternCanvas, "repeat");

  function makeDiagStripePat(strokeStyle) {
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
  }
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

  // Pre-baked 4x4 ordered Bayer halftone CanvasPatterns (genuine 1px 2D dots)
  const BAYER4 = [
    [0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]
  ];
  const bayerPats = [];
  for (let lvl = 1; lvl <= 8; lvl++) {
    const bc = document.createElement("canvas");
    bc.width = 4; bc.height = 4;
    const bx = bc.getContext("2d");
    bx.fillStyle = "#06060A";
    const thr = lvl / 9;
    for (let py = 0; py < 4; py++) {
      for (let px = 0; px < 4; px++) {
        if (BAYER4[py][px] / 16 < thr) bx.fillRect(px, py, 1, 1);
      }
    }
    bayerPats.push(ctx.createPattern(bc, "repeat"));
  }

  // State — opens directly on the darkroom Studio workspace
  let currentScene = "workspace";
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
  const loupeBtnRects = { min: null, max: null, close: null, restore: null };
  const wsCam = { fx: 0, fy: 0, zoom: 1.0, imgKey: "", revealAt: 0 };
  const panDrag = { active: false, moved: false, pointerId: null, startMx: 0, startMy: 0, startFx: 0, startFy: 0, scale: 1, mode: "" };
  let suppressNextClick = false;

  // Real WebAudio AnalyserNode FFT + Tactile SfxEngine
  let audioCtx = null, analyser = null, freqBins = null, analyserAttached = false;
  const eqLevels = new Float32Array(11);

  // FPS measurement
  let fpsCount = 0, fpsLast = performance.now();
  window.__jevFps = 60;
  window.__jevFrameCount = 0;

  function hash1(n) {
    const x = Math.sin(n * 127.1 + 311.7) * 43758.5453;
    return x - Math.floor(x);
  }

  function easeExpoOut(t) {
    t = Math.max(0, Math.min(1, t));
    return t === 1 ? 1 : 1 - Math.pow(2, -10 * t);
  }

  function clamp01(v) { return v <= 0 ? 0 : (v >= 1 ? 1 : v); }

  boardImg.onload = () => { boardReady = true; boardImgError = ""; };
  boardImg.onerror = () => { boardReady = false; boardImgError = "Could not load default board image."; };
  workspaceImg.onload = () => {
    workspaceImgReady = true;
    boardLoadError = false;
    workspaceImgError = "";
    wsCam.revealAt = performance.now() / 1000;
  };
  workspaceImg.onerror = () => {
    workspaceImgReady = false;
    boardLoadError = true;
    workspaceImgError = "Could not load selected board image.";
  };
  boardImg.src = "/api/board";

  // Audio setup (Real RiveR - Solo via /api/audio + AnalyserNode, or YouTube Embed fallback)
  function ensureAudioContext(allowCreate) {
    if (!audioCtx && allowCreate) {
      try {
        const AC = window.AudioContext || window.webkitAudioContext;
        if (AC) audioCtx = new AC();
      } catch (_) {}
    }
    return audioCtx;
  }

  function ensureAnalyser() {
    if (analyserAttached || audioMode !== "local") return;
    const ac = ensureAudioContext(true);
    if (!ac) return;
    try {
      const src = ac.createMediaElementSource(localAudio);
      analyser = ac.createAnalyser();
      analyser.fftSize = 256;
      analyser.smoothingTimeConstant = 0.78;
      src.connect(analyser);
      analyser.connect(ac.destination);
      freqBins = new Uint8Array(analyser.frequencyBinCount);
      analyserAttached = true;
    } catch (_) {}
  }

  // Sleek, modern tactile WebAudio SfxEngine layered subtly below RiveR - Solo
  function createSfxEngine(opts = {}) {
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

    function clamp(v, lo, hi) { return v < lo ? lo : (v > hi ? hi : v); }

    function mulberry32(seed) {
      let a = seed >>> 0;
      return function() {
        a |= 0; a = (a + 0x6D2B79F5) | 0;
        let t = Math.imul(a ^ (a >>> 15), 1 | a);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
      };
    }

    function buildNoiseBuffers(ac) {
      const sr = ac.sampleRate || SAMPLE_FALLBACK;
      const rng = mulberry32(0x725F01);
      const pLen = Math.max(1, Math.floor(sr * 1.0));
      const pBuf = ac.createBuffer(1, pLen, sr);
      const pData = pBuf.getChannelData(0);
      let b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0;
      let maxAbs = 1e-6;
      for (let i = 0; i < pLen; i++) {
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
      }
      for (let i = 0; i < pLen; i++) pData[i] /= maxAbs;
      const cLen = Math.max(1, Math.floor(sr * 0.04));
      const cBuf = ac.createBuffer(1, cLen, sr);
      const cData = cBuf.getChannelData(0);
      for (let i = 0; i < cLen; i++) {
        const env = Math.exp(-i / Math.max(1, cLen * 0.25));
        cData[i] = (rng() * 2 - 1) * env;
      }
      pinkBuf = pBuf;
      clickBuf = cBuf;
    }

    function ensureGraph(allowCreate) {
      if (disabled) return null;
      if (!isExternal && audioCtx && ctx !== audioCtx) {
        ctx = audioCtx;
        sfxBus = null;
      }
      if (ctx && sfxBus) return ctx;
      try {
        if (!ctx) {
          if (!allowCreate) return null;
          ctx = isExternal ? opts.context : ensureAudioContext(true);
          if (!ctx) { disabled = true; return null; }
        }
        if (!sfxBus) {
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
        }
        return ctx;
      } catch (_) {
        errorCount++;
        disabled = true;
        return null;
      }
    }

    function connectOut(node, panVal) {
      if (typeof ctx.createStereoPanner === "function" && Math.abs(panVal) > 0.01) {
        const p = ctx.createStereoPanner();
        p.pan.value = clamp(panVal, -0.85, 0.85);
        node.connect(p);
        p.connect(sfxBus);
        return p;
      }
      node.connect(sfxBus);
      return null;
    }

    function canTrigger(name, cooldownMs, whenSec) {
      triggered[name] = (triggered[name] || 0) + 1;
      if (muted) {
        mutedBlocked[name] = (mutedBlocked[name] || 0) + 1;
        return null;
      }
      const ac = ensureGraph(false);
      if (!ac) return null;
      const isOffline = typeof OfflineAudioContext !== "undefined" && ac instanceof OfflineAudioContext;
      if (!isOffline && (!(audioUnlocked || sfxUnlocked) || ac.state === "closed")) return null;
      const t = typeof whenSec === "number" ? whenSec : ac.currentTime;
      if (typeof whenSec !== "number") {
        const prev = lastAt[name] ?? -1e9;
        if ((t - prev) * 1000 < cooldownMs) return null;
        if (STREAM_CUES.has(name) && (t - lastStreamAt) * 1000 < STREAM_GLOBAL_COOLDOWN_MS) return null;
        lastAt[name] = t;
        if (STREAM_CUES.has(name)) lastStreamAt = t;
      }
      played[name] = (played[name] || 0) + 1;
      return t;
    }

    function playNoise(buf, t0, dur, filterType, fStart, fEnd, qVal, peakGain, panVal, attackSec = 0.007) {
      const src = ctx.createBufferSource();
      src.buffer = buf;
      const filt = ctx.createBiquadFilter();
      filt.type = filterType;
      filt.Q.value = qVal;
      filt.frequency.setValueAtTime(Math.max(20, fStart), t0);
      if (fEnd && fEnd !== fStart) {
        filt.frequency.exponentialRampToValueAtTime(Math.max(20, fEnd), t0 + dur * 0.92);
      }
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
    }

    function playOsc(type, fStart, fEnd, t0, dur, attack, peakGain, panVal, filterOpts) {
      const osc = ctx.createOscillator();
      osc.type = type;
      osc.frequency.setValueAtTime(Math.max(20, fStart), t0);
      if (fEnd && fEnd !== fStart) {
        osc.frequency.exponentialRampToValueAtTime(Math.max(20, fEnd), t0 + dur * 0.95);
      }
      const atk = Math.min(Math.max(0.006, attack || 0.008), dur * 0.45);
      const g = ctx.createGain();
      g.gain.setValueAtTime(0.0001, t0);
      g.gain.exponentialRampToValueAtTime(Math.max(0.0002, peakGain), t0 + atk);
      g.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);
      if (filterOpts) {
        const filt = ctx.createBiquadFilter();
        filt.type = filterOpts.type || "lowpass";
        filt.Q.value = filterOpts.Q || 0.9;
        filt.frequency.setValueAtTime(Math.max(20, filterOpts.fStart), t0);
        if (filterOpts.fEnd && filterOpts.fEnd !== filterOpts.fStart) {
          filt.frequency.exponentialRampToValueAtTime(Math.max(20, filterOpts.fEnd), t0 + dur * 0.95);
        }
        osc.connect(filt);
        filt.connect(g);
      } else {
        osc.connect(g);
      }
      connectOut(g, panVal || 0);
      osc.start(t0);
      osc.stop(t0 + dur + 0.006);
    }

    return {
      hoverTick(pan = 0, whenSec) {
        const t0 = canTrigger("hoverTick", 65, whenSec);
        if (t0 === null) return false;
        try {
          playOsc("sine", 460, 290, t0, 0.032, 0.006, 0.38, pan, { type: "lowpass", fStart: 1400, Q: 0.7 });
          return true;
        } catch (_) { errorCount++; return false; }
      },
      shutterClick(isolated = true, whenSec) {
        const t0 = canTrigger("shutterClick", 70, whenSec);
        if (t0 === null) return false;
        try {
          playNoise(pinkBuf, t0, 0.042, "lowpass", isolated ? 1250 : 980, isolated ? 640 : 480, 0.8, 0.48, 0, 0.006);
          playOsc("triangle", isolated ? 360 : 280, isolated ? 200 : 155, t0, 0.042, 0.006, 0.50, 0, { type: "lowpass", fStart: 1200, Q: 0.7 });
          return true;
        } catch (_) { errorCount++; return false; }
      },
      whipWhoosh(dir = 1, whenSec) {
        const t0 = canTrigger("whipWhoosh", 80, whenSec);
        if (t0 === null) return false;
        try {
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
          if (typeof ctx.createStereoPanner === "function" && d !== 0) {
            const pan = ctx.createStereoPanner();
            pan.pan.setValueAtTime(-0.48 * d, t0);
            pan.pan.linearRampToValueAtTime(0.48 * d, t0 + 0.20);
            g.connect(pan);
            pan.connect(sfxBus);
          } else {
            g.connect(sfxBus);
          }
          src.start(t0);
          src.stop(t0 + 0.23);

          const tLock = t0 + 0.185;
          playOsc("sine", 290, 155, tLock, 0.044, 0.007, 0.42, d * 0.35, { type: "lowpass", fStart: 1100, Q: 0.7 });
          return true;
        } catch (_) { errorCount++; return false; }
      },
      radarPing(hot = true, pan = 0, whenSec) {
        const t0 = canTrigger("radarPing", 240, whenSec);
        if (t0 === null) return false;
        try {
          const f = hot ? 580 : 410;
          playOsc("sine", f, f * 0.94, t0, 0.11, 0.008, hot ? 0.56 : 0.36, pan, { type: "lowpass", fStart: 1500, Q: 0.7 });
          return true;
        } catch (_) { errorCount++; return false; }
      },
      maskThud(whenSec) {
        const t0 = canTrigger("maskThud", 120, whenSec);
        if (t0 === null) return false;
        try {
          playOsc("sine", 125, 52, t0, 0.13, 0.008, 0.58, 0, { type: "lowpass", fStart: 440, Q: 0.7 });
          return true;
        } catch (_) { errorCount++; return false; }
      },
      eraseZap(whenSec) {
        const t0 = canTrigger("eraseZap", 120, whenSec);
        if (t0 === null) return false;
        try {
          playNoise(pinkBuf, t0, 0.11, "bandpass", 760, 240, 0.9, 1.35, 0, 0.008);
          playOsc("triangle", 340, 150, t0, 0.095, 0.008, 0.44, 0, { type: "lowpass", fStart: 980, Q: 0.7 });
          return true;
        } catch (_) { errorCount++; return false; }
      },
      lockChime(delaySec = 0, whenSec) {
        const base = canTrigger("lockChime", 280, whenSec);
        if (base === null) return false;
        try {
          const t0 = base + Math.max(0, delaySec || 0);
          playOsc("sine", 440.0, 440.0, t0, 0.21, 0.012, 0.50, 0, { type: "lowpass", fStart: 1500, Q: 0.7 });
          const t1 = t0 + 0.062;
          playOsc("sine", 659.25, 659.25, t1, 0.22, 0.012, 0.52, 0, { type: "lowpass", fStart: 1600, Q: 0.7 });
          return true;
        } catch (_) { errorCount++; return false; }
      },
      vetoGlitch(delaySec = 0, whenSec) {
        const base = canTrigger("vetoGlitch", 140, whenSec);
        if (base === null) return false;
        try {
          const t0 = base + Math.max(0, delaySec || 0);
          playOsc("sine", 220, 145, t0, 0.065, 0.007, 0.48, -0.10, { type: "lowpass", fStart: 560, Q: 0.8 });
          playNoise(pinkBuf, t0, 0.055, "lowpass", 520, 240, 0.8, 0.34, 0.10, 0.007);
          const t1 = t0 + 0.068;
          playOsc("sine", 170, 118, t1, 0.075, 0.008, 0.42, 0.10, { type: "lowpass", fStart: 460, Q: 0.8 });
          return true;
        } catch (_) { errorCount++; return false; }
      },
      setMuted(m) {
        muted = Boolean(m);
        if (sfxMaster && ctx) {
          try {
            const now = ctx.currentTime;
            sfxMaster.gain.cancelScheduledValues(now);
            sfxMaster.gain.setValueAtTime(sfxMaster.gain.value, now);
            sfxMaster.gain.linearRampToValueAtTime(muted ? 0 : masterGainVal, now + 0.010);
          } catch (_) {
            sfxMaster.gain.value = muted ? 0 : masterGainVal;
          }
        }
      },
      unlock() {
        sfxUnlocked = true;
        const ac = ensureGraph(true);
        if (!ac) return false;
        try {
          if (!isExternal && ac.state === "suspended" && typeof ac.resume === "function") {
            ac.resume().catch(() => {});
          }
          if (sfxMaster) {
            const now = ac.currentTime;
            sfxMaster.gain.cancelScheduledValues(now);
            sfxMaster.gain.setValueAtTime(muted ? 0 : masterGainVal, now);
          }
          return true;
        } catch (_) {
          errorCount++;
          return false;
        }
      },
      isMuted: () => muted,
      isUnlocked: () => (audioUnlocked || sfxUnlocked),
      hasContext: () => Boolean(ctx),
      contextState: () => (ctx ? ctx.state : "none"),
      masterGain: () => (sfxMaster ? sfxMaster.gain.value : (muted ? 0 : masterGainVal)),
      targetGain: () => (muted ? 0 : masterGainVal),
      getStats: () => ({
        triggered: { ...triggered },
        played: { ...played },
        mutedBlocked: { ...mutedBlocked },
        errors: errorCount,
      }),
      init: () => ensureGraph(true),
    };
  }

  const sfx = createSfxEngine();

  function postYT(func, args = []) {
    if (!ytFrame || !ytFrame.contentWindow) return;
    ytFrame.contentWindow.postMessage(JSON.stringify({ event: "command", func, args }), "*");
  }

  function playYTUnmuted() {
    if (!ytFrame || isMuted) return;
    postYT("setLoop", [true]);
    postYT("unMute");
    postYT("setVolume", [55]);
    postYT("playVideo");
  }

  function mountYT(unmuted) {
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
    f.onload = () => {
      try {
        f.contentWindow?.postMessage(JSON.stringify({ event: "listening", id: 1, channel: "widget" }), "*");
      } catch (_) {}
    };
    document.getElementById("yt-wrap").appendChild(f);
    ytFrame = f;
  }

  // Infinite loop safeguard for local WAV audio element
  localAudio.loop = true;
  localAudio.addEventListener("ended", () => {
    if (!isMuted) {
      localAudio.currentTime = 0;
      localAudio.play().catch(() => {});
    }
  });

  // YouTube IFrame API state, unmute handoff, and infinite loop listener
  window.addEventListener("message", (ev) => {
    if (audioMode !== "youtube" || typeof ev.data !== "string" || !ev.data.startsWith("{")) return;
    try {
      const msg = JSON.parse(ev.data);
      if (msg.event === "onReady") {
        ytReady = true;
        postYT("setLoop", [true]);
        if (isMuted) postYT("mute");
        else if (audioUnlocked) playYTUnmuted();
        return;
      }
      if (msg.event === "onError") {
        ytError = msg.info;
        if (!isMuted) audioBanner.style.display = "block";
        return;
      }
      const info = msg.info;
      if (msg.event === "infoDelivery" && info && typeof info === "object") {
        if (typeof info.playerState === "number") ytPlaying = (info.playerState === 1);
        if (typeof info.muted === "boolean") ytMuted = info.muted;
        if (typeof info.currentTime === "number") ytTime = info.currentTime;
        if (ytPlaying && !ytMuted && !isMuted) {
          audioBanner.style.display = "none";
        }
      }
      if (msg.event === "onStateChange" && typeof info === "number") {
        ytPlaying = (info === 1);
        if (ytPlaying && !ytMuted && !isMuted) {
          audioBanner.style.display = "none";
        }
      }
      const isEnded = (msg.event === "onStateChange" && msg.info === 0)
        || (msg.event === "infoDelivery" && msg.info && msg.info.playerState === 0);
      if (isEnded && !isMuted) {
        postYT("setLoop", [true]);
        postYT("seekTo", [0, true]);
        postYT("playVideo");
      }
    } catch (_) {}
  });

  function applyAudio() {
    if (sfxBtn) {
      sfxBtn.textContent = sfxMuted ? "SFX: OFF" : "SFX: ON";
      sfxBtn.classList.toggle("active", !sfxMuted);
      sfxBtn.classList.toggle("muted", sfxMuted);
    }
    sfx.setMuted(sfxMuted);
    if (!sfxMuted && (audioUnlocked || sfxUnlocked)) sfx.unlock();
    if (audioMode === "local") {
      localAudio.loop = true;
      localAudio.volume = 0.58;
      localAudio.muted = isMuted;
      if (!isMuted && localAudio.paused) {
        localAudio.play().then(() => {
          ensureAnalyser();
          if (audioCtx && audioCtx.state === "suspended") audioCtx.resume().catch(() => {});
          sfx.unlock();
          audioBanner.style.display = "none";
        }).catch(() => { audioBanner.style.display = "block"; });
      }
    } else if (audioMode === "youtube") {
      if (isMuted) {
        postYT("mute");
        audioBanner.style.display = "none";
      } else if (audioUnlocked) {
        mountYT(true);
        playYTUnmuted();
      }
    }
  }

  window.unlockAudio = function() {
    audioUnlocked = true;
    if (audioMode === "local") {
      localAudio.loop = true;
      ensureAnalyser();
      if (audioCtx && audioCtx.state === "suspended") audioCtx.resume().catch(() => {});
      localAudio.muted = isMuted;
      localAudio.play().then(() => {
        audioBanner.style.display = "none";
      }).catch(() => {
        audioBanner.style.display = "block";
      });
    } else if (audioMode === "youtube") {
      mountYT(!isMuted);
      if (!isMuted) {
        audioBanner.style.display = "none";
        playYTUnmuted();
        setTimeout(() => { if (!isMuted && (!ytPlaying || ytMuted)) playYTUnmuted(); }, 300);
        setTimeout(() => { if (!isMuted && (!ytPlaying || ytMuted)) playYTUnmuted(); }, 850);
      }
    }
    sfx.unlock();
  };

  function sampleEQ(t) {
    if (isMuted) {
      for (let i = 0; i < 11; i++) eqLevels[i] += (0.08 - eqLevels[i]) * 0.25;
      return;
    }
    if (analyser && freqBins && !localAudio.paused) {
      analyser.getByteFrequencyData(freqBins);
      const edges = [1, 2, 4, 7, 11, 16, 23, 32, 44, 60, 82, 110];
      for (let i = 0; i < 11; i++) {
        let sum = 0, cnt = 0;
        for (let b = edges[i]; b < edges[i + 1] && b < freqBins.length; b++) {
          sum += freqBins[b]; cnt++;
        }
        const v = Math.min(1, Math.max(0.10, ((cnt ? sum / cnt : 0) / 220) * (1 + i * 0.08)));
        eqLevels[i] += (v - eqLevels[i]) * 0.38;
      }
      return;
    }
    for (let i = 0; i < 11; i++) {
      const u = i / 10;
      const v = Math.max(0.12, Math.min(0.96,
        (0.42 + 0.34 * Math.sin(t * 4.2 + u * 5.8) * Math.cos(t * 2.1 - u * 3.0) + 0.18 * Math.sin(t * 8.4 - u * 7.2)) * (1 - 0.22 * u)
      ));
      eqLevels[i] += (v - eqLevels[i]) * 0.28;
    }
  }

  // ---- Drawing Primitives ('07 Darkroom CV) ----
  function drawEdgeRails(t) {
    ctx.save();
    ctx.globalAlpha = 0.72;
    ctx.fillStyle = checkerPat;
    ctx.fillRect(0, 0, 8, H);
    ctx.fillRect(W - 8, 0, 8, H);
    ctx.globalAlpha = 1;
    const cols = ["#FF1E8A", "#00F0FF", "#CCFF00", "#9C4DFF", "#FFFFFF"];
    const step = Math.floor(t * 7);
    for (const bx of [12, W - 18]) {
      for (let k = 0; k < 3; k++) {
        let y = 14;
        for (let s = 0; s < 9 && y < H - 20; s++) {
          const sh = 18 + Math.floor(hash1(bx + k * 31 + s * 17 + step * 0.1) * 58);
          if (hash1(s * 13 + k + step) > 0.32) {
            ctx.fillStyle = cols[(s + k + step) % cols.length];
            ctx.fillRect(bx + k * 2, y, 1.5, sh);
          }
          y += sh + 14;
        }
      }
    }
    ctx.restore();
  }

  function drawIridescentBar(x, y, w, h) {
    const g = ctx.createLinearGradient(x, y, x + w, y);
    g.addColorStop(0, "#FF1E8A");
    g.addColorStop(0.45, "#CCFF00");
    g.addColorStop(1, "#00F0FF");
    ctx.fillStyle = g;
    ctx.fillRect(x, y, w, h);
  }

  function drawScene07Window(x, y, w, h, title, opts = {}) {
    const ghosts = opts.ghosts ?? 2;
    const dx = opts.dx ?? 16, dy = opts.dy ?? -14;
    const barH = opts.barH ?? 30;
    const pinkBar = opts.pinkBar ?? false;
    const amberBar = opts.amberBar ?? false;
    const checker = opts.checker ?? true;
    const rightTag = opts.rightTag ?? "";

    const gCols = ["#FF1E8A", "#00F0FF", "#FFFFFF"];
    for (let g = ghosts; g >= 1; g--) {
      const gx = x + g * dx, gy = y + g * dy;
      ctx.fillStyle = "rgba(0,0,0,0.22)"; ctx.fillRect(gx - 8, gy + 4, w + 16, h + 14);
      ctx.fillStyle = "rgba(8,9,15,0.93)"; ctx.fillRect(gx, gy, w, h);
      ctx.strokeStyle = gCols[(g - 1) % gCols.length];
      ctx.lineWidth = 1;
      ctx.strokeRect(gx + 0.5, gy + 0.5, w - 1, h - 1);
      ctx.fillStyle = "#FF1E8A";
      ctx.fillRect(gx + w - 20, gy + 6, 14, 14);
    }

    if (h > barH) {
      ctx.fillStyle = "rgba(0,0,0,0.14)"; ctx.fillRect(x - 22, y - 4, w + 44, h + 38);
      ctx.fillStyle = "rgba(0,0,0,0.22)"; ctx.fillRect(x - 13, y + 2, w + 26, h + 24);
      ctx.fillStyle = "rgba(0,0,0,0.34)"; ctx.fillRect(x - 6, y + 6, w + 12, h + 14);
    }
    ctx.fillStyle = "rgba(6,6,10,0.95)"; ctx.fillRect(x, y, w, h);

    const tg = ctx.createLinearGradient(x, y, x + w, y);
    if (pinkBar) {
      tg.addColorStop(0, "#FF1E8A"); tg.addColorStop(1, "#9E125A");
    } else if (amberBar) {
      tg.addColorStop(0, "#593B06"); tg.addColorStop(1, "#1C1A24");
    } else {
      tg.addColorStop(0, "#380F26"); tg.addColorStop(1, "#181428");
    }
    ctx.fillStyle = tg;
    ctx.fillRect(x + 1, y + 1, w - 2, barH - 1);

    ctx.fillStyle = pinkBar ? stripePatPink : stripePatDark;
    ctx.fillRect(x + 1, y + 1, w - 2, barH - 1);

    if (h > barH) drawIridescentBar(x + 1, y + barH, w - 2, 2);

    if (checker) {
      ctx.save();
      ctx.globalAlpha = 0.72;
      ctx.fillStyle = checkerPat;
      ctx.fillRect(x + 1, y + barH + 2, 8, h - barH - 3);
      ctx.restore();
    }

    ctx.strokeStyle = "#E8EEF8"; ctx.lineWidth = 1;
    ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);

    const icy = y + Math.floor((barH - 12) / 2);
    ctx.fillStyle = "#06060A"; ctx.fillRect(x + 10, icy, 12, 12);
    ctx.strokeStyle = "#FFFFFF"; ctx.strokeRect(x + 10.5, icy + 0.5, 11, 11);
    ctx.fillStyle = amberBar ? "#FFB800" : "#FF1E8A"; ctx.fillRect(x + 13, icy + 3, 6, 6);

    ctx.font = '700 12px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#FFFFFF";
    const bs = Math.max(14, barH - 10), by = y + Math.floor((barH - bs) / 2);
    const btnReserve = (bs + 4) * 3 + 22;
    ctx.fillText(title, x + 30, y + Math.floor(barH * 0.67), Math.max(40, w - btnReserve - 36));
    if (rightTag) {
      ctx.font = '400 10px "Cascadia Mono", Consolas, monospace';
      ctx.fillStyle = "rgba(234,240,248,0.85)";
      const rw = ctx.measureText(rightTag).width;
      ctx.fillText(rightTag, x + w - btnReserve - rw, y + Math.floor(barH * 0.65));
    }

    function drawControl(left, highlight, fill) {
      const rect = buttonRect(left, by, bs, bs);
      const hovered = opts.interactive && inRect(mouseX, mouseY, rect);
      ctx.fillStyle = hovered ? highlight : fill;
      ctx.fillRect(left, by, bs, bs);
      ctx.lineWidth = 1;
      ctx.strokeStyle = hovered ? "#FFFFFF" : "#C8D4E6";
      ctx.strokeRect(left + 0.5, by + 0.5, bs - 1, bs - 1);
      ctx.strokeStyle = ctx.fillStyle = hovered ? "#06060A" : "#FFFFFF";
      return rect;
    }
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

    return { ix: x + (checker ? 10 : 1), iy: y + barH + 2, iw: w - (checker ? 11 : 2), ih: h - barH - 3, winBtns: { min, max, close } };
  }

  function drawStar(cx, cy, r, col = "#FFFFFF") {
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
  }

  function drawAudioDeck(x, y, w, h, t) {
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
    ctx.fillText(`${mm}:${ss}`, x + 24, cy + 5);

    const tx = x + 88;
    ctx.font = '700 11px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#FFFFFF";
    ctx.fillText((isMuted ? "MUTED · " : "") + "RiveR - Solo", tx, y + (h >= 64 ? 22 : 17));
    if (h >= 64) {
      ctx.font = '400 10px "Cascadia Mono", Consolas, monospace';
      ctx.fillStyle = "#00F0FF";
      ctx.fillText(audioMode === "local" ? "44.1 kHz · LIVE WAV FFT" : "YOUTUBE STREAM · [M] MUTE", tx, y + 40);
    }

    // Scrubber
    const scY = y + (h >= 64 ? 54 : 28), scW = Math.min(165, Math.max(60, w - 275));
    ctx.fillStyle = "#202430"; ctx.fillRect(tx, scY, scW, 4);
    const prog = clamp01(sec / 208);
    ctx.fillStyle = "#FF1E8A"; ctx.fillRect(tx, scY, prog * scW, 4);
    ctx.fillStyle = "#FF1E8A"; ctx.fillRect(tx + prog * (scW - 12), scY - 2, 12, 8);
    ctx.strokeStyle = "#FFFFFF"; ctx.strokeRect(tx + prog * (scW - 12) + 0.5, scY - 1.5, 11, 7);

    // Real 11-band Rainbow EQ bars
    const eqX = x + w - 166;
    const eqMax = Math.max(18, h - 16);
    const eqBase = y + h - 8;
    const barG = ctx.createLinearGradient(0, eqBase, 0, eqBase - eqMax);
    barG.addColorStop(0, "#00F0FF");
    barG.addColorStop(0.52, "#CCFF00");
    barG.addColorStop(1, "#FF1E8A");
    ctx.fillStyle = isMuted ? "#5A657A" : barG;
    for (let i = 0; i < 11; i++) {
      const bh = Math.max(3, Math.round(eqLevels[i] * eqMax));
      ctx.fillRect(eqX + i * 7, eqBase - bh, 4, bh);
    }

    // Single authoritative [M] mute control inside the '07 Audio Deck
    const mbX = x + w - 72, mbY = cy - 10, mbW = 62, mbH = 20;
    audioMuteRect = { x0: mbX - 4, y0: mbY - 4, x1: mbX + mbW + 4, y1: mbY + mbH + 4 };
    const muteHov = mouseX >= audioMuteRect.x0 && mouseX <= audioMuteRect.x1 && mouseY >= audioMuteRect.y0 && mouseY <= audioMuteRect.y1;
    ctx.fillStyle = muteHov ? (isMuted ? "#1B2236" : "#FF1E8A") : "#10131F";
    ctx.fillRect(mbX, mbY, mbW, mbH);
    ctx.strokeStyle = muteHov ? "#FFFFFF" : (isMuted ? "#6E7A90" : "#FF1E8A");
    ctx.strokeRect(mbX + 0.5, mbY + 0.5, mbW - 1, mbH - 1);
    ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = muteHov && !isMuted ? "#06060A" : (isMuted ? "#8A96AC" : "#FFFFFF");
    ctx.fillText(isMuted ? "[M] OFF" : "[M] ON", x + w - 60, cy + 4);
  }

  function drawCvBox(x0, y0, x1, y1, col, corner, rgbSplit, topLbl, botLbl, clipRect = null) {
    const cl = Math.max(4, Math.min(corner, (x1 - x0) / 2, (y1 - y0) / 2));
    const drawBr = (ox, oy, c, lw) => {
      ctx.strokeStyle = c; ctx.lineWidth = lw;
      const a0 = x0 + ox, b0 = y0 + oy, a1 = x1 + ox, b1 = y1 + oy;
      ctx.beginPath();
      ctx.moveTo(a0, b0 + cl); ctx.lineTo(a0, b0); ctx.lineTo(a0 + cl, b0);
      ctx.moveTo(a1 - cl, b0); ctx.lineTo(a1, b0); ctx.lineTo(a1, b0 + cl);
      ctx.moveTo(a0, b1 - cl); ctx.lineTo(a0, b1); ctx.lineTo(a0 + cl, b1);
      ctx.moveTo(a1 - cl, b1); ctx.lineTo(a1, b1); ctx.lineTo(a1, b1 - cl);
      ctx.stroke();
    };
    if (rgbSplit) {
      drawBr(-2, 0, "rgba(255,30,138,0.85)", 2);
      drawBr(2, 0, "rgba(0,240,255,0.85)", 2);
    }
    ctx.strokeStyle = col; ctx.globalAlpha = 0.35; ctx.lineWidth = 1;
    ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
    ctx.globalAlpha = 1;
    drawBr(0, 0, col, rgbSplit ? 2 : 1.5);

    const minX = clipRect ? clipRect.x + 4 : 4;
    const maxX = clipRect ? clipRect.x + clipRect.w - 4 : W - 4;
    const minY = clipRect ? clipRect.y + 4 : 4;
    const maxY = clipRect ? clipRect.y + clipRect.h - 4 : H - 4;

    ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
    if (topLbl) {
      const tw = ctx.measureText(topLbl).width + 12;
      const lx = Math.max(minX, Math.min(maxX - tw, x0));
      let ly = y0 - 20;
      if (ly < minY) {
        ly = (!botLbl && y1 + 21 <= maxY) ? (y1 + 4) : Math.min(maxY - 17, Math.max(minY, y0 + 4));
      }
      ctx.fillStyle = "rgba(6,7,12,0.92)"; ctx.fillRect(lx, ly, tw, 17);
      ctx.strokeStyle = col; ctx.lineWidth = 1; ctx.strokeRect(lx + 0.5, ly + 0.5, tw - 1, 16);
      ctx.fillStyle = col; ctx.fillText(topLbl, lx + 6, ly + 12);
    }
    if (botLbl) {
      const tw = ctx.measureText(botLbl).width + 12;
      const lx = Math.max(minX, Math.min(maxX - tw, x0));
      const ly = Math.max(minY, Math.min(maxY - 17, y1 + 4));
      ctx.fillStyle = "rgba(6,7,12,0.92)"; ctx.fillRect(lx, ly, tw, 17);
      ctx.strokeStyle = col; ctx.lineWidth = 1; ctx.strokeRect(lx + 0.5, ly + 0.5, tw - 1, 16);
      ctx.fillStyle = "#FFFFFF"; ctx.fillText(botLbl, lx + 6, ly + 12);
    }
  }

  function drawNarrativeRibbon(x, y, w, h, step, headline, plain, accent, dismissible = false) {
    ctx.fillStyle = "rgba(6,7,13,0.92)";
    ctx.fillRect(x, y, w, h);
    ctx.strokeStyle = accent; ctx.lineWidth = 1;
    ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);
    ctx.fillStyle = accent; ctx.fillRect(x, y, 4, h);

    ctx.fillStyle = accent; ctx.fillRect(x + 12, y + 6, 72, 17);
    ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#06060A"; ctx.fillText(`STEP ${step}/4`, x + 21, y + 18);

    ctx.font = '700 11px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#FFFFFF"; ctx.fillText(headline, x + 94, y + 18, w - 236);

    for (let i = 0; i < 4; i++) {
      ctx.fillStyle = i < step ? accent : "#2A3042";
      ctx.fillRect(x + w - (dismissible ? 132 : 108) + i * 24, y + 12, 20, 4);
    }

    ctx.font = '400 13px "Segoe UI", system-ui, sans-serif';
    ctx.fillStyle = "#E8EEF8"; ctx.fillText(plain, x + 14, y + 39, w - 28);
    if (dismissible) {
      ctx.strokeStyle = accent; ctx.strokeRect(x + w - 25.5, y + 5.5, 18, 18);
      ctx.font = '700 15px "Segoe UI", sans-serif';
      ctx.fillText("×", x + w - 22, y + 20);
    }
  }

  function drawProbBar(x, y, w, val, active, vetoed, h = 6) {
    ctx.fillStyle = "#181C2A"; ctx.fillRect(x, y, w, h);
    const fw = Math.max(2, Math.round(w * clamp01(val)));
    if (active) {
      const g = ctx.createLinearGradient(x, y, x + fw, y);
      g.addColorStop(0, "#FF1E8A"); g.addColorStop(1, "#00F0FF");
      ctx.fillStyle = g; ctx.fillRect(x, y, fw, h);
      ctx.fillStyle = "#FFFFFF"; ctx.fillRect(x + fw, y - 1, 1.5, h + 2);
    } else {
      ctx.fillStyle = vetoed ? "#FF1E8A" : "#748098";
      ctx.fillRect(x, y, fw, h);
    }
    ctx.fillStyle = "#FF1E8A"; ctx.fillRect(x + Math.round(w * 0.5), y - 3, 1.5, h + 6);
  }

  function drawBayerCurtain(x, y, w, h, reveal) {
    if (reveal >= 0.99) return;
    const cutY = Math.floor(y + reveal * h);
    const bandH = 48;
    const solidY = Math.min(y + h, cutY + bandH);
    if (solidY < y + h) {
      ctx.fillStyle = "#06060A";
      ctx.fillRect(x, solidY, w, (y + h) - solidY);
    }
    const steps = bayerPats.length;
    const stepH = bandH / steps;
    for (let s = 0; s < steps; s++) {
      const by0 = Math.max(y, Math.floor(cutY + s * stepH));
      const by1 = Math.min(y + h, Math.ceil(cutY + (s + 1) * stepH));
      if (by1 <= by0) continue;
      ctx.fillStyle = bayerPats[s];
      ctx.fillRect(x, by0, w, by1 - by0);
    }
  }

  function drawTruncationBanner(x, y, w, stopReason) {
    const reasonTxt = String(stopReason || "truncated").replace(/[_-]+/g, " ").toUpperCase();
    const label = `PARTIAL RESULTS · ${reasonTxt}`;
    ctx.save();
    ctx.fillStyle = "rgba(42, 27, 4, 0.94)";
    ctx.fillRect(x, y, w, 24);
    ctx.strokeStyle = "#FFB800";
    ctx.lineWidth = 1.2;
    ctx.strokeRect(x + 0.5, y + 0.5, w - 1, 23);
    ctx.fillStyle = "#FFB800";
    ctx.fillRect(x, y, 4, 24);
    ctx.font = '700 10.5px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#FFB800";
    ctx.fillText(label, x + 12, y + 16, w - 24);
    ctx.restore();
  }

  // ---- Live Visual Hunt Studio State (60 FPS SSE + Arrangement + Whip-Snap) ----
  let huntMode = "logo";
  let activeEventSource = null;

  const whip = {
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
  };

  const hunt = {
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
    isRecordedDemo: false,
    isOffline: false,
    isReplay: false,
    model: "",
    proposals: 0,
    mode: "find_all",
    viewMode: "inspect",
    sortMode: "x",
    arrangeIsolate: true,
    activeCatFilter: -1,
    arrangePage: 0,
    arrangeEnterAt: 0,
    autoArrangeOnDone: false,
    query: "",
    wave: 0,
    stepNum: 1,
    stageHead: "RADAR SWEEP · INITIALIZING",
    storyLine: "Warming up Jev System One visual hunt...",
    status: "running",
    epistemicStatus: "",
    decision: "",
    error: "",
    truncated: false,
    stopReason: null,
    comparative: null,
    whereRouting: null,
    maxDistance: null,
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
    categoryCounts: {},
    selectedMatchIdx: 0,
    selectedVetoIdx: -1,
    showVetoes: true,
    vetoTargets: [],
    rankedVetoes: [],
    requests: 0,
    tokens: null,
    costUsd: null,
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
    cardHoverLift: {},
    lastHoveredCardIdx: -1,
  };

  // Matches pyramid.py's exact _CLAUSE_PREFIXES so modifier clauses stay Find One!
  const CLAUSE_PREFIXES = [
    "and ", "or ", "but ", "with ", "without ",
    "wearing ", "holding ", "carrying ", "standing ", "sitting ",
    "near ", "next to ", "in ", "on ", "under ",
    "who ", "that ", "which ",
  ];

  function parseClientQueries(raw) {
    const stripped = String(raw || "").trim().replace(/\s+/g, " ");
    if (!stripped) return [];
    const parts = stripped.split(",").map(p => p.trim().replace(/\s+/g, " ")).filter(Boolean);
    if (!parts.length) return [];
    if (parts.length >= 2 && parts.slice(1).some(p => {
      const low = p.toLowerCase();
      return CLAUSE_PREFIXES.some(pref => low.startsWith(pref));
    })) {
      return [stripped];
    }
    const out = [];
    const seen = new Set();
    for (const clean of parts) {
      const k = clean.toLowerCase();
      if (seen.has(k)) continue;
      seen.add(k);
      out.push(clean);
    }
    return out;
  }

  function formatCliLabel(mode) {
    if (mode === "logo") return "finder.py <board> <reference>";
    if (mode === "find_all") return "finder.py --find --all";
    return "finder.py --find";
  }

  function ensureCategorySlot(idx, name) {
    const cIdx = Math.max(0, Number(idx) || 0);
    const label = String(name || `target #${cIdx + 1}`).trim();
    let found = hunt.categories.find(c => c.index === cIdx);
    if (!found) {
      found = { index: cIdx, query: label, status: "running", count: 0, matches: [] };
      hunt.categories.push(found);
      hunt.categories.sort((a, b) => a.index - b.index);
    } else if (label && !found.query) {
      found.query = label;
    }
    return found;
  }

  function syncCategoriesFromMatches() {
    if (hunt.categories.length === 0) {
      const qList = parseClientQueries(hunt.query);
      if (qList.length > 0) {
        qList.forEach((q, i) => ensureCategorySlot(i, q));
      } else if (hunt.matches.length > 0) {
        ensureCategorySlot(0, hunt.query || "matches");
      }
    }
    for (const c of hunt.categories) {
      c.matches = [];
      c.count = 0;
    }
    for (const m of hunt.matches) {
      const cIdx = Number(m.category_index ?? 0);
      const slot = ensureCategorySlot(cIdx, m.category || hunt.query || "matches");
      m.category = slot.query;
      m.category_index = slot.index;
      slot.matches.push(m);
      slot.count = slot.matches.length;
      slot.status = (hunt.isOffline || hunt.epistemicStatus === "proposal") ? "proposal" : "found";
    }
    const counts = {};
    for (const c of hunt.categories) {
      counts[c.query] = c.count;
      if (hunt.done && c.count === 0) c.status = "uncertain";
    }
    hunt.categoryCounts = counts;
  }

  const EPISTEMIC_STATUSES = new Set(["verified", "proposal", "ambiguous", "no_match", "partial", "failed"]);
  const LEGACY_EPISTEMIC_ALIASES = {
    verified_match: "verified",
    abstained: "no_match",
    incomplete: "partial",
  };
  const FAILED_STATUSES = new Set(["failed", "error", "cancelled", "canceled"]);
  const AMBIGUOUS_DECISIONS = new Set(["ambiguous_rank", "ambiguous_match"]);
  const RANK_DECISIONS = new Set([
    "verified_rank",
    "verified_comparative",
    "clear_pair",
    "ambiguous_rank",
    "comparative_veto",
  ]);
  function normalizeEpistemicStatus(value, fallback = "") {
    const raw = String(value ?? "").trim().toLowerCase();
    if (!raw) return fallback;
    if (EPISTEMIC_STATUSES.has(raw)) return raw;
    if (Object.prototype.hasOwnProperty.call(LEGACY_EPISTEMIC_ALIASES, raw)) {
      return LEGACY_EPISTEMIC_ALIASES[raw];
    }
    return fallback || "no_match";
  }

  function isRankDecision(val) {
    return RANK_DECISIONS.has(String(val ?? "").trim().toLowerCase());
  }

  function isRankMatchKind(val) {
    const k = String(val ?? "").trim().toLowerCase();
    return k === "rank" || k === "logo_rank";
  }

  function isRankCheckOrItem(item) {
    if (!item || typeof item !== "object") return false;
    return (
      isRankMatchKind(item.match_kind) ||
      isRankMatchKind(item.matchKind) ||
      item.verificationMethod === "logo_rank" ||
      item.verification_method === "logo_rank" ||
      isRankDecision(item.decision) ||
      String(item.mode ?? "").trim().toLowerCase() === "rank"
    );
  }

  function classifyEpistemicStatus(ev, fallbackOffline = false) {
    if (!ev || typeof ev !== "object") return "no_match";
    const status = String(ev.status ?? "").trim().toLowerCase();
    const decision = String(ev.decision ?? "").trim().toLowerCase();
    const mode = String(ev.mode ?? "").trim().toLowerCase();
    const reqMode = String(ev.requested_mode ?? "").trim().toLowerCase();
    const explicitEpi = normalizeEpistemicStatus(ev.epistemic_status, "");

    if (
      FAILED_STATUSES.has(status) ||
      FAILED_STATUSES.has(decision) ||
      Boolean(ev.error) ||
      Boolean(ev.cancelled) ||
      Boolean(ev.canceled) ||
      explicitEpi === "failed"
    ) {
      return "failed";
    }

    const cats = Array.isArray(ev.categories) ? ev.categories : [];
    const hasMatches = Array.isArray(ev.matches) && ev.matches.length > 0;
    const hasBox = Array.isArray(ev.box_xywh) && ev.box_xywh.length === 4;
    const hasCatMatches = cats.some(c => c && (
      (Array.isArray(c.matches) && c.matches.length > 0) ||
      (Array.isArray(c.box_xywh) && c.box_xywh.length === 4)
    ));
    const hasHit = hasMatches || hasBox || hasCatMatches || Number(ev.match_count || 0) > 0;

    const isOff = Boolean(ev.offline ?? fallbackOffline) || mode === "offline" || reqMode === "offline";
    if (status === "proposal" || isOff || explicitEpi === "proposal") {
      if (hasHit && !["uncertain", "no_candidates", "no_match", "abstained"].includes(status)) {
        return "proposal";
      }
      return "no_match";
    }

    const catTrunc = cats.some(c => c && Boolean(c.truncated));
    if (Boolean(ev.truncated) || catTrunc || explicitEpi === "partial") {
      return "partial";
    }

    if (AMBIGUOUS_DECISIONS.has(decision) || status === "ambiguous" || explicitEpi === "ambiguous") {
      return "ambiguous";
    }

    if ((status === "found" || (!status && (!explicitEpi || explicitEpi === "verified"))) && hasHit) {
      return "verified";
    }

    if (!status && explicitEpi) {
      return explicitEpi;
    }

    return "no_match";
  }

  function currentEpistemicStatus() {
    const stored = normalizeEpistemicStatus(hunt.epistemicStatus, "");
    if (hunt.running && !hunt.done) {
      if (hunt.isOffline || stored === "proposal") return "proposal";
      return "";
    }
    if (!hunt.done) return stored;
    if (stored) return stored;
    return classifyEpistemicStatus({
      status: hunt.status,
      decision: hunt.decision,
      error: hunt.error,
      offline: hunt.isOffline,
      truncated: hunt.truncated,
      matches: hunt.matches,
      categories: hunt.categories,
    }, hunt.isOffline);
  }

  function isProposalMatchOrState(item) {
    if (isProposalState()) return true;
    if (!item || typeof item !== "object") return false;
    const k = String(item.match_kind ?? "").trim().toLowerCase();
    return k === "proposal" || k === "offline_proposal" || normalizeEpistemicStatus(item.epistemic_status, "") === "proposal";
  }

  function hasExplicitCausalProof(item) {
    if (!item || typeof item !== "object") return false;
    if (hunt.isOffline || isProposalMatchOrState(item) || isRankCheckOrItem(item)) return false;
    const hide = item.hidden;
    const drop = item.causal_drop !== undefined ? item.causal_drop : item.causalDrop;
    return (
      hide !== null &&
      hide !== undefined &&
      Number.isFinite(Number(hide)) &&
      drop !== null &&
      drop !== undefined &&
      Number.isFinite(Number(drop))
    );
  }

  function isRankWorkflow() {
    if (hunt.checks.some(isRankCheckOrItem) || hunt.matches.some(isRankCheckOrItem)) return true;
    return hunt.mode === "logo" && !hunt.isOffline && !hunt.checks.some(hasExplicitCausalProof);
  }

  function formatTokensUpper(tok) {
    return tok != null && Number.isFinite(Number(tok)) ? `${Number(tok).toLocaleString()} TOK` : "— TOK";
  }

  function formatTokensLower(tok) {
    return tok != null && Number.isFinite(Number(tok)) ? `${Number(tok).toLocaleString()} tok` : "— tok";
  }

  function formatCostUsd(cost) {
    return cost != null && Number.isFinite(Number(cost)) ? `$${Number(cost).toFixed(6)}` : "$—";
  }

  function inspectionItems() {
    return hunt.alternatives.length ? hunt.alternatives : hunt.matches;
  }

  function isProposalState() {
    const normEpi = currentEpistemicStatus();
    if (normEpi === "failed") return false;
    return hunt.matches.length > 0 && (
      hunt.isOffline || normEpi === "proposal" || hunt.status === "proposal"
    );
  }

  function getFilteredMatches(applySort = true) {
    const list = [];
    const items = inspectionItems();
    for (let i = 0; i < items.length; i++) {
      const m = items[i];
      const cIdx = Number(m.category_index ?? 0);
      if (hunt.activeCatFilter >= 0 && cIdx !== hunt.activeCatFilter) continue;
      list.push({ m, origIdx: i });
    }
    if (applySort) {
      if (hunt.sortMode === "x") {
        list.sort((a, b) => {
          const ax = a.m.center_xy ? a.m.center_xy[0] : (a.m.box_xywh[0] + a.m.box_xywh[2] * 0.5);
          const bx = b.m.center_xy ? b.m.center_xy[0] : (b.m.box_xywh[0] + b.m.box_xywh[2] * 0.5);
          if (Math.abs(ax - bx) > 2) return ax - bx;
          const ay = a.m.center_xy ? a.m.center_xy[1] : a.m.box_xywh[1];
          const by = b.m.center_xy ? b.m.center_xy[1] : b.m.box_xywh[1];
          return ay - by;
        });
      } else if (hunt.sortMode === "category") {
        list.sort((a, b) => {
          const dc = (a.m.category_index ?? 0) - (b.m.category_index ?? 0);
          if (dc !== 0) return dc;
          const ax = a.m.center_xy ? a.m.center_xy[0] : a.m.box_xywh[0];
          const bx = b.m.center_xy ? b.m.center_xy[0] : b.m.box_xywh[0];
          return ax - bx;
        });
      } else {
        list.sort((a, b) => Number(b.m.score ?? 0) - Number(a.m.score ?? 0));
      }
    }
    return list;
  }

  const LOUPE_HOLD_MS = 700;

  function queueHotspot(box, score, nowS) {
    if (hunt.matches.length || score < 0.45 || !Array.isArray(box) || box.length !== 4) return;
    const pending = hunt.pendingLoupeFocus;
    if (!pending || score >= pending.score || nowS - pending.addedAt >= 1.8) {
      hunt.pendingLoupeFocus = { box, score, addedAt: nowS };
    }
  }

  function advanceLoupe(nowS) {
    const next = hunt.pendingLoupeFocus;
    if (!next || hunt.selectedVetoIdx >= 0 || nowS < hunt.loupeHoldUntil) return;
    const current = hunt.loupeFocus;
    if (next.matchIdx == null) {
      if (nowS - next.addedAt >= 1.8) {
        hunt.pendingLoupeFocus = null;
        return;
      }
      if (current && current.score >= next.score && nowS - current.addedAt < 1.8) return;
    } else {
      hunt.selectedMatchIdx = next.matchIdx;
    }
    hunt.pendingLoupeFocus = null;
    hunt.loupeFocus = next;
    hunt.loupeFade = 0.20;
    hunt.loupeRevealAt = nowS;
    hunt.loupeHoldUntil = nowS + LOUPE_HOLD_MS / 1000;
    whip.locked = false;
  }

  function triggerCameraWhip(origIdx, dirHint = 0, mode = "whip") {
    const target = inspectionItems()[origIdx];
    if (!target || !Array.isArray(target.box_xywh)) return;
    hunt.selectedVetoIdx = -1;
    hunt.selectedMatchIdx = origIdx;
    snapToBox(target.box_xywh, catColor(target.category_index ?? 0), dirHint, mode);
  }

  function snapToBox(box, accent, dirHint = 0, mode = "whip") {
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
    hunt.loupeFocus = { box, matchIdx: hunt.selectedMatchIdx };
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
  }

  function updateCameraWhip(dt) {
    whip.elapsed += dt;
    const u = clamp01(whip.elapsed / whip.duration);
    const e = easeWhip(u);
    hunt.camFx = whip.startFx + (whip.endFx - whip.startFx) * e;
    hunt.camFy = whip.startFy + (whip.endFy - whip.startFy) * e;
    hunt.camZoom = whip.startZoom + (whip.endZoom - whip.startZoom) * e;
    whip.velNorm = 1 - e;
    whip.lockPulse = Math.max(0, 1 - Math.abs(u - 0.8) * 5);
    if (u === 1) {
      whip.active = false;
      hunt.camFx = whip.endFx;
      hunt.camFy = whip.endFy;
      hunt.camZoom = whip.endZoom;
    }
  }

  function stepWhipInspect(dir) {
    const nav = getFilteredMatches(true);
    if (!nav.length) {
      if (hunt.selectedVetoIdx < 0) return false;
      clearVetoSelection();
      return true;
    }
    if (nav.length === 1 && hunt.selectedVetoIdx < 0) return false;
    let pos = nav.findIndex(item => item.origIdx === hunt.selectedMatchIdx);
    if (pos < 0) pos = 0;
    const nextPos = (pos + dir + nav.length) % nav.length;
    triggerCameraWhip(nav[nextPos].origIdx, dir, "whip");
    return true;
  }

  function diveIntoMatch(origIdx) {
    hunt.viewMode = "inspect";
    hunt.lastHoveredCardIdx = -1;
    if (inspectionItems()[origIdx]) triggerCameraWhip(origIdx, 0, "dive");
    else clearVetoSelection();
    updateDockButtons();
  }

  function clearVetoSelection() {
    if (hunt.selectedVetoIdx < 0) return;
    hunt.selectedVetoIdx = -1;
    hunt.loupeFocus = null;
    whip.active = whip.locked = false;
    if (inspectionItems().length) triggerCameraWhip(hunt.selectedMatchIdx);
  }

  function enterArrangeMode() {
    hunt.viewMode = "arrange";
    hunt.arrangeEnterAt = performance.now() / 1000;
    hunt.lastHoveredCardIdx = -1;
    whip.active = false;
    whip.velNorm = 0;
    whip.lockPulse = 0;
    updateDockButtons();
  }

  function cycleSortMode() {
    const order = ["x", "category", "score"];
    const next = order[(order.indexOf(hunt.sortMode) + 1) % order.length];
    hunt.sortMode = next;
    hunt.arrangePage = 0;
  }

  function toggleArrangeIsolate() {
    hunt.arrangeIsolate = !hunt.arrangeIsolate;
    updateDockButtons();
    sfx.shutterClick(hunt.arrangeIsolate);
  }

  function cycleCategoryFilter(dir) {
    const n = hunt.categories.length;
    if (n === 0) return;
    const total = n + 1;
    const cur = hunt.activeCatFilter + 1;
    const nxt = (cur + dir + total) % total;
    hunt.activeCatFilter = nxt - 1;
    hunt.arrangePage = 0;
  }

  function resetHuntState(opts = {}) {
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
    hunt.isRecordedDemo = Boolean(opts.isRecordedDemo ?? opts.isDemo);
    hunt.isOffline = Boolean(opts.isOffline);
    hunt.isReplay = Boolean(opts.isReplay);
    hunt.model = String(opts.model || (hunt.isOffline ? "offline" : ""));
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
      ? `Replaying saved run for "${hunt.query}"...`
      : (hunt.isDemo
        ? "0-key multi-category demo: watching neon tiles, gray IOR masks, and causal erase live!"
        : (hunt.isOffline
          ? "Running local Rust + OpenCV proposal scan (no Jev verification)..."
          : `Launching jev-1.16.0 hunt for "${hunt.query}"...`));
    hunt.status = "running";
    hunt.epistemicStatus = "";
    hunt.decision = "";
    hunt.error = "";
    hunt.truncated = false;
    hunt.stopReason = null;
    hunt.comparative = null;
    hunt.whereRouting = null;
    hunt.maxDistance = null;
    hunt.tiles = [];
    hunt.tileCount = hunt.hotCount = 0;
    hunt.iorMasks.clear();
    hunt.refineCount = 0;
    hunt.checks = [];
    hunt.matches = [];
    hunt.alternatives = [];
    hunt.categories = [];
    hunt.categoryCounts = {};
    hunt.selectedMatchIdx = 0;
    hunt.selectedVetoIdx = -1;
    hunt.showVetoes = true;
    hunt.vetoTargets = [];
    hunt.rankedVetoes = [];
    hunt.requests = 0;
    hunt.tokens = null;
    hunt.costUsd = null;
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
    hunt.cardHoverLift = {};
    hunt.lastHoveredCardIdx = -1;
    whip.active = false;
    whip.velNorm = 0;
    whip.lockPulse = 0;
    window.__jevHuntEvents = 0;
    if (btnCancelHunt) btnCancelHunt.style.display = (!hunt.isReplay) ? "block" : "none";
  }

  function finishHunt(nowS) {
    hunt.running = false;
    hunt.done = true;
    hunt.doneAt = nowS;
    hunt.finishedElapsedMs = Math.max(0, nowS * 1000 - hunt.startedAt);
    hunt.pendingLoupeFocus = null;
    hunt.loupeFade = 0.20;
    if (btnCancelHunt) btnCancelHunt.style.display = "none";
  }

  function ribbonAlpha(nowS) {
    if (hunt.ribbonDismissed) return 0;
    if (hunt.running) return 1;
    if (!hunt.done || nowS >= hunt.doneAt + 3.2) return 0;
    return clamp01(1 - (nowS - hunt.doneAt - 2.6) / 0.6);
  }

  function formatDuration(ms) {
    if (ms < 1000) return Math.round(ms) + " ms";
    return (ms / 1000).toFixed(ms < 10000 ? 2 : 1) + " s";
  }

  function speedText(nowMs = performance.now()) {
    return formatDuration(hunt.running ? nowMs - hunt.startedAt
      : (hunt.searchMs > 0 ? hunt.searchMs : hunt.finishedElapsedMs));
  }

  function noResultReason(decision) {
    if (hunt.isOffline) return "No local logo proposals matched this image.";
    switch (decision) {
      case "ambiguous_match":
      case "ambiguous_rank":
        return "Several locations passed. No single winner.";
      case "comparative_veto":
        return "Comparative verification vetoed close lookalikes (insufficient margin vs none).";
      case "decoy_veto":
        return "A candidate passed masking but failed identity.";
      case "overlap_veto":
        return "The candidate boxes failed a location check.";
      case "causal_veto":
        return "The visible and masked scores failed verification.";
      default:
        return "No candidate cleared all checks.";
    }
  }

  function matchAudit(m) {
    return {
      identity_choice: m.identity_choice ?? null,
      centered_identity_choice: m.centered_identity_choice ?? null,
      identity_exact_prob: m.identity_exact_prob == null ? null : Number(m.identity_exact_prob),
      identity_score: m.identity_score == null ? null : Number(m.identity_score),
      identity_score_mad_conf: m.identity_score_mad_conf == null ? null : Number(m.identity_score_mad_conf),
      identity_passed: m.identity_passed ?? null,
      verificationMethod: String(m.verification_method || "causal_erase"),
      relocations: Array.isArray(m.relocations) ? m.relocations : [],
      rank: m.rank == null ? null : Number(m.rank),
      stroke_distance: m.stroke_distance == null ? null : Number(m.stroke_distance),
      eligible_score: m.eligible_score == null ? null : Number(m.eligible_score),
      visual_context_score: m.visual_context_score == null ? null : Number(m.visual_context_score),
      position_score: m.position_score == null ? null : Number(m.position_score),
      position: m.position ?? null,
    };
  }

  function matchAuditLabel(m, precision = 1) {
    if (m.verificationMethod === "relocated") {
      const details = m.relocations.filter(r => Number.isFinite(r?.detail))
        .map(r => `${Math.round(r.detail * 100)}%`).join(" / ");
      return details ? "RELOCATED · DETAIL " + details : "RELOCATED";
    }
    return [
      m.identity_exact_prob != null ? `EXACT ${Math.round(m.identity_exact_prob * 100)}%` : "",
      m.identity_score != null ? `${m.identity_score.toFixed(precision)}/3` : "",
    ].filter(Boolean).join(" · ");
  }

  function failedCheckLines(check) {
    const values = {
      subject: check.identity_subject,
      attributes: check.identity_literal,
      pattern: check.identity_pattern,
      where_filter: check.eligible_score,
    };
    const failures = (check.rejection_reasons || []).map(reason => {
      if (reason === "stroke_distance" && check.stroke_distance != null) {
        const md = check.max_distance ?? hunt.maxDistance;
        return md != null
          ? `STROKE ${check.stroke_distance.toFixed(2)}px > ${Number(md).toFixed(1)}px`
          : `STROKE ${check.stroke_distance.toFixed(2)}px`;
      }
      const value = values[reason];
      const label = String(reason).replace(/[_-]+/g, " ").toUpperCase();
      return label + (typeof value === "number" ? ` ${Math.round(value * 100)}%` : "");
    });
    if (!failures.length) {
      if (check.identity_passed === false) failures.push("IDENTITY");
      if (check.causal_passed === false) failures.push("MASK TEST");
    }
    const lines = [];
    for (const failure of failures) {
      if (!lines.length) lines.push("FAILED · " + failure);
      else if (lines.at(-1).length + failure.length > 45) lines.push(failure);
      else lines[lines.length - 1] += " · " + failure;
    }
    return lines;
  }

  function rankVetoDescriptor(veto) {
    const reasons = Array.isArray(veto.rejection_reasons) ? veto.rejection_reasons : [];
    const maxD = veto.max_distance ?? hunt.maxDistance;
    const strokeFailed = reasons.includes("stroke_distance")
      || (veto.stroke_distance != null && maxD != null && veto.stroke_distance > Number(maxD));
    const whereFailed = reasons.includes("where_filter")
      || (veto.eligible_score != null && veto.eligible_score <= 0.5);
    const compFailed = reasons.includes("comparative_veto") || hunt.decision === "comparative_veto";
    const winner = hunt.matches.length > 0 ? hunt.matches[0] : null;
    if (strokeFailed) {
      return {
        tag: "STROKE VETO",
        pill: `RANK · ${Math.round(veto.score * 100)}% STROKE VETO`,
      };
    }
    if (whereFailed) {
      return {
        tag: "WHERE VETO",
        pill: `RANK · ${Math.round(veto.score * 100)}% WHERE VETO`,
      };
    }
    if (compFailed) {
      return {
        tag: "COMP VETO",
        pill: `RANK · ${Math.round(veto.score * 100)}% COMP VETO`,
      };
    }
    if (!winner) {
      return {
        tag: "NOT VERIFIED",
        pill: `RANK · ${Math.round(veto.score * 100)}% UNVERIFIED`,
      };
    }
    if (veto.score >= Number(winner.score ?? 0)) {
      return {
        tag: "NOT SELECTED",
        pill: `RANK · ${Math.round(veto.score * 100)}% NOT SELECTED`,
      };
    }
    return {
      tag: "OUTRANKED",
      pill: `RANK · ${Math.round(veto.score * 100)}% RUNNER-UP`,
    };
  }

  function handleHuntEvent(ev) {
    const nowS = performance.now() / 1000;
    window.__jevHuntEvents = (window.__jevHuntEvents || 0) + 1;
    if (!ev || typeof ev !== "object") return;
    const kind = ev.type;
    if (kind === "init") {
      hunt.mode = ev.mode || hunt.mode;
      hunt.isDemo = Boolean(ev.demo ?? hunt.isDemo);
      hunt.isRecordedDemo = Boolean(
        ev.recorded === true ||
        ev.preset === "toys_batch" ||
        (hunt.isDemo && ev.recorded !== false && !ev.synthetic_demo)
      );
      hunt.isOffline = Boolean(ev.offline ?? hunt.isOffline);
      if (ev.model) hunt.model = String(ev.model);
      else if (hunt.isOffline) hunt.model = "offline";
      if (ev.query) hunt.query = ev.query;
      if (Array.isArray(ev.categories)) {
        ev.categories.forEach((q, idx) => {
          if (typeof q === "string") ensureCategorySlot(idx, q);
          else if (q && typeof q === "object") ensureCategorySlot(q.index ?? idx, q.query);
        });
      }
      if (Array.isArray(ev.size_wh) && ev.size_wh.length === 2) {
        hunt.boardW = Number(ev.size_wh[0]) || hunt.boardW;
        hunt.boardH = Number(ev.size_wh[1]) || hunt.boardH;
        hunt.camFx = hunt.boardW * 0.5;
        hunt.camFy = hunt.boardH * 0.5;
      }
      hunt.stepNum = 1;
      hunt.stageHead = ev.stage_label || "WAVE 1 · NEON RADAR TILE SWEEP";
      hunt.storyLine = hunt.isOffline
        ? "Scanning local Rust + OpenCV proposals — live Jev verification is off."
        : "Sweeping overlapping native-res tiles — hot hits light up per category, cold zones fade out.";
    } else if (kind === "category_start") {
      ensureCategorySlot(ev.category_index ?? 0, ev.category);
    } else if (kind === "category_done") {
      const slot = ensureCategorySlot(ev.category_index ?? 0, ev.category);
      slot.count = Number(ev.count ?? slot.matches.length);
      slot.status = slot.count > 0 ? (hunt.isOffline ? "proposal" : "found") : "uncertain";
      hunt.categoryCounts[slot.query] = slot.count;
    } else if (kind === "offline_proposal") {
      hunt.isOffline = true;
      hunt.model = "offline";
      hunt.epistemicStatus = "proposal";
      hunt.wave = 1;
      hunt.stepNum = 2;
      const box = ev.box_xywh;
      const sc = Number(ev.score ?? ev.correlation ?? 0);
      if (ev.proposals !== undefined) hunt.proposals = Number(ev.proposals || 0);
      if (Array.isArray(box) && box.length === 4) {
        const cName = ev.category || hunt.query;
        if (cName) ensureCategorySlot(0, cName);
        hunt.matches = [{
          box_xywh: box,
          center_xy: [Math.round(box[0] + box[2] / 2), Math.round(box[1] + box[3] / 2)],
          score: sc,
          correlation: sc,
          hidden: null,
          causal_drop: null,
          match_kind: "offline_proposal",
          epistemic_status: "proposal",
          category: cName,
          category_index: 0,
          category_rank: 1,
          ...matchAudit(ev),
        }];
        syncCategoriesFromMatches();
        hunt.pendingLoupeFocus = { box, matchIdx: 0 };
        const pan = (((box[0] + box[2] * 0.5) / Math.max(1, hunt.boardW)) - 0.5) * 0.6;
        sfx.radarPing(true, pan);
      }
      hunt.stageHead = "LOCAL PROPOSAL (UNVERIFIED)";
      hunt.storyLine = "Local Rust + OpenCV template proposal — live Jev verification did not run.";
    } else if (kind === "screen_tile" || kind === "locate_tile") {
      const sc = Number(ev.score ?? 0);
      const cIdx = Number(ev.category_index ?? 0);
      if (ev.category) ensureCategorySlot(cIdx, ev.category);
      hunt.wave = Math.max(hunt.wave, 1);
      hunt.stepNum = 1;
      const box = ev.box_xywh || ev.proposal;
      if (Array.isArray(box) && box.length === 4) {
        hunt.tileCount++;
        if (sc >= 0.45) hunt.hotCount++;
        hunt.tiles.push({ box, hot: sc >= 0.45, addedAt: nowS });
        if (hunt.tiles.length > 12) hunt.tiles.shift();
        queueHotspot(ev.proposal || box, sc, nowS);
      }
      if (sc >= 0.45) {
        const pan = Array.isArray(box) ? (((box[0] + box[2] * 0.5) / Math.max(1, hunt.boardW)) - 0.5) * 0.6 : 0;
        sfx.radarPing(true, pan);
      }
      const doneCnt = ev.done || hunt.tileCount;
      const totCnt = ev.total || Math.max(doneCnt, 8);
      const hotCnt = hunt.hotCount;
      hunt.progressGoal = Math.max(hunt.progressGoal, clamp01(doneCnt / totCnt) / 3);
      const catTag = ev.category ? ` [${ev.category.slice(0, 18)}]` : "";
      hunt.stageHead = `RADAR SWEEP${catTag} · ${doneCnt}/${totCnt} TILES (${hotCnt} HOT)`;
      hunt.storyLine = sc >= 0.45
        ? `Hot tile ping (${Math.round(sc * 100)}%${ev.multi === "several" ? " · multiple targets spotted!" : ""}) — queuing focus zoom!`
        : `Sweeping ${totCnt} overlapping tiles at native detail so tiny targets stay sharp.`;
    } else if (kind === "ior_mask") {
      hunt.wave = Math.max(hunt.wave, 1);
      hunt.stepNum = 2;
      const masked = Array.isArray(ev.masked_boxes) ? ev.masked_boxes : [];
      for (const box of masked) {
        if (Array.isArray(box) && box.length === 4) hunt.iorMasks.set(box.join(","), { box, addedAt: nowS });
      }
      queueHotspot(ev.proposal, Number(ev.score ?? 0), nowS);
      hunt.stageHead = "RADAR SWEEP · LOOKING FOR MORE TARGETS";
      hunt.storyLine = "Jev masks previous hits to check nearby areas for additional matches.";
      sfx.maskThud();
    } else if (kind === "refine_candidate") {
      hunt.wave = Math.max(hunt.wave, 2);
      hunt.stepNum = 2;
      const box = ev.proposal || ev.box_xywh;
      if (Array.isArray(box) && box.length === 4) {
        hunt.refineCount++;
        queueHotspot(box, Number(ev.score ?? 0), nowS);
        const fraction = ev.total ? clamp01((ev.done || hunt.refineCount) / ev.total) : 0;
        hunt.progressGoal = Math.max(hunt.progressGoal, (1 + fraction) / 3);
      }
      hunt.stageHead = `WAVE 2 · FOCUS LOCK (${hunt.refineCount} SHORTLISTED)`;
      hunt.storyLine = "Jev checks close-up crops of the strongest candidates before the erase test.";
    } else if (kind === "causal_check") {
      const isRankCheck = (
        ev.verification_method === "logo_rank" ||
        isRankMatchKind(ev.match_kind) ||
        isRankDecision(ev.decision) ||
        String(ev.mode ?? "").trim().toLowerCase() === "rank"
      );
      const isOfflineEv = hunt.isOffline
        || ev.offline === true
        || String(ev.match_kind || "").toLowerCase() === "proposal"
        || String(ev.match_kind || "").toLowerCase() === "offline_proposal";
      hunt.wave = Math.max(hunt.wave, isOfflineEv ? 1 : 3);
      hunt.stepNum = isOfflineEv ? 2 : 3;
      const box = ev.box_xywh || ev.region_xywh;
      const show = ev.score != null && Number.isFinite(Number(ev.score)) ? Number(ev.score) : null;
      const hasCausalHide = !isOfflineEv && !isRankCheck && ev.hidden != null && Number.isFinite(Number(ev.hidden));
      const hide = hasCausalHide ? Number(ev.hidden) : null;
      const drop = hasCausalHide
        ? (ev.causal_drop != null && Number.isFinite(Number(ev.causal_drop))
          ? Number(ev.causal_drop)
          : (show != null ? show - hide : null))
        : null;
      const matchKind = isOfflineEv
        ? "offline_proposal"
        : (isRankCheck ? (ev.match_kind || "logo_rank") : (ev.match_kind || (hasCausalHide ? "causal" : "")));
      const acc = Boolean(ev.accepted);
      const cIdx = Number(ev.category_index ?? 0);
      const cName = ev.category || (hunt.categories[cIdx]?.query) || hunt.query;
      if (cName) ensureCategorySlot(cIdx, cName);
      if (ev.max_distance != null) hunt.maxDistance = Number(ev.max_distance);
      if (Array.isArray(box) && box.length === 4) {
        const audit = {
          ...matchAudit(ev),
          match_kind: matchKind,
          max_distance: ev.max_distance == null ? hunt.maxDistance : Number(ev.max_distance),
          identity_subject: ev.identity_subject,
          identity_literal: ev.identity_literal,
          identity_pattern: ev.identity_pattern,
          causal_passed: ev.causal_passed,
          rejection_reasons: Array.isArray(ev.rejection_reasons) ? ev.rejection_reasons : [],
        };
        if (isOfflineEv) {
          hunt.epistemicStatus = "proposal";
          if (acc) {
            hunt.matches = [{
              box_xywh: box,
              center_xy: [Math.round(box[0] + box[2] / 2), Math.round(box[1] + box[3] / 2)],
              score: show,
              correlation: show,
              hidden: null,
              causal_drop: null,
              match_kind: "offline_proposal",
              epistemic_status: "proposal",
              category: cName,
              category_index: cIdx,
              category_rank: 1,
              ...audit,
            }];
            syncCategoriesFromMatches();
            hunt.pendingLoupeFocus = { box, matchIdx: 0 };
          }
        } else {
          hunt.checks.push({
            ...audit,
            index: Number(ev.index ?? hunt.checks.length),
            regionBox: ev.region_xywh || box,
            firstProposal: ev.geometry_passed === false ? (ev.first_check?.proposal ?? ev.proposal) : null,
            box,
            score: show,
            hidden: hide,
            causalDrop: drop,
            causal_drop: drop,
            accepted: acc,
            category: cName,
            categoryIndex: cIdx,
            addedAt: nowS,
          });
          const total = ev.total || hunt.refineCount;
          const fraction = total ? clamp01((ev.done || hunt.checks.length) / total) : 0;
          hunt.progressGoal = Math.max(hunt.progressGoal, (2 + fraction) / 3);
          if (acc) {
            hunt.matches.push({
              box_xywh: box,
              center_xy: [Math.round(box[0] + box[2] / 2), Math.round(box[1] + box[3] / 2)],
              score: show,
              hidden: hide,
              causal_drop: drop,
              category: cName,
              category_index: cIdx,
              ...audit,
            });
            syncCategoriesFromMatches();
            hunt.pendingLoupeFocus = { box, matchIdx: hunt.matches.length - 1 };
          } else {
            hunt.rankedVetoes.push(hunt.checks.length - 1);
            hunt.rankedVetoes.sort((a, b) => Number(hunt.checks[b].score ?? 0) - Number(hunt.checks[a].score ?? 0));
          }
        }
      }
      if (isOfflineEv) {
        hunt.stageHead = "LOCAL PROPOSAL (UNVERIFIED)";
        hunt.storyLine = "Local Rust + OpenCV template proposal — live Jev verification did not run.";
        if (acc) sfx.radarPing(true, 0);
      } else if (isRankCheck) {
        const stroke = ev.stroke_distance == null ? "" : " · STROKE ERROR " + Number(ev.stroke_distance).toFixed(2) + " px";
        const pctStr = show != null ? Math.round(show * 100) + "%" : "—";
        hunt.stageHead = "RANK CHECK · " + pctStr + stroke;
        hunt.storyLine = acc ? "Rank candidate passed — finalizing verification." : "Comparing candidate logos.";
        // NEVER fire eraseZap on logo_rank — no SHOW->HIDE causal deletion occurred!
        if (acc) sfx.lockChime(0);
        else sfx.radarPing(false, 0);
      } else {
        const stage = ev.verification_method === "relocated" ? "RELOCATED"
          : ev.verification_method === "context_retry" ? "CONTEXT RETRY" : "VERIFICATION";
        const scorePart = hasCausalHide && show != null
          ? ` (${Math.round(show * 100)}% -> ${Math.round(hide * 100)}%)`
          : (show != null ? ` (${Math.round(show * 100)}%)` : "");
        hunt.stageHead = `${stage} · ${acc ? "PASSED" : "REJECTED"}${scorePart}`;
        hunt.storyLine = acc
          ? "Candidate passed. Comparing locations before selecting the final result."
          : "This candidate failed verification. Select its magenta brackets to inspect the scores.";
        if (hasCausalHide) sfx.eraseZap();
        if (acc) sfx.lockChime(0.075);
        else sfx.vetoGlitch(0.075);
      }
    } else if (kind === "complete" && hunt.resultMs != null) {
      hunt.savedDir = ev.saved_dir || "";
      if (ev.saved_run_id) activeReplayId = ev.saved_run_id;
      if (ev.replay_url) {
        activeReplayUrl = ev.replay_url;
        updateReplayButton();
      }
      if (activeEventSource) { activeEventSource.close(); activeEventSource = null; }
      activeJobId = "";
    } else if (kind === "result" || kind === "complete") {
      finishHunt(nowS);
      if (kind === "result") hunt.resultMs = hunt.finishedElapsedMs;
      const manualHit = whip.locked && hunt.selectedVetoIdx < 0 ? hunt.matches[hunt.selectedMatchIdx] : null;
      hunt.isDemo = Boolean(ev.demo ?? hunt.isDemo);
      hunt.isRecordedDemo = Boolean(
        ev.recorded === true ||
        ev.preset === "toys_batch" ||
        (hunt.isDemo && ev.recorded !== false && !ev.synthetic_demo && hunt.isRecordedDemo)
      );
      hunt.isOffline = Boolean(ev.offline ?? hunt.isOffline);
      if (ev.model) hunt.model = String(ev.model);
      else if (hunt.isOffline) hunt.model = "offline";
      if (ev.proposals !== undefined) hunt.proposals = Number(ev.proposals || 0);
      hunt.wave = 4;
      hunt.stepNum = 4;
      const epi = classifyEpistemicStatus(ev, hunt.isOffline);
      const rawStatus = String(ev.status || "").trim().toLowerCase();
      hunt.status = rawStatus || (
        epi === "failed" ? "failed"
          : (epi === "proposal" ? "proposal"
            : (epi === "verified" || epi === "partial" ? "found" : "uncertain"))
      );
      hunt.epistemicStatus = epi;
      hunt.decision = ev.decision || "";
      hunt.savedDir = ev.saved_dir || "";
      const catTrunc = Array.isArray(ev.categories) && ev.categories.some(c => c && Boolean(c.truncated));
      const catStop = Array.isArray(ev.categories)
        ? (ev.categories.find(c => c && c.stop_reason)?.stop_reason ?? null)
        : null;
      hunt.truncated = Boolean(ev.truncated) || catTrunc || epi === "partial";
      hunt.stopReason = ev.stop_reason ?? catStop ?? (hunt.truncated ? "truncated" : null);
      hunt.comparative = ev.comparative && typeof ev.comparative === "object" ? ev.comparative : null;
      hunt.whereRouting = ev.where_routing && typeof ev.where_routing === "object" ? ev.where_routing : null;
      if (ev.max_distance != null) hunt.maxDistance = Number(ev.max_distance);
      if (ev.saved_run_id) activeReplayId = ev.saved_run_id;
      if (ev.replay_url) activeReplayUrl = ev.replay_url;
      if (Array.isArray(ev.categories) && ev.categories.length > 0) {
        hunt.categories = ev.categories.map((c, idx) => ({
          index: Number(c.index ?? idx),
          query: String(c.query || `category ${idx + 1}`),
          status: String(c.status || (c.count > 0 ? (hunt.isOffline ? "proposal" : "found") : "uncertain")),
          decision: c.decision,
          truncated: Boolean(c.truncated),
          stop_reason: c.stop_reason ?? null,
          count: Number(c.count ?? (Array.isArray(c.matches) ? c.matches.length : 0)),
          matches: Array.isArray(c.matches) ? c.matches : [],
        }));
      }
      const evIsRank = (
        isRankMatchKind(ev.match_kind) ||
        String(ev.mode ?? "").trim().toLowerCase() === "rank" ||
        String(hunt.mode ?? "").trim().toLowerCase() === "rank" ||
        isRankDecision(ev.decision) ||
        ev.verification_method === "logo_rank" ||
        (String(ev.requested_mode ?? "").trim().toLowerCase() === "rank" && !hunt.checks.some(hasExplicitCausalProof))
      );
      if (epi === "failed") {
        hunt.matches = [];
        hunt.alternatives = [];
        hunt.rankedVetoes = [];
        hunt.selectedVetoIdx = -1;
        hunt.loupeFocus = null;
        hunt.pendingLoupeFocus = null;
        hunt.activeCatFilter = -1;
        if (ev.error) hunt.error = String(ev.error);
      } else if (epi === "ambiguous") {
        for (const m of hunt.matches.slice().sort((a, b) => Number(b.score ?? 0) - Number(a.score ?? 0))) {
          if (!hunt.alternatives.some(other => sameHitBox(other.box_xywh, m.box_xywh))) {
            hunt.alternatives.push(m);
          }
        }
        hunt.matches = [];
        hunt.activeCatFilter = -1;
      } else if (epi === "no_match") {
        hunt.matches = [];
      } else if (Array.isArray(ev.matches) && ev.matches.length > 0) {
        hunt.matches = ev.matches.map((m, i) => {
          const rawMk = m.match_kind || ev.match_kind || "";
          const mIsRank = evIsRank || isRankCheckOrItem(m);
          const mk = hunt.isOffline
            ? (rawMk || "offline_proposal")
            : (mIsRank ? (isRankMatchKind(rawMk) ? rawMk : "rank") : rawMk);
          const nonCausal = hunt.isOffline || mIsRank || isProposalMatchOrState(m);
          const sc = m.score != null && Number.isFinite(Number(m.score)) ? Number(m.score) : null;
          const hid = !nonCausal && m.hidden != null && Number.isFinite(Number(m.hidden)) ? Number(m.hidden) : null;
          const cdrop = !nonCausal
            ? (m.causal_drop != null && Number.isFinite(Number(m.causal_drop))
              ? Number(m.causal_drop)
              : (hid != null && sc != null ? sc - hid : null))
            : null;
          return {
            box_xywh: m.box_xywh,
            center_xy: m.center_xy || [Math.round(m.box_xywh[0] + m.box_xywh[2] / 2), Math.round(m.box_xywh[1] + m.box_xywh[3] / 2)],
            score: sc,
            hidden: hid,
            causal_drop: cdrop,
            runner_up: m.runner_up !== undefined && m.runner_up !== null ? Number(m.runner_up) : null,
            match_kind: mk,
            category: String(m.category || (hunt.categories[m.category_index ?? 0]?.query) || hunt.query || "matches"),
            category_index: Number(m.category_index ?? 0),
            category_rank: Number(m.category_rank ?? (i + 1)),
            ...matchAudit(m),
          };
        });
      } else if (Array.isArray(ev.box_xywh) && ev.box_xywh.length === 4) {
        const cName = hunt.categories[0]?.query || hunt.query || "matches";
        const mk = hunt.isOffline
          ? (ev.match_kind || "offline_proposal")
          : (evIsRank ? (isRankMatchKind(ev.match_kind) ? ev.match_kind : "rank") : (ev.match_kind || ""));
        const nonCausal = hunt.isOffline || evIsRank;
        const rawSc = ev.presence ?? ev.score;
        const sc = rawSc != null && Number.isFinite(Number(rawSc)) ? Number(rawSc) : null;
        const hid = !nonCausal && ev.hidden != null && Number.isFinite(Number(ev.hidden)) ? Number(ev.hidden) : null;
        const cdrop = !nonCausal
          ? (ev.causal_drop != null && Number.isFinite(Number(ev.causal_drop))
            ? Number(ev.causal_drop)
            : (hid != null && sc != null ? sc - hid : null))
          : null;
        hunt.matches = [{
          box_xywh: ev.box_xywh,
          center_xy: [Math.round(ev.box_xywh[0] + ev.box_xywh[2] / 2), Math.round(ev.box_xywh[1] + ev.box_xywh[3] / 2)],
          score: sc,
          hidden: hid,
          causal_drop: cdrop,
          runner_up: ev.runner_up !== undefined && ev.runner_up !== null ? Number(ev.runner_up) : null,
          match_kind: mk,
          category: cName,
          category_index: 0,
          category_rank: 1,
          ...matchAudit(ev),
        }];
      } else if (Array.isArray(ev.matches) || ev.match_count === 0) {
        hunt.matches = [];
      }
      syncCategoriesFromMatches();
      const items = inspectionItems();
      hunt.rankedVetoes = hunt.rankedVetoes.filter(idx => {
        const check = hunt.checks[idx];
        const rect = buttonRect(...check.box);
        const p = check.firstProposal;
        const detail = Array.isArray(p) && inRect(p[0] + p[2] / 2, p[1] + p[3] / 2, rect)
          ? buttonRect(...p) : null;
        return !items.some(m => {
          if (m.category_index !== check.categoryIndex) return false;
          const hit = buttonRect(...m.box_xywh);
          return vetoOverlap(rect, hit, true) || (detail && vetoOverlap(detail, hit, true));
        });
      });
      if (hunt.selectedVetoIdx >= 0 && !hunt.rankedVetoes.includes(hunt.selectedVetoIdx)) {
        hunt.selectedVetoIdx = -1;
        whip.active = whip.locked = false;
      }
      let primaryIdx = 0;
      if (items.length > 0) {
        let bestCat = Infinity;
        let bestScore = -1;
        for (let i = 0; i < items.length; i++) {
          const cIdx = Number(items[i].category_index ?? 0);
          const sc = Number(items[i].score ?? 0);
          if (cIdx < bestCat || (cIdx === bestCat && sc > bestScore)) {
            bestCat = cIdx;
            bestScore = sc;
            primaryIdx = i;
          }
        }
      }
      const pinned = manualHit ? items.findIndex(m => m.category_index === manualHit.category_index &&
        m.box_xywh.every((v, i) => v === manualHit.box_xywh[i])) : -1;
      hunt.selectedMatchIdx = pinned >= 0 ? pinned : primaryIdx;
      if (manualHit && pinned < 0) whip.active = whip.locked = false;
      hunt.requests = Number(ev.metrics?.requests ?? ev.requests ?? 0);
      const rawTok = ev.metrics?.input_tokens ?? ev.input_tokens;
      hunt.tokens = rawTok != null && Number.isFinite(Number(rawTok)) ? Number(rawTok) : null;
      const rawCost = ev.metrics?.cost_usd;
      hunt.costUsd = rawCost != null && Number.isFinite(Number(rawCost)) ? Number(rawCost) : null;
      hunt.searchMs = Number(ev.search_ms ?? 0);
      const mc = hunt.matches.length;
      const catSummary = hunt.categories.length > 1
        ? ` (${hunt.categories.map(c => `${c.query.slice(0, 14)}:${c.count}`).join(" · ")})`
        : "";
      if (epi === "failed") {
        const isCancelled = hunt.status === "cancelled" || hunt.status === "canceled"
          || hunt.decision === "cancelled" || hunt.decision === "canceled";
        hunt.stageHead = isCancelled ? "SEARCH CANCELLED" : "FAILED · EXIT 1";
        hunt.storyLine = hunt.error || (isCancelled
          ? "Search cancelled before completion."
          : "Search failed before verification completed.");
      } else if (epi === "ambiguous") {
        hunt.stageHead = "AMBIGUOUS · NO SINGLE WINNER";
        hunt.storyLine = items.length
          ? `${items.length} candidates passed. Press [G] to compare them or use the arrow keys to inspect each location.`
          : noResultReason(hunt.decision);
      } else if (epi === "proposal" && mc > 0) {
        const propStr = hunt.proposals > 0 ? `${hunt.proposals.toLocaleString()} proposals, ` : "";
        hunt.stageHead = `LOCAL PROPOSAL (UNVERIFIED) · ${Math.round(hunt.searchMs || 0)} ms`;
        hunt.storyLine = `Local Rust+CV proposed [${hunt.matches[0].box_xywh.join(", ")}] (${propStr}0 API calls) — live Jev verification did not run.`;
      } else if (epi === "partial") {
        const reasonTag = String(hunt.stopReason || "truncated");
        hunt.stageHead = `PARTIAL · ${mc} HIT${mc === 1 ? "" : "S"}${catSummary} (${reasonTag})`;
        hunt.storyLine = mc > 0
          ? `Partial results (${reasonTag}): ${mc} verified hit${mc === 1 ? "" : "s"} before search cap.`
          : `Search stopped early (${reasonTag}) with 0 verified hits.`;
      } else if (epi === "verified" && mc > 0) {
        if (isRankCheckOrItem(hunt.matches[0])) {
          const topSc = hunt.matches[0].score;
          const topPct = topSc != null ? Math.round(Number(topSc) * 100) : null;
          const ruVal = hunt.matches[0].runner_up;
          const vsStr = topPct != null
            ? (ruVal != null ? ` (${topPct}% vs ${Math.round(ruVal * 100)}% runner-up)` : ` (${topPct}%)`)
            : "";
          const callStr = `${hunt.requests} call${hunt.requests === 1 ? "" : "s"}`;
          hunt.stageHead = `RANK VERIFIED · SOLVER ${Math.round(hunt.searchMs || 0)} ms`;
          hunt.storyLine = `Jev rank-verified box [${hunt.matches[0].box_xywh.join(", ")}]${vsStr} in ${callStr} — press [G] for Match Grid or [S] for Search.`;
        } else {
          const demoPrefix = hunt.isRecordedDemo ? "RECORDED JEV RUN" : "SIMULATED DEMO";
          hunt.stageHead = hunt.isDemo
            ? `${demoPrefix} · ${mc} MATCH${mc > 1 ? "ES" : ""}${catSummary}`
            : `${mc} MATCH${mc > 1 ? "ES" : ""}${catSummary}`;
          hunt.storyLine = mc > 1
            ? `Found ${mc} verified hits. Press [G] for Match Grid or [<- / ->] to step across targets.`
            : `Selected [${hunt.matches[0].box_xywh.join(", ")}]. Press [G] for Match Grid or [S] for Search.`;
        }
      } else {
        hunt.stageHead = hunt.isOffline ? "OFFLINE LOCAL PROPOSAL · NO CANDIDATES" : "NO VERIFIED MATCH · EXIT 2";
        hunt.storyLine = noResultReason(hunt.decision);
      }
      if (items.length && hunt.autoArrangeOnDone) {
        hunt.autoArrangeOnDone = false;
        enterArrangeMode();
      }
      if (hunt.checks.length === 0) {
        if (isProposalState()) sfx.radarPing(true, 0);
        else if (epi === "verified" || (epi === "partial" && mc > 0)) sfx.lockChime(0);
        else sfx.vetoGlitch(0);
      }
      updateDockButtons();
      updateReplayButton();
      if (kind === "complete") {
        if (activeEventSource) { activeEventSource.close(); activeEventSource = null; }
        activeJobId = "";
      }
    } else if (kind === "cancelled") {
      if (activeEventSource) { activeEventSource.close(); activeEventSource = null; }
      activeJobId = "";
      if (hunt.running || !hunt.done) {
        finishHunt(nowS);
        hunt.status = "cancelled";
        hunt.epistemicStatus = "failed";
        hunt.decision = "cancelled";
        hunt.matches = [];
        hunt.alternatives = [];
        hunt.rankedVetoes = [];
        hunt.selectedVetoIdx = -1;
        hunt.loupeFocus = null;
        hunt.pendingLoupeFocus = null;
        hunt.stageHead = "SEARCH CANCELLED";
        hunt.storyLine = "Search cancelled before completion.";
      }
    } else if (kind === "error") {
      if (activeEventSource) { activeEventSource.close(); activeEventSource = null; }
      activeJobId = "";
      if (hunt.resultMs != null) return;
      finishHunt(nowS);
      hunt.status = String(ev.status || "").toLowerCase() === "failed" ? "failed" : "error";
      hunt.epistemicStatus = "failed";
      hunt.decision = ev.decision || hunt.status;
      hunt.matches = [];
      hunt.alternatives = [];
      hunt.rankedVetoes = [];
      hunt.selectedVetoIdx = -1;
      hunt.loupeFocus = null;
      hunt.pendingLoupeFocus = null;
      hunt.error = ev.error || "Live hunt failed.";
      hunt.stageHead = hunt.status === "failed" ? "FAILED · EXIT 1" : "STREAM ERROR";
      hunt.storyLine = hunt.error;
    }
  }

  // Pre-cached 60 FPS GPU tight isolated specimen (default) OR 2.2x context card generator
  function getCardThumbEntry(img, box, tw, th, isolated, accentHex, topClear = 20) {
    const modeTag = isolated ? "iso" : "ctx";
    const key = `${img.src}|${box.join(",")}|${tw}x${th}|${renderScale}|${modeTag}|${accentHex}|${topClear}`;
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
    if (isolated) {
      const padX = Math.max(4, bwC * 0.14);
      const padY = Math.max(4, bhC * 0.14);
      const sx0 = Math.max(0, bx - padX);
      const sy0 = Math.max(0, by - padY);
      const sx1 = Math.min(bw, bx + bwC + padX);
      const sy1 = Math.min(bh, by + bhC + padY);
      const sW = Math.max(1, sx1 - sx0);
      const sH = Math.max(1, sy1 - sy0);

      ox.fillStyle = specimenDotPat || "#05060A";
      ox.fillRect(0, 0, tw, th);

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

      const mcx = Math.round((rx0 + rx1) * 0.5);
      const mcy = Math.round((ry0 + ry1) * 0.5);
      ox.fillStyle = "rgba(234,240,248,0.06)";
      ox.fillRect(0, mcy, tw, 1);
      ox.fillRect(mcx, 0, 1, th);

      ox.fillStyle = hexAlpha(accentHex, 0.08);
      ox.fillRect(rx0 - 9, ry0 - 9, (rx1 - rx0) + 18, (ry1 - ry0) + 18);
      ox.fillStyle = hexAlpha(accentHex, 0.15);
      ox.fillRect(rx0 - 5, ry0 - 5, (rx1 - rx0) + 10, (ry1 - ry0) + 10);
      ox.fillStyle = hexAlpha(accentHex, 0.24);
      ox.fillRect(rx0 - 2, ry0 - 2, (rx1 - rx0) + 4, (ry1 - ry0) + 4);

      ox.drawImage(img, sx0, sy0, sW, sH, dx, dy, dw, dh);

      const paintVeil = (vx, vy, vwV, vhV) => {
        if (vwV <= 0 || vhV <= 0) return;
        ox.fillStyle = "rgba(5,6,10,0.80)";
        ox.fillRect(vx, vy, vwV, vhV);
        if (isolateVeilPat) {
          ox.fillStyle = isolateVeilPat;
          ox.fillRect(vx, vy, vwV, vhV);
        }
      };
      const ix0 = Math.round(rx0), iy0 = Math.round(ry0);
      const ix1 = Math.round(rx1), iy1 = Math.round(ry1);
      paintVeil(dx, dy, dw, Math.max(0, iy0 - dy));
      paintVeil(dx, iy1, dw, Math.max(0, (dy + dh) - iy1));
      paintVeil(dx, iy0, Math.max(0, ix0 - dx), Math.max(0, iy1 - iy0));
      paintVeil(ix1, iy0, Math.max(0, (dx + dw) - ix1), Math.max(0, iy1 - iy0));

      ox.strokeStyle = hexAlpha(accentHex, 0.62);
      ox.lineWidth = 1;
      ox.strokeRect(ix0 + 0.5, iy0 + 0.5, Math.max(1, ix1 - ix0 - 1), Math.max(1, iy1 - iy0 - 1));
    } else {
      const cx = bx + bwC * 0.5, cy = by + bhC * 0.5;
      const aspect = tw / Math.max(1, th);
      let sW = Math.min(bw, Math.max(72, bwC * 2.2));
      let sH = sW / aspect;
      if (sH < bhC * 2.2) { sH = Math.min(bh, bhC * 2.2); sW = Math.min(bw, sH * aspect); }
      if (sH > bh) { sH = bh; sW = Math.min(bw, sH * aspect); }
      const sx0 = Math.max(0, Math.min(bw - sW, cx - sW * 0.5));
      const sy0 = Math.max(0, Math.min(bh - sH, cy - sH * 0.5));
      ox.fillStyle = "#06060A";
      ox.fillRect(0, 0, tw, th);
      ox.drawImage(img, sx0, sy0, sW, sH, 0, 0, tw, th);
      rx0 = ((bx - sx0) / Math.max(1, sW)) * tw;
      ry0 = ((by - sy0) / Math.max(1, sH)) * th;
      rx1 = ((bx + bwC - sx0) / Math.max(1, sW)) * tw;
      ry1 = ((by + bhC - sy0) / Math.max(1, sH)) * th;
    }

    const entry = { canvas: oc, rx0, ry0, rx1, ry1 };
    if (cardThumbCache.size > 128) {
      const firstKey = cardThumbCache.keys().next().value;
      cardThumbCache.delete(firstKey);
    }
    cardThumbCache.set(key, entry);
    return entry;
  }

  function buttonRect(x, y, w, h) {
    return { x0: x, y0: y, x1: x + w, y1: y + h };
  }

  function drawPill(rect, label, accent) {
    const { x0, y0, x1, y1 } = rect;
    const hovered = inRect(mouseX, mouseY, rect);
    const w = x1 - x0, h = y1 - y0;
    ctx.save();
    ctx.beginPath();
    ctx.roundRect(x0 + 0.5, y0 + 0.5, w - 1, h - 1, h / 2);
    if (hovered) {
      ctx.shadowColor = accent;
      ctx.shadowBlur = 7 * renderScale;
    }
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
  }

  function drawKeyButtonBar(x, y, w, h, buttons, accent) {
    ctx.fillStyle = "#08090F"; ctx.fillRect(x, y, w, h);
    ctx.strokeStyle = hexAlpha(accent, 0.48); ctx.lineWidth = 1;
    ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);
    const gap = 8;
    const units = buttons.reduce((sum, [label]) => sum + label.length + 5, 0);
    const unitWidth = (w - gap * (buttons.length + 1)) / units;
    let left = x + gap;
    for (const [label, action] of buttons) {
      const width = (label.length + 5) * unitWidth;
      const rect = buttonRect(Math.round(left), y + 6, Math.round(left + width) - Math.round(left), h - 12);
      drawPill(rect, label, accent);
      keyButtonTargets.push({ action, ...rect });
      left += width + gap;
    }
  }

  function drawArrangeTopButton(x, y, w, h, label, accentCol, hovered, action) {
    ctx.fillStyle = hovered ? accentCol : "#10131F";
    ctx.fillRect(x, y, w, h);
    ctx.strokeStyle = hovered ? "#FFFFFF" : accentCol;
    ctx.lineWidth = 1.2;
    ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);
    ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = hovered ? "#06060A" : accentCol;
    const tw = ctx.measureText(label).width;
    ctx.fillText(label, x + Math.round((w - tw) * 0.5), y + 15);
    hunt.actionTargets.push({ action, x0: x, y0: y, x1: x + w, y1: y + h });
  }

  function drawSpeedPill(nowS, startX = 168) {
    const label = speedText(nowS * 1000);
    const x = startX;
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
  }

  function renderHuntArrange(t, dt) {
    ctx.fillStyle = "#06060A"; ctx.fillRect(0, 0, W, H);
    drawEdgeRails(t);

    const img = hunt.useLiveImg ? (liveBoardReady && !liveBoardError ? liveBoardImg : null) : (boardImgError ? null : boardImg);
    const nowS = performance.now() / 1000;
    const enterP = easeExpoOut(clamp01((nowS - hunt.arrangeEnterAt) / 0.28));

    hunt.pillTargets = [];
    hunt.cardTargets = [];
    hunt.actionTargets = [];
    hunt.hitTargets = [];
    hunt.vetoTargets = [];
    hunt.chipTargets = [];

    const epi = currentEpistemicStatus();
    const isFailed = hunt.done && !hunt.running && epi === "failed";
    const isCancelled = isFailed && (hunt.status === "cancelled" || hunt.status === "canceled" || hunt.decision === "cancelled" || hunt.decision === "canceled");
    const isProposal = !isFailed && isProposalState();
    const isPartial = hunt.done && !hunt.running && !isFailed && !isProposal && epi === "partial";
    const isAmbiguous = hunt.done && !hunt.running && !isFailed && !isProposal && epi === "ambiguous";
    const totalHits = inspectionItems().length;
    const filtered = getFilteredMatches(true);
    const pageSize = 12;
    const totalPages = Math.max(1, Math.ceil(filtered.length / pageSize));
    if (hunt.arrangePage >= totalPages) hunt.arrangePage = totalPages - 1;
    const pageItems = filtered.slice(hunt.arrangePage * pageSize, (hunt.arrangePage + 1) * pageSize);

    // Top bar
    const badgeLabel = isProposal
      ? "LOCAL PROPOSAL (UNVERIFIED)"
      : (isFailed
        ? (isCancelled ? "CANCELLED" : "FAILED · EXIT 1")
        : (isPartial
          ? `PARTIAL · ${totalHits} HIT${totalHits === 1 ? "" : "S"}`
          : (isAmbiguous
            ? `${totalHits} CANDIDATES`
            : `ARRANGE · ${totalHits} HIT${totalHits === 1 ? "" : "S"}`)));
    ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
    const badgeW = Math.max(134, Math.ceil(ctx.measureText(badgeLabel).width) + 18);
    ctx.fillStyle = isProposal ? "#FFB800"
      : (isFailed ? "#FF1E8A"
        : (isPartial ? "#FFB800"
          : (isAmbiguous ? "#00F0FF" : (totalHits > 0 ? "#CCFF00" : "#FF1E8A"))));
    ctx.fillRect(26, 12, badgeW, 22);
    ctx.fillStyle = "#06060A";
    ctx.fillText(badgeLabel, 34, 26);

    const queryX = drawSpeedPill(nowS, 26 + badgeW + 8);
    ctx.font = '700 12px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#FFFFFF";
    const qShort = hunt.query.length > 42 ? hunt.query.slice(0, 41) + "…" : hunt.query;
    const headTitle = isProposal
      ? "UNVERIFIED PROPOSAL"
      : (isFailed
        ? (isCancelled ? "SEARCH CANCELLED" : "FAILED · EXIT 1")
        : (isPartial ? "PARTIAL RESULTS" : (isAmbiguous ? "AMBIGUOUS · NO SINGLE WINNER" : "BOARD BREAKDOWN")));
    ctx.fillText(`${headTitle}  //  "${qShort}"`, queryX, 27, Math.max(80, 820 - queryX));

    // Single authoritative [G] toggle button
    const fullBtnW = 128, fullBtnX = W - 26 - fullBtnW;
    const fullHov = mouseX >= fullBtnX && mouseX <= fullBtnX + fullBtnW && mouseY >= 12 && mouseY <= 34;
    drawArrangeTopButton(fullBtnX, 12, fullBtnW, 22, "[G] FULL FRAME", "#00F0FF", fullHov, "toggle_arrange");

    const costStr = formatCostUsd(hunt.costUsd);
    const rTxt = isProposal
      ? `${(hunt.proposals || 0).toLocaleString()} PROPOSALS · 0 API`
      : `${hunt.requests} REQ · ${formatTokensUpper(hunt.tokens)} · ${costStr}`;
    ctx.font = '700 11px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#E8EEF8";
    ctx.fillText(rTxt, fullBtnX - 16 - ctx.measureText(rTxt).width, 27);
    drawIridescentBar(26, 44, W - 52, 2);

    // Category Filter & Count Pill Bar (y = 54..80)
    let px = 26;
    const py = 54, ph = 26;
    const pillSpecs = [{ idx: -1, label: "ALL", count: totalHits, col: "#FFFFFF" }];
    const maxPillChars = (hunt.categories.length >= 3 && totalPages > 1) ? 18 : 22;
    for (const c of hunt.categories) {
      const shortName = c.query.length > maxPillChars ? c.query.slice(0, maxPillChars - 1) + "…" : c.query;
      const count = isAmbiguous ? hunt.alternatives.filter(m => m.category_index === c.index).length : c.count;
      pillSpecs.push({ idx: c.index, label: shortName.toUpperCase(), count, col: catColor(c.index) });
    }
    ctx.font = '700 10.5px "Cascadia Mono", Consolas, monospace';
    const sortW = 122, sortX = W - 26 - sortW;
    const isoW = 118, isoX = sortX - 6 - isoW;
    const rightReserve = (W - 26 - isoX) + (totalPages > 1 ? 108 : 8);
    for (const sp of pillSpecs) {
      const txt = `${sp.label} · ${sp.count}`;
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
      if (sp.idx >= 0) {
        ctx.fillStyle = active ? "#06060A" : (absent ? "#5A657A" : sp.col);
        ctx.fillRect(px + 8, py + 9, 8, 8);
      }
      ctx.fillStyle = active ? "#06060A" : (absent ? "#8A96AC" : "#EAF0F8");
      ctx.fillText(txt, px + 10 + sw, py + 17);
      hunt.pillTargets.push({ catIdx: sp.idx, x0: px, y0: py, x1: px + pw, y1: py + ph });
      px += pw + 7;
    }

    // Single authoritative [O] Sort + [I] Isolate controls
    const sortLabels = { x: "ORDER: L->R [O]", category: "ORDER: CAT [O]", score: "ORDER: SCORE [O]" };
    const sortLbl = sortLabels[hunt.sortMode] || sortLabels.x;
    const sortHov = mouseX >= sortX && mouseX <= sortX + sortW && mouseY >= py && mouseY <= py + ph;
    drawArrangeTopButton(sortX, py, sortW, ph, sortLbl, "#FF1E8A", sortHov, "cycle_sort");

    const isoLbl = hunt.arrangeIsolate ? "ISOLATE: ON [I]" : "CONTEXT [I]";
    const isoCol = hunt.arrangeIsolate ? "#CCFF00" : "#00F0FF";
    const isoHov = mouseX >= isoX && mouseX <= isoX + isoW && mouseY >= py && mouseY <= py + ph;
    drawArrangeTopButton(isoX, py, isoW, ph, isoLbl, isoCol, isoHov, "toggle_isolate");

    if (totalPages > 1) {
      const pNextX = isoX - 34, pPrevX = isoX - 102;
      const pPrevHov = mouseX >= pPrevX && mouseX <= pPrevX + 26 && mouseY >= py && mouseY <= py + ph;
      const pNextHov = mouseX >= pNextX && mouseX <= pNextX + 26 && mouseY >= py && mouseY <= py + ph;
      drawArrangeTopButton(pPrevX, py, 26, ph, "<", "#00F0FF", pPrevHov, "page_prev");
      ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
      ctx.fillStyle = "#EAF0F8";
      const pTxt = `${hunt.arrangePage + 1}/${totalPages}`;
      ctx.fillText(pTxt, pPrevX + 34, py + 17);
      drawArrangeTopButton(pNextX, py, 26, ph, ">", "#00F0FF", pNextHov, "page_next");
    }

    let stageTop = 92;
    if (isPartial || hunt.truncated) {
      drawTruncationBanner(26, 86, W - 52, hunt.stopReason);
      stageTop = 114;
    }

    const sx = 26, sy = stageTop, sw = W - 52, sh = 654 - stageTop;
    ctx.fillStyle = "rgba(8,9,15,0.92)"; ctx.fillRect(sx, sy, sw, sh);
    ctx.strokeStyle = "rgba(232,238,248,0.28)"; ctx.lineWidth = 1;
    ctx.strokeRect(sx + 0.5, sy + 0.5, sw - 1, sh - 1);

    if (pageItems.length === 0) {
      const activeCat = hunt.categories.find(c => c.index === hunt.activeCatFilter);
      const catName = activeCat ? activeCat.query : hunt.query;
      const cx = sx + sw * 0.5, cy = sy + sh * 0.5;
      ctx.fillStyle = "rgba(255,30,138,0.16)"; ctx.fillRect(cx - 320, cy - 104, 640, 208);
      ctx.fillStyle = "#08090F"; ctx.fillRect(cx - 314, cy - 98, 628, 196);
      ctx.strokeStyle = "#FF1E8A"; ctx.lineWidth = 1.5; ctx.strokeRect(cx - 313.5, cy - 97.5, 627, 195);
      ctx.fillStyle = "#FF1E8A"; ctx.fillRect(cx - 284, cy - 42, 64, 64);
      ctx.strokeStyle = "#FFFFFF"; ctx.lineWidth = 4.5;
      ctx.beginPath();
      ctx.moveTo(cx - 266, cy - 24); ctx.lineTo(cx - 238, cy + 4);
      ctx.moveTo(cx - 238, cy - 24); ctx.lineTo(cx - 266, cy + 4);
      ctx.stroke();
      ctx.font = '700 22px "Cascadia Mono", Consolas, monospace';
      ctx.fillStyle = "#FFFFFF";
      const emptyLabel = isFailed
        ? (isCancelled ? "SEARCH CANCELLED" : "FAILED · EXIT 1")
        : (isAmbiguous ? "0 CANDIDATES" : "0 VERIFIED HITS");
      ctx.fillText(`${emptyLabel} · "${String(catName).slice(0, 26)}"`, cx - 196, cy - 16, 490);
      ctx.font = '400 13px "Segoe UI", system-ui, sans-serif';
      ctx.fillStyle = "#B8C4D8";
      const emptyDetail = isFailed
        ? (hunt.error || (isCancelled ? "Search cancelled before completion." : "Search failed before verification completed."))
        : noResultReason(activeCat?.decision || hunt.decision);
      ctx.fillText(emptyDetail, cx - 196, cy + 14, 490);
      if (totalHits > 0 && hunt.activeCatFilter >= 0) {
        const bx = cx - 196, by = cy + 38, bwB = 192, bhB = 28;
        const bhov = mouseX >= bx && mouseX <= bx + bwB && mouseY >= by && mouseY <= by + bhB;
        drawArrangeTopButton(bx, by, bwB, bhB, `SHOW ALL ${totalHits} ${isAmbiguous ? "CANDIDATES" : "HITS"}`, "#CCFF00", bhov, "filter_all");
      }
    } else {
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

      for (let i = 0; i < count; i++) {
        const { m, origIdx } = pageItems[i];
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
        const accent = isProposal ? "#FFB800" : catColor(m.category_index ?? 0);
        const isSel = origIdx === hunt.selectedMatchIdx;

        ctx.fillStyle = "rgba(0,0,0,0.34)";
        ctx.fillRect(cx + 5, cy + 6, cw, ch);
        if (isHov || isSel) {
          ctx.fillStyle = hexAlpha(accent, isHov ? 0.22 : 0.14);
          ctx.fillRect(cx - 3, cy - 3, cw + 6, ch + 6);
        }

        ctx.fillStyle = "#090B12";
        ctx.fillRect(cx, cy, cw, ch);
        ctx.strokeStyle = isHov ? "#FFFFFF" : (isSel ? accent : hexAlpha(accent, 0.58));
        ctx.lineWidth = (isHov || isSel) ? 1.8 : 1;
        ctx.strokeRect(cx + 0.5, cy + 0.5, cw - 1, ch - 1);

        const footH = rows === 3 ? 52 : 60;
        const thumbX = cx + 8, thumbY = cy + 8;
        const thumbW = cw - 16, thumbH = Math.max(54, ch - footH - 12);
        const topClear = rows === 3 ? 19 : 22;
        const entry = (img && img.complete && img.naturalWidth > 0)
          ? getCardThumbEntry(img, m.box_xywh, thumbW, thumbH, hunt.arrangeIsolate, accent, topClear)
          : null;
        if (entry) {
          ctx.drawImage(entry.canvas, thumbX, thumbY, thumbW, thumbH);
          const bPad = hunt.arrangeIsolate ? 2 : 5;
          const tx0 = Math.max(thumbX + 2, thumbX + entry.rx0 - bPad);
          const ty0 = Math.max(thumbY + 2, thumbY + entry.ry0 - bPad);
          const tx1 = Math.min(thumbX + thumbW - 2, thumbX + entry.rx1 + bPad);
          const ty1 = Math.min(thumbY + thumbH - 2, thumbY + entry.ry1 + bPad);
          drawCvBox(tx0, ty0, tx1, ty1, accent, rows === 3 ? 8 : 11, isHov || hunt.arrangeIsolate, "", "");
        } else {
          ctx.fillStyle = "#0E111B";
          ctx.fillRect(thumbX, thumbY, thumbW, thumbH);
        }

        if (isHov) {
          ctx.save();
          ctx.beginPath(); ctx.rect(thumbX, thumbY, thumbW, thumbH); ctx.clip();
          const syScan = thumbY + ((t * 190 + i * 37) % thumbH);
          ctx.fillStyle = hexAlpha(accent, 0.36);
          ctx.fillRect(thumbX, syScan, thumbW, 2);
          ctx.fillStyle = "rgba(255,255,255,0.18)";
          ctx.fillRect(thumbX, syScan - 4, thumbW, 1);
          ctx.restore();
        }
        ctx.strokeStyle = hexAlpha(accent, 0.55); ctx.lineWidth = 1;
        ctx.strokeRect(thumbX + 0.5, thumbY + 0.5, thumbW - 1, thumbH - 1);

        const globalRank = hunt.arrangePage * pageSize + i + 1;
        const idxLbl = `#${globalRank}`;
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

        const fy = thumbY + thumbH + 14;
        const shPct = m.score != null ? Math.round(Number(m.score) * 100) : null;
        const hasCausal = hasExplicitCausalProof(m);
        const isRankItem = isRankCheckOrItem(m);
        const hiPct = hasCausal ? Math.round(Number(m.hidden) * 100) : null;
        const drPct = hasCausal ? Math.round(Number(m.causal_drop) * 100) : null;
        const leftAudit = matchAuditLabel(m);
        ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
        if (isProposal) {
          ctx.fillStyle = "#FFB800";
          ctx.fillText(shPct != null ? `PROPOSAL · CORR ${shPct}%` : "PROPOSAL", thumbX, fy);
          const offTxt = "UNVERIFIED";
          ctx.fillStyle = "#00F0FF";
          ctx.fillText(offTxt, thumbX + thumbW - ctx.measureText(offTxt).width, fy);
        } else if (isRankItem) {
          const ruPct = m.runner_up != null ? Math.round(Number(m.runner_up) * 100) : null;
          ctx.fillStyle = "#FFFFFF";
          const rankLbl = shPct != null
            ? (ruPct != null ? `RANK ${shPct}% VS ${ruPct}%` : `RANK VERIFIED ${shPct}%`)
            : "RANK VERIFIED";
          ctx.fillText(rankLbl, thumbX, fy);
          const reqTxt = `${hunt.requests} CALL${hunt.requests === 1 ? "" : "S"}`;
          ctx.fillStyle = accent;
          ctx.fillText(reqTxt, thumbX + thumbW - ctx.measureText(reqTxt).width, fy);
        } else if (!hasCausal) {
          ctx.fillStyle = "#FFFFFF";
          const neutralHead = isAmbiguous ? "CANDIDATE" : (isPartial ? "PARTIAL HIT" : "VERIFIED");
          const neutralLbl = leftAudit
            ? leftAudit
            : (shPct != null ? `${neutralHead} · SCORE ${shPct}%` : neutralHead);
          ctx.fillText(neutralLbl, thumbX, fy);
          const rightTxt = leftAudit && shPct != null
            ? `${shPct}%`
            : (hunt.requests > 0 ? `${hunt.requests} CALL${hunt.requests === 1 ? "" : "S"}` : "");
          if (rightTxt) {
            ctx.fillStyle = accent;
            ctx.fillText(rightTxt, thumbX + thumbW - ctx.measureText(rightTxt).width, fy);
          }
        } else if (leftAudit) {
          const rightAudit = `${shPct ?? 0}->${hiPct}%`;
          const rightWidth = ctx.measureText(rightAudit).width;
          ctx.fillStyle = "#CCFF00";
          ctx.fillText(leftAudit, thumbX, fy, thumbW - rightWidth - 5);
          ctx.fillStyle = accent;
          ctx.fillText(rightAudit, thumbX + thumbW - rightWidth, fy);
        } else {
          ctx.fillStyle = "#FFFFFF";
          ctx.fillText(`SHOW ${shPct ?? 0}% -> HIDE ${hiPct}%`, thumbX, fy);
          const dTxt = `-${drPct}%`;
          ctx.fillStyle = accent;
          ctx.fillText(dTxt, thumbX + thumbW - ctx.measureText(dTxt).width, fy);
        }

        drawProbBar(thumbX, fy + 8, thumbW, Number(m.score ?? 0), isHov || isSel, false);

        ctx.font = '700 9.5px "Cascadia Mono", Consolas, monospace';
        ctx.fillStyle = "#8E9CB4";
        ctx.fillText(`[${m.box_xywh[0]}, ${m.box_xywh[1]}] · ${m.box_xywh[2]}x${m.box_xywh[3]}`, thumbX, fy + 28);
        const cue = isHov ? "CLICK TO DIVE ->" : "ZOOM ->";
        ctx.fillStyle = isHov ? "#CCFF00" : accent;
        ctx.fillText(cue, thumbX + thumbW - ctx.measureText(cue).width, fy + 28);

        hunt.cardTargets.push({ origIdx, x0: cx, y0: cy, x1: cx + cw, y1: cy + ch });
      }
      if (hoveredCardIdx !== hunt.lastHoveredCardIdx) {
        hunt.lastHoveredCardIdx = hoveredCardIdx;
        if (hoveredCardIdx >= 0 && mouseX >= 0) {
          const hovCard = hunt.cardTargets.find(c => c.origIdx === hoveredCardIdx);
          const pan = hovCard ? (((hovCard.x0 + hovCard.x1) * 0.5 / W) - 0.5) * 0.6 : 0;
          sfx.hoverTick(pan);
        }
      }
    }

    // Bottom Audio Deck + non-redundant Arrangement Shortcut Strip
    drawAudioDeck(26, H - 54, 412, 44, t);
    drawKeyButtonBar(452, H - 54, W - 478, 44, [
      ["[UP/DN] FILTER", "cycle_filter"],
      ["[<-] PREV PG", "page_prev"],
      ["[->] NEXT PG", "page_next"],
      ["[S] SEARCH", "toggle_sidebar"],
    ], isProposal ? "#FFB800" : "#CCFF00");
  }

  function drawLiveScan(clip, toScreen, nowS) {
    ctx.save();
    for (const tile of hunt.tiles) {
      const age = nowS - tile.addedAt;
      if (age >= 1.8) continue;
      const [x, y, right, bottom] = toScreen(tile.box);
      ctx.globalAlpha = (1 - age / 1.8) ** 2;
      ctx.strokeStyle = tile.hot ? (age < 0.25 ? "#CCFF00" : "#00F0FF") : "rgba(0,240,255,0.28)";
      ctx.lineWidth = tile.hot ? 1.6 : 0.8;
      ctx.strokeRect(x, y, right - x, bottom - y);
      if (tile.hot) {
        ctx.fillStyle = "rgba(0,240,255,0.055)";
        ctx.fillRect(x, y, right - x, bottom - y);
      }
    }
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = "#00F0FF"; ctx.lineWidth = 1;
    for (const [key, mask] of hunt.iorMasks) {
      const age = nowS - mask.addedAt;
      if (age >= 1.6) {
        hunt.iorMasks.delete(key);
        continue;
      }
      const [x, y, right, bottom] = toScreen(mask.box);
      ctx.globalAlpha = 1 - (age / 1.6) ** 2;
      ctx.fillStyle = "rgba(16, 22, 36, 0.32)";
      ctx.fillRect(x, y, right - x, bottom - y);
      ctx.fillStyle = iorHatchPat;
      ctx.fillRect(x, y, right - x, bottom - y);
      ctx.strokeRect(x, y, right - x, bottom - y);
    }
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
  }

  function drawLiveScanHud(x, y, right, nowS, dt) {
    const wave3Title = isRankWorkflow() ? "WAVE 3/3 · RANK VERIFY" : "WAVE 3/3 · CAUSAL PROOF";
    const titles = ["WAVE 1/3 · RADAR SWEEP", "WAVE 2/3 · ZOOM REFINE", wave3Title];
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
    for (const c of hunt.categories) {
      const label = c.query.slice(0, 15).toUpperCase() + " " + c.count;
      const width = Math.ceil(ctx.measureText(label).width) + 20;
      if (left + width > right) break;
      ctx.beginPath(); ctx.roundRect(left, y + 6, width, 24, 12);
      ctx.fillStyle = "rgba(9,19,29,0.93)"; ctx.fill();
      ctx.lineWidth = 1; ctx.strokeStyle = catColor(c.index); ctx.stroke();
      ctx.fillStyle = c.count ? "#FFFFFF" : "#A6B4CA";
      ctx.fillText(label, left + 10, y + 22);
      left += width + 6;
    }
    ctx.restore();
  }

  function sameHitBox([x, y, w, h], [bx, by, bw, bh]) {
    const iw = Math.max(0, Math.min(x + w, bx + bw) - Math.max(x, bx));
    const ih = Math.max(0, Math.min(y + h, by + bh) - Math.max(y, by));
    const intersection = iw * ih;
    const smaller = Math.min(w * h, bw * bh);
    if (intersection <= 0 || smaller <= 0) return false;
    const ratio = Math.max(w * h, bw * bh) / smaller;
    const coverage = intersection / smaller;
    return intersection / (w * h + bw * bh - intersection) > 0.3 ||
      (coverage >= 0.48 && ratio <= 2.5) || (coverage >= 0.38 && ratio <= 1.5);
  }

  function vetoOverlap(a, b, allowContained = false) {
    const w = Math.max(0, Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0));
    const h = Math.max(0, Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0));
    const area = r => (r.x1 - r.x0) * (r.y1 - r.y0);
    return w * h > 0.35 * (area(a) + area(b) - w * h) ||
      (allowContained && w * h > 0 && w * h >= 0.8 * area(a));
  }

  function visibleVetoes(clip, toScreen, loupe) {
    const targets = [];
    const order = hunt.selectedVetoIdx < 0 ? hunt.rankedVetoes
      : [hunt.selectedVetoIdx, ...hunt.rankedVetoes];
    for (const idx of order) {
      const [x0, y0, x1, y1] = toScreen(hunt.checks[idx].box);
      if (x1 <= clip.x || x0 >= clip.x + clip.w || y1 <= clip.y || y0 >= clip.y + clip.h) continue;
      if (inRect(x0, y0, loupe) && inRect(x1, y1, loupe)) continue;
      const rect = { idx, x0, y0, x1, y1 };
      if (targets.some(other => vetoOverlap(rect, other))) continue;
      targets.push(rect);
      if (targets.length === 48) break;
    }
    for (const r of targets) {
      r.x0 -= 3; r.x1 += 3; r.y0 -= 3; r.y1 += 3;
    }
    return targets;
  }

  function vetoAt(x, y) {
    if (!hunt.showVetoes || !inViewport(x, y, activeView)) return null;
    return hunt.vetoTargets.find(r => inRect(x, y, r));
  }

  function drawVetoes(clip, toScreen, loupe, abstained) {
    hunt.vetoTargets = visibleVetoes(clip, toScreen, loupe);
    const hovered = vetoAt(mouseX, mouseY);
    let anchor = null;
    ctx.save();
    for (const [i, r] of hunt.vetoTargets.entries()) {
      const { idx, x0, y0, x1, y1 } = r;
      const selected = hunt.selectedVetoIdx === idx;
      const highlight = selected || hovered === r;
      const arm = Math.min(14, (x1 - x0) * 0.4, (y1 - y0) * 0.4);
      ctx.beginPath();
      for (const [x, dx] of [[x0, 1], [x1, -1]]) {
        for (const [y, dy] of [[y0, 1], [y1, -1]]) {
          ctx.moveTo(x + arm * dx, y); ctx.lineTo(x, y); ctx.lineTo(x, y + arm * dy);
        }
      }
      if (selected) {
        anchor = { cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, col: "#FF1E8A" };
        ctx.setLineDash([]); ctx.strokeStyle = "#FFFFFF"; ctx.lineWidth = 4 + whip.lockPulse * 2; ctx.stroke();
      }
      ctx.setLineDash([4, 2]);
      ctx.strokeStyle = highlight ? "#FF1E8A" : "rgba(255,30,138,0.48)";
      ctx.lineWidth = highlight ? 2.2 : 1.2;
      ctx.stroke();

      if (!highlight && !(abstained && i < 3)) continue;
      const ck = hunt.checks[idx];
      const ckHasCausal = hasExplicitCausalProof(ck);
      const label = isRankCheckOrItem(ck)
        ? rankVetoDescriptor(ck).pill
        : (ckHasCausal
          ? `VETO · ${Math.round(Number(ck.score ?? 0) * 100)}%->${Math.round(Number(ck.hidden) * 100)}%`
          : (ck.score != null ? `VETO · ${Math.round(Number(ck.score) * 100)}%` : "VETO · REJECTED"));
      ctx.font = '700 11px "Cascadia Mono", Consolas, monospace';
      const w = Math.ceil(ctx.measureText(label).width) + 16;
      const left = Math.max(clip.x, Math.min(x0, clip.x + clip.w - w));
      const top = y0 >= clip.y + 23 ? y0 - 23 : Math.min(y1 + 3, clip.y + clip.h - 20);
      ctx.setLineDash([]); ctx.beginPath(); ctx.roundRect(left, top, w, 19, 9);
      ctx.fillStyle = "#240D20"; ctx.fill();
      ctx.lineWidth = 1; ctx.strokeStyle = "#FF1E8A"; ctx.stroke();
      ctx.fillStyle = "#FFFFFF"; ctx.fillText(label, left + 8, top + 13);
    }
    ctx.restore();
    return anchor;
  }

  function renderHuntInspect(t, dt) {
    ctx.fillStyle = "#06060A"; ctx.fillRect(0, 0, W, H);
    drawEdgeRails(t);

    const imgFull = hunt.useLiveImg ? (liveBoardReady && !liveBoardError ? liveBoardImg : null) : (boardImgError ? null : boardImg);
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
    const boardClip = { x: vx + 1, y: vy + 1, w: vw - 2, h: vh - 2 };

    hunt.hitTargets = [];
    hunt.vetoTargets = [];
    hunt.chipTargets = [];
    hunt.pillTargets = [];
    hunt.cardTargets = [];
    hunt.actionTargets = [];

    const items = inspectionItems();
    const epi = currentEpistemicStatus();
    const isFailed = hunt.done && !hunt.running && epi === "failed";
    const isCancelled = isFailed && (
      hunt.status === "cancelled" || hunt.status === "canceled" ||
      hunt.decision === "cancelled" || hunt.decision === "canceled"
    );
    const isProposal = !isFailed && isProposalState();
    const isPartial = hunt.done && !hunt.running && !isFailed && !isProposal && epi === "partial";
    const isAmbiguous = hunt.done && !hunt.running && !isFailed && !isProposal && epi === "ambiguous";
    const isVerified = hunt.done && !hunt.running && !isFailed && !isProposal && !isAmbiguous && !isPartial && epi === "verified" && hunt.matches.length > 0;
    const isLocked = isVerified || (isPartial && hunt.matches.length > 0);
    const isRankVerified = isLocked && hunt.matches.every(isRankCheckOrItem);
    const isCausalVerified = isVerified && hunt.matches.every(hasExplicitCausalProof);
    const isVeto = hunt.done && !hunt.running && !isFailed && !isAmbiguous && !isProposal && !isPartial && !isVerified;
    const waveNum = Math.min(3, Math.max(1, hunt.wave || 1));

    const pillBg = isProposal ? "#FFB800"
      : (isFailed ? "#FF1E8A"
        : (isPartial ? "#FFB800"
          : (isAmbiguous ? "#00F0FF"
            : (isVerified ? "#CCFF00"
              : (isVeto ? "#FF1E8A" : "#00F0FF")))));
    const pillTxt = isProposal ? "LOCAL PROPOSAL (UNVERIFIED)"
      : (isFailed ? (isCancelled ? "CANCELLED" : (hunt.status === "error" ? "STREAM ERROR" : "FAILED · EXIT 1"))
        : (isPartial
          ? `PARTIAL · ${hunt.matches.length} HIT${hunt.matches.length === 1 ? "" : "S"}`
          : (isAmbiguous ? "AMBIGUOUS · EXIT 2"
            : (isVerified
              ? (isRankVerified
                ? `RANK VERIFIED · ${hunt.matches.length} HIT${hunt.matches.length > 1 ? "S" : ""}`
                : (isCausalVerified
                  ? `LOCKED · ${hunt.matches.length} HIT${hunt.matches.length > 1 ? "S" : ""}`
                  : `VERIFIED · ${hunt.matches.length} HIT${hunt.matches.length > 1 ? "S" : ""}`))
              : (isVeto ? "NO VERIFIED MATCH" : `SCANNING · WAVE ${waveNum}/3`)))));
    ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
    const pillW = Math.max(134, Math.ceil(ctx.measureText(pillTxt).width) + 18);
    ctx.fillStyle = pillBg; ctx.fillRect(26, 12, pillW, 22);
    ctx.fillStyle = "#06060A"; ctx.fillText(pillTxt, 34, 26);

    const queryX = drawSpeedPill(nowS, 26 + pillW + 8);
    const modeTag = hunt.isOffline
      ? "OFFLINE PROPOSAL · RUST+CV"
      : (hunt.isDemo ? (hunt.isRecordedDemo ? "RECORDED JEV RUN" : "SIMULATED DEMO") : formatCliLabel(hunt.mode));
    ctx.font = '700 12px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#FFFFFF";
    const qShort = hunt.query.length > 34 ? hunt.query.slice(0, 33) + "…" : hunt.query;
    ctx.fillText(`${modeTag}  //  "${qShort}"`, queryX, 27, Math.max(80, 788 - queryX));

    // Single authoritative [G] Match Grid button
    let rightEdge = W - 26;
    if (items.length > 0 || (hunt.done && hunt.categories.length > 0)) {
      const arrW = 160, arrX = rightEdge - arrW;
      const arrHov = mouseX >= arrX && mouseX <= arrX + arrW && mouseY >= 12 && mouseY <= 34;
      const gridLabel = isAmbiguous ? `[G] ${items.length} CANDIDATES` : `[G] MATCH GRID (${items.length})`;
      drawArrangeTopButton(arrX, 12, arrW, 22, gridLabel, isProposal ? "#FFB800" : "#CCFF00", arrHov, "toggle_arrange");
      rightEdge = arrX - 12;
    }

    const rTxt = hunt.done
      ? (hunt.isOffline
        ? `${(hunt.proposals || 0).toLocaleString()} PROPOSALS · 0 API`
        : `${hunt.requests} REQ · ${formatTokensUpper(hunt.tokens)} · ${formatCostUsd(hunt.costUsd)}`)
      : `${hunt.tileCount} TILES · ${hunt.checks.length} CHECKS · ${hunt.matches.length} PASSED`;
    ctx.font = '700 11px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#E8EEF8"; ctx.fillText(rTxt, rightEdge - ctx.measureText(rTxt).width, 27);
    drawIridescentBar(26, 44, W - 52, 2);

    if (hunt.running) advanceLoupe(nowS);
    const selectedVeto = hunt.checks[hunt.selectedVetoIdx];
    const activeMatch = selectedVeto || (hunt.running && hunt.loupeFocus?.matchIdx == null)
      ? null : items[hunt.selectedMatchIdx];
    const focusBox = selectedVeto?.box || activeMatch?.box_xywh || (hunt.running ? hunt.loupeFocus?.box : null);

    let sx = 1, sy = 1, ox = 0, oy = 0;
    const boardImgReady = Boolean(imgFull && imgFull.complete && imgFull.naturalWidth > 0);
    if (boardImgReady) {
      const bw = imgFull.naturalWidth, bh = imgFull.naturalHeight;
      hunt.boardW = bw; hunt.boardH = bh;

      if (whip.active) {
        updateCameraWhip(dt);
      } else if (hunt.userZoomPan || whip.locked) {
        whip.velNorm *= 0.8;
        whip.lockPulse *= 0.8;
      } else {
        const targetFx = focusBox ? (focusBox[0] + focusBox[2] * 0.5) : bw * 0.5;
        const targetFy = focusBox ? (focusBox[1] + focusBox[3] * 0.5) : bh * 0.5;
        const targetZoom = focusBox ? (zoomToggle ? 2.65 : (hunt.done ? 1.85 : 1.14)) : 1.0;
        const k = 1 - Math.exp(-Math.max(0.004, dt) * 6.5);
        hunt.camFx += (targetFx - hunt.camFx) * k;
        hunt.camFy += (targetFy - hunt.camFy) * k;
        hunt.camZoom += (targetZoom - hunt.camZoom) * k;
        whip.velNorm *= 0.8;
        whip.lockPulse *= 0.8;
      }

      const baseScale = Math.min(vw / bw, vh / bh);
      const scale = baseScale * hunt.camZoom;
      const sw = bw * scale, sh = bh * scale;
      ox = vw / 2 - hunt.camFx * scale; oy = vh / 2 - hunt.camFy * scale;
      ox = sw <= vw ? (vw - sw) / 2 : Math.min(0, Math.max(vw - sw, ox));
      oy = sh <= vh ? (vh - sh) / 2 : Math.min(0, Math.max(vh - sh, oy));
      sx = sy = scale;
      activeView = { vx, vy, vw, vh, bw, bh, baseScale, scale, ox, oy, mode: "hunt", loupe };

      drawBoardView(imgFull, vx, vy, vw, vh, ox, oy, sw, sh);
      if (hunt.userZoomPan && hunt.camZoom > 1.04 && !hunt.running) {
        const zLbl = `${hunt.camZoom.toFixed(1)}x · DRAG TO PAN · DBL-CLICK RESET`;
        ctx.font = '700 9.5px "Cascadia Mono", Consolas, monospace';
        const zw = Math.ceil(ctx.measureText(zLbl).width + 14);
        ctx.fillStyle = "rgba(6,7,12,0.88)"; ctx.fillRect(vx + 10, vy + 34, zw, 18);
        ctx.strokeStyle = "#00F0FF"; ctx.strokeRect(vx + 10.5, vy + 34.5, zw - 1, 17);
        ctx.fillStyle = "#00F0FF"; ctx.fillText(zLbl, vx + 17, vy + 46);
      }
    } else {
      activeView = null;
      ctx.fillStyle = "#080A12";
      ctx.fillRect(vx, vy, vw, vh);
      ctx.font = '700 12px "Cascadia Mono", Consolas, monospace';
      const imgErr = hunt.useLiveImg ? liveBoardError : boardImgError;
      if (imgErr) {
        ctx.fillStyle = "#FF1E8A";
        ctx.fillText("BOARD IMAGE FAILED TO LOAD", vx + 24, vy + 38);
        ctx.font = '400 11px "Cascadia Mono", Consolas, monospace';
        ctx.fillStyle = "#E8EEF8";
        ctx.fillText(imgErr, vx + 24, vy + 58, vw - 48);
      } else {
        ctx.fillStyle = "#00F0FF";
        ctx.fillText("LOADING BOARD IMAGE...", vx + 24, vy + 38);
      }
    }
    ctx.strokeStyle = "rgba(232,238,248,0.55)"; ctx.strokeRect(vx + 0.5, vy + 0.5, vw - 1, vh - 1);

    const toScreen = (b) => [
      vx + b[0] * sx + ox,
      vy + b[1] * sy + oy,
      vx + (b[0] + b[2]) * sx + ox,
      vy + (b[1] + b[3]) * sy + oy,
    ];

    ctx.save();
    ctx.beginPath(); ctx.rect(boardClip.x, boardClip.y, boardClip.w, boardClip.h); ctx.clip();

    if (boardImgReady && whip.velNorm > 0.08) {
      const sm = Math.max(2, Math.round(whip.velNorm * 10)) * whip.dir;
      ctx.save();
      ctx.globalAlpha = Math.min(0.24, whip.velNorm * 0.22);
      ctx.drawImage(boardViewCanvas, vx - sm, vy, vw, vh);
      ctx.drawImage(boardViewCanvas, vx + sm, vy, vw, vh);
      ctx.fillStyle = "rgba(0,240,255,0.14)";
      ctx.fillRect(whip.dir > 0 ? vx : vx + vw - 18, vy, 18, vh);
      ctx.fillStyle = "rgba(255,30,138,0.14)";
      ctx.fillRect(whip.dir > 0 ? vx + vw - 18 : vx, vy, 18, vh);
      ctx.restore();

      const lineCols = [whip.accentCol, "#00F0FF", "#FF1E8A", "#FFFFFF"];
      for (let i = 0; i < 9; i++) {
        const ly = vy + 24 + Math.floor(hash1(i * 19.3 + Math.floor(t * 12)) * (boardClip.h - 48));
        const len = Math.round((56 + hash1(i * 7.1) * 190) * whip.velNorm);
        const lx = vx + Math.floor(hash1(i * 41.7 + t * 4.5) * Math.max(10, vw - len - 140));
        ctx.fillStyle = hexAlpha(lineCols[i % lineCols.length], (0.28 + whip.velNorm * 0.45).toFixed(2));
        ctx.fillRect(lx, ly, len, 1.5);
      }
      const wBadge = whip.dir > 0 ? "NEXT >>>" : "<<< PREV";
      ctx.fillStyle = "rgba(6,7,12,0.88)"; ctx.fillRect(vx + 10, vy + 10, 74, 18);
      ctx.strokeStyle = whip.accentCol; ctx.strokeRect(vx + 10.5, vy + 10.5, 73, 17);
      ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
      ctx.fillStyle = whip.accentCol; ctx.fillText(wBadge, vx + 18, vy + 23);
    }

    if (boardImgReady && hunt.running) drawLiveScan(boardClip, toScreen, nowS);

    const navOrdered = getFilteredMatches(true);
    const visibleClip = { x: boardClip.x, y: boardClip.y, w: Math.min(boardClip.w, overlayRight - boardClip.x), h: boardClip.h };
    let activeCtr = null;
    for (let k = 0; boardImgReady && k < navOrdered.length; k++) {
      const { m, origIdx } = navOrdered[k];
      const [x0, y0, x1, y1] = toScreen(m.box_xywh);
      const isSel = m === activeMatch;
      const cx = (x0 + x1) * 0.5, cy = (y0 + y1) * 0.5;
      const col = isProposal ? "#FFB800" : catColor(m.category_index ?? 0);
      if (isSel) activeCtr = { cx, cy, col };
      if (!isSel && (x1 < visibleClip.x || x0 > visibleClip.x + visibleClip.w || y1 < visibleClip.y || y0 > visibleClip.y + visibleClip.h)) {
        continue;
      }
      hunt.hitTargets.push({ idx: origIdx, x0: x0 - 16, y0: y0 - 16, x1: x1 + 16, y1: y1 + 16 });

      const shPct = m.score != null ? Math.round(Number(m.score) * 100) : null;
      const hasCausal = hasExplicitCausalProof(m);
      const isLogoRank = isRankCheckOrItem(m);
      const dropPct = hasCausal ? Math.round(Number(m.causal_drop) * 100) : null;
      const rawCat = String(m.category || "").toUpperCase();
      const catShort = hunt.categories.length > 1
        ? ` ${rawCat.length > 14 ? rawCat.slice(0, 13) + "…" : rawCat}`
        : "";
      const ruPct = m.runner_up != null ? Math.round(Number(m.runner_up) * 100) : null;
      const callStr = `${hunt.requests} CALL${hunt.requests === 1 ? "" : "S"}`;
      const topBoxLbl = isProposal
        ? (shPct != null ? `#${k + 1} · PROPOSAL ${shPct}%` : `#${k + 1} · PROPOSAL`)
        : (isLogoRank
          ? (shPct != null ? `#${k + 1} · RANK ${shPct}%` : `#${k + 1} · RANK`)
          : (hasCausal
            ? `#${k + 1}${catShort} · ${shPct ?? 0}% (-${dropPct}%)`
            : (shPct != null ? `#${k + 1}${catShort} · ${shPct}%` : `#${k + 1}${catShort} · VERIFIED`)));
      const botBoxLbl = isSel
        ? (isProposal
          ? "LOCAL PROPOSAL (UNVERIFIED · 0 API)"
          : (isLogoRank
            ? (hunt.running
              ? (shPct != null ? `RANK CHECK · ${shPct}%` : "RANK CHECK")
              : (ruPct != null ? `${callStr} · RUNNER-UP ${ruPct}%` : (hunt.requests > 0 ? `${callStr} · RANK VERIFIED` : "RANK VERIFIED")))
            : (hasCausal
              ? `SHOW ${shPct ?? 0}% -> HIDE ${Math.round(Number(m.hidden) * 100)}%`
              : (hunt.running
                ? (shPct != null ? `CHECKING · ${shPct}%` : "CHECKING")
                : (isAmbiguous
                  ? (shPct != null ? `CANDIDATE · SCORE ${shPct}%` : "CANDIDATE")
                  : (isPartial
                    ? (shPct != null ? `PARTIAL · SCORE ${shPct}%` : "PARTIAL HIT")
                    : (shPct != null ? `VERIFIED · SCORE ${shPct}%` : "VERIFIED")))))))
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
      if (isSel && !isProposal) {
        drawStar(x1 + 10, y0 - 10, 10 + Math.sin(t * 6) * 2, "#FFFFFF");
      }
    }
    if (boardImgReady && hunt.showVetoes && !isFailed) {
      const vetoCtr = drawVetoes(visibleClip, toScreen, loupe, isVeto);
      if (vetoCtr) activeCtr = vetoCtr;
    }
    if (hunt.running) drawLiveScanHud(vx + 10, vy + 10, closed ? vx + vw - 106 : loupeX - 10, nowS, dt);
    if (hunt.done && (isPartial || hunt.truncated)) {
      const warnW = Math.min(540, (normal ? loupeX - vx - 24 : vw - 24));
      drawTruncationBanner(vx + 10, vy + 10, warnW, hunt.stopReason);
    }
    ctx.restore();

    if (closed) {
      loupeBtnRects.restore = buttonRect(vx + vw - 98, vy + 10, 88, 24);
      drawPill(loupeBtnRects.restore, "+ LOUPE", "#00F0FF");
      hunt.actionTargets.push({ action: "loupe_restore", ...loupeBtnRects.restore });
    } else {
      const modelLbl = hunt.model || (hunt.isOffline ? "offline" : "jev-1.16.0");
      const demoTitle = hunt.isRecordedDemo ? `recorded run // ${modelLbl}` : `simulated demo // ${modelLbl}`;
      const loupeTitle = hunt.isOffline
        ? (hunt.isReplay ? "saved replay // local proposal" : "local proposal // rust + cv")
        : (hunt.isReplay ? `saved replay // ${modelLbl}` : (hunt.isDemo ? demoTitle : formatCliLabel(hunt.mode)));
      const lw = drawScene07Window(loupeX, loupeY, loupeW, loupeH, loupeTitle, {
        ghosts: minimized ? 0 : 1,
        dx: 12,
        dy: -10,
        barH: 28,
        pinkBar: isVeto || isFailed || Boolean(selectedVeto),
        amberBar: (isProposal || isPartial) && !selectedVeto,
        checker: false,
        interactive: true,
      });
      Object.assign(loupeBtnRects, lw.winBtns);
      hunt.actionTargets.push(
        { action: "loupe_min", ...lw.winBtns.min },
        { action: "loupe_max", ...lw.winBtns.max },
        { action: "loupe_close", ...lw.winBtns.close }
      );
      if (minimized) {
        hunt.actionTargets.push({ action: "loupe_restore", ...loupe, x1: lw.winBtns.min.x0 - 1 });
      } else {
        if (normal && activeCtr && activeCtr.cx >= vx && activeCtr.cx <= loupeX) {
          ctx.save();
          ctx.setLineDash([7, 4]); ctx.lineDashOffset = -t * 36;
          ctx.strokeStyle = activeCtr.col; ctx.lineWidth = 1.4;
          ctx.beginPath(); ctx.moveTo(activeCtr.cx + 16, activeCtr.cy); ctx.lineTo(loupeX, lw.iy + 108); ctx.stroke();
          ctx.restore();
          ctx.fillStyle = activeCtr.col; ctx.beginPath(); ctx.arc(loupeX, lw.iy + 108, 4, 0, Math.PI * 2); ctx.fill();
        }
        drawHuntLoupe(lw, imgFull, focusBox, activeMatch, navOrdered, isVeto, nowS, maximized);
      }
    }

    const ribW = normal ? loupeX - vx - 20 : vw - 16;
    const ribY = maximized ? loupeY + loupeH + 4 : vy + vh - 56;
    const ribAcc = (isProposal || isPartial) ? "#FFB800" : (isVerified ? "#CCFF00" : (isVeto || isFailed ? "#FF1E8A" : "#00F0FF"));
    if (ribbonOpacity > 0) {
      ctx.save();
      ctx.globalAlpha = ribbonOpacity;
      drawNarrativeRibbon(vx + 8, ribY, ribW, 48, hunt.stepNum, hunt.stageHead, hunt.storyLine, ribAcc, true);
      ctx.restore();
      hunt.actionTargets.push({ action: "ribbon_dismiss", ...buttonRect(vx + 8, ribY, ribW, 48) });
    }

    // Bottom Audio Deck + non-redundant Inspect Shortcut Strip
    drawAudioDeck(26, H - 54, 412, 44, t);
    drawKeyButtonBar(452, H - 54, W - 478, 44, [
      ["[<-] PREV", "step_prev"],
      ["[->] NEXT", "step_next"],
      [hunt.showVetoes ? "[V] VETOES" : "[V] VETOES OFF", "toggle_vetoes"],
      ["[TAB] ZOOM", "toggle_zoom"],
      ["[S] SEARCH", "toggle_sidebar"],
    ], ribAcc);
  }

  function drawHuntLoupe(lw, imgFull, focusBox, activeMatch, navOrdered, isVeto, nowS, maximized) {
    const veto = hunt.checks[hunt.selectedVetoIdx];
    const epi = currentEpistemicStatus();
    const isFailed = hunt.done && !hunt.running && epi === "failed";
    const isCancelled = isFailed && (
      hunt.status === "cancelled" || hunt.status === "canceled" ||
      hunt.decision === "cancelled" || hunt.decision === "canceled"
    );
    const isProposal = !isFailed && isProposalState();
    const isPartial = hunt.done && !hunt.running && !isFailed && !isProposal && epi === "partial";
    const isAmbiguous = hunt.done && !hunt.running && !isFailed && !isProposal && epi === "ambiguous";
    const reasons = veto ? failedCheckLines(veto) : [];
    const extraDetailLines = [];
    if (!veto && !isFailed) {
      if (hunt.comparative) {
        const comp = hunt.comparative;
        const mNone = comp.margin_vs_none == null ? "" : `MARGIN ${comp.margin_vs_none >= 0 ? "+" : ""}${Math.round(comp.margin_vs_none * 100)}%`;
        const ratio = comp.none_ratio == null ? "" : `RATIO ${Number(comp.none_ratio).toFixed(2)}x`;
        const anyEx = comp.p_any_exact == null ? "" : `ANY ${Math.round(comp.p_any_exact * 100)}%`;
        const cLine = ["COMP", mNone, ratio, anyEx].filter(Boolean).join(" · ");
        if (cLine !== "COMP") extraDetailLines.push(cLine);
      }
      if (hunt.whereRouting && Array.isArray(hunt.whereRouting.active_gates) && hunt.whereRouting.active_gates.length) {
        extraDetailLines.push("WHERE GATES · " + hunt.whereRouting.active_gates.join(" + ").toUpperCase());
      }
      if (isPartial || hunt.truncated) {
        extraDetailLines.push(`PARTIAL RESULTS · ${String(hunt.stopReason || "TRUNCATED").toUpperCase()}`);
      }
    }
    const activeAccent = (veto || isFailed) ? "#FF1E8A" : ((isProposal || isPartial) ? "#FFB800" : (activeMatch ? catColor(activeMatch.category_index ?? 0) : "#00F0FF"));
    const cx0 = lw.ix + 14, cy0 = lw.iy + 14, cw = lw.iw - 28;
    const extraShrink = reasons.length * 16 + extraDetailLines.length * 14;
    const ch = Math.max(96, (maximized ? 330 : 184) - extraShrink);
    const loupeBox = isFailed ? null : focusBox;
    if (loupeBox && imgFull && imgFull.complete && imgFull.naturalWidth > 0) {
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
    } else {
      ctx.fillStyle = "#0B0D16"; ctx.fillRect(cx0, cy0, cw, ch);
      ctx.font = '700 11px "Cascadia Mono", Consolas, monospace';
      ctx.fillStyle = (isVeto || isFailed) ? "#FF1E8A" : (isPartial ? "#FFB800" : "#00F0FF");
      const emptyCropTxt = isFailed
        ? (isCancelled ? "CANCELLED" : (hunt.status === "error" ? "STREAM ERROR" : "FAILED · EXIT 1"))
        : (isAmbiguous ? "AMBIGUOUS" : (isVeto ? "NO VERIFIED MATCH" : (isPartial ? "PARTIAL · 0 HITS" : "LIVE RADAR · SCANNING")));
      ctx.fillText(emptyCropTxt, cx0 + 24, cy0 + ch / 2);
    }
    ctx.strokeStyle = activeAccent; ctx.strokeRect(cx0 + 0.5, cy0 + 0.5, cw - 1, ch - 1);

    ctx.font = '700 11px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#FFFFFF";
    if (veto) {
      const isLogoRank = isRankCheckOrItem(veto);
      const vetoHasCausal = hasExplicitCausalProof(veto);
      const rankDesc = isLogoRank ? rankVetoDescriptor(veto) : null;
      const heading = isLogoRank
        ? `RUNNER-UP #${veto.index + 1} · [${veto.box[0]}, ${veto.box[1]}] · ${rankDesc.tag}`
        : `VETO #${veto.index + 1} · [${veto.box[0]}, ${veto.box[1]}] · REJECTED`;
      ctx.fillText(heading, cx0, cy0 + ch + 18, navOrdered.length ? cw - 122 : cw);
      if (navOrdered.length) {
        const back = buttonRect(cx0 + cw - 114, cy0 + ch + 4, 114, 21);
        drawPill(back, isAmbiguous ? "[CANDIDATES]" : "[BACK TO HITS]", "#00F0FF");
        hunt.actionTargets.push({ action: "back_to_hits", ...back });
      }
      const audit = [
        veto.identity_choice === "exact_match" ? "CHOICE" : String(veto.identity_choice || "").replace(/[_-]+/g, " ").toUpperCase(),
        matchAuditLabel(veto, reasons.length ? 2 : 1),
      ].filter(Boolean).join(" · ");
      ctx.font = '700 11px "Cascadia Mono", Consolas, monospace';
      ctx.fillStyle = activeAccent;
      if (audit) ctx.fillText(audit, cx0, cy0 + ch + 33, cw);
      const rankExtra = isLogoRank
        ? [
            veto.rank != null ? `RANK #${veto.rank}` : "",
            veto.stroke_distance != null ? `STROKE ${veto.stroke_distance.toFixed(2)}px` : "",
            veto.eligible_score != null ? `ELIG ${Math.round(veto.eligible_score * 100)}%` : "",
          ].filter(Boolean).join(" · ")
        : "";
      const vScPct = veto.score != null ? Math.round(Number(veto.score) * 100) : null;
      const scores = isLogoRank
        ? `LOGO RANK SCORE ${vScPct ?? 0}% · ${rankExtra || "NOT SELECTED"}`
        : (vetoHasCausal
          ? `SHOW ${vScPct ?? 0}% -> HIDE ${Math.round(Number(veto.hidden) * 100)}%`
          : `CHECK SCORE ${vScPct != null ? vScPct + "%" : "—"} · REJECTED`);
      const retry = veto.verificationMethod === "context_retry" ? "CONTEXT RETRY · " : "";
      ctx.fillText(retry + scores, cx0, cy0 + ch + (audit ? 47 : 34), cw);
      ctx.fillStyle = "#FFFFFF";
      reasons.forEach((line, i) => ctx.fillText(line, cx0, cy0 + ch + 62 + i * 16, cw));
    } else if (activeMatch) {
      const navPos = Math.max(0, navOrdered.findIndex(item => item.origIdx === hunt.selectedMatchIdx));
      const catBadge = activeMatch.category ? ` · ${activeMatch.category.slice(0, 14).toUpperCase()}` : "";
      ctx.fillText(`#${navPos + 1}/${Math.max(1, navOrdered.length)}${catBadge} · [${activeMatch.box_xywh[0]}, ${activeMatch.box_xywh[1]}]`, cx0, cy0 + ch + 20);
      const shPct = activeMatch.score != null ? Math.round(Number(activeMatch.score) * 100) : null;
      const hasCausal = hasExplicitCausalProof(activeMatch);
      const isRankItem = isRankCheckOrItem(activeMatch);
      const hiPct = hasCausal ? Math.round(Number(activeMatch.hidden) * 100) : null;
      const drPct = hasCausal ? Math.round(Number(activeMatch.causal_drop) * 100) : null;
      ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
      ctx.fillStyle = activeAccent;
      const audHead = matchAuditLabel(activeMatch);
      if (isProposal) {
        ctx.fillText(shPct != null ? `LOCAL PROPOSAL (UNVERIFIED) · CORR ${shPct}%` : "LOCAL PROPOSAL (UNVERIFIED)", cx0, cy0 + ch + 36, cw);
      } else if (isRankItem) {
        const ruPct = activeMatch.runner_up != null ? Math.round(Number(activeMatch.runner_up) * 100) : null;
        const parts = [
          activeMatch.rank != null ? `RANK #${activeMatch.rank}` : (hunt.running ? "RANK CHECK" : "RANK VERIFIED"),
          shPct != null ? (`SCORE ${shPct}%` + (ruPct != null ? ` VS ${ruPct}%` : "")) : "",
          activeMatch.stroke_distance != null ? `STROKE ${activeMatch.stroke_distance.toFixed(2)}px` : "",
          activeMatch.eligible_score != null ? `ELIG ${Math.round(activeMatch.eligible_score * 100)}%` : "",
        ].filter(Boolean);
        ctx.fillText(parts.join(" · "), cx0, cy0 + ch + 36, cw);
      } else if (!hasCausal) {
        const neutralHead = hunt.running
          ? "CHECKING"
          : (isAmbiguous ? "CANDIDATE" : (isPartial ? "PARTIAL HIT" : "VERIFIED"));
        const parts = [
          audHead || neutralHead,
          shPct != null ? `SCORE ${shPct}%` : "",
        ].filter(Boolean);
        ctx.fillText(parts.join(" · "), cx0, cy0 + ch + 36, cw);
      } else if (audHead) {
        ctx.fillText(`${audHead} · ${shPct ?? 0}%->${hiPct}% (-${drPct}%)`, cx0, cy0 + ch + 36, cw);
      } else {
        ctx.fillText(`SHOW ${shPct ?? 0}% -> HIDE ${hiPct}% (DROP -${drPct}%)`, cx0, cy0 + ch + 36, cw);
      }
      ctx.fillStyle = "#FFB800";
      extraDetailLines.forEach((line, i) => ctx.fillText(line, cx0, cy0 + ch + 50 + i * 14, cw));
    } else if (isFailed) {
      const failHead = isCancelled ? "SEARCH CANCELLED" : "FAILED · EXIT 1";
      ctx.fillText(failHead, cx0, cy0 + ch + 20, cw);
      ctx.font = '400 10px "Cascadia Mono", Consolas, monospace';
      ctx.fillStyle = "#FF1E8A";
      const failLine = hunt.error || (isCancelled ? "Search cancelled before completion." : "Search failed before verification completed.");
      ctx.fillText(failLine, cx0, cy0 + ch + 36, cw);
    } else {
      ctx.fillText(hunt.done ? noResultReason(hunt.decision) : "LIVE RADAR · SCANNING", cx0, cy0 + ch + 20, cw);
      ctx.font = '400 10px "Cascadia Mono", Consolas, monospace';
      ctx.fillStyle = isVeto ? "#FF1E8A" : "#00F0FF";
      const hint = hunt.rankedVetoes.length ? "Select a pink box to inspect its checks." : "Press [S] to refine your search.";
      const scanModel = hunt.model || (hunt.isOffline ? "offline" : "jev-1.16.0");
      ctx.fillText(hunt.done ? hint : `Scanning native-res tiles on ${scanModel}`, cx0, cy0 + ch + 36, cw);
      ctx.fillStyle = "#FFB800";
      extraDetailLines.forEach((line, i) => ctx.fillText(line, cx0, cy0 + ch + 50 + i * 14, cw));
    }

    const galleryY = cy0 + ch + (veto ? 63 + reasons.length * 16 : (maximized ? 54 : 58) + extraDetailLines.length * 14);
    ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#6E7A90";
    const allNavRank = navOrdered.length > 0 && navOrdered.every(x => isRankCheckOrItem(x.m));
    const galleryHeading = isFailed
      ? (isCancelled ? "RUN CANCELLED" : "RUN FAILED")
      : (isAmbiguous
        ? "POSSIBLE MATCHES"
        : navOrdered.length > 0
          ? (isProposal
            ? "LOCAL PROPOSAL (UNVERIFIED)"
            : (allNavRank ? (hunt.running ? "RANK CHECK" : "RANK VERIFIED") : (isPartial ? "PARTIAL MATCHES" : "VERIFIED MATCHES")))
          : "CANDIDATE CHECKS");
    ctx.fillText(galleryHeading, cx0, galleryY);
    if (!isFailed && navOrdered.length > 1) {
      ctx.fillStyle = "#CCFF00";
      ctx.fillText("[<- / ->]", cx0 + cw - 54, galleryY);
    }
    const colW = maximized ? (cw - 20) / 2 : cw;
    const colX = j => cx0 + (maximized && j % 2 ? colW + 20 : 0);
    const rowY = j => galleryY + 14 + Math.floor(j / (maximized ? 2 : 1)) * 43;
    const barH = maximized ? 10 : 6;

    if (isFailed) {
      ctx.font = '400 10px "Cascadia Mono", Consolas, monospace';
      ctx.fillStyle = "#9AA8BE";
      ctx.fillText(
        isCancelled
          ? "Preliminary checks cleared on cancellation."
          : "Preliminary checks discarded on failure.",
        cx0,
        galleryY + 20,
        cw
      );
    } else if (navOrdered.length > 0) {
      const selNavIdx = Math.max(0, navOrdered.findIndex(item => item.origIdx === hunt.selectedMatchIdx));
      const pageStart = Math.max(0, Math.min(navOrdered.length - 4, selNavIdx - 1));
      const slice = navOrdered.slice(pageStart, pageStart + 4);
      for (let j = 0; j < slice.length; j++) {
        const navIdx = pageStart + j;
        const { m, origIdx } = slice[j];
        const sel = m === activeMatch;
        const mCol = isProposal ? "#FFB800" : catColor(m.category_index ?? 0);
        const rx = colX(j), ry = rowY(j);
        hunt.chipTargets.push({ idx: origIdx, x0: rx - 4, y0: ry - 4, x1: rx + colW + 4, y1: ry + 34 });
        if (sel) {
          ctx.fillStyle = "rgba(18,24,28,0.94)"; ctx.fillRect(rx - 4, ry - 4, colW + 8, 38);
          ctx.strokeStyle = mCol; ctx.strokeRect(rx - 3.5, ry - 3.5, colW + 7, 37);
          ctx.fillStyle = mCol; ctx.fillRect(rx - 4, ry - 4, 3, 38);
        }
        const sh = m.score != null ? Number(m.score) : 0;
        const shTxt = m.score != null ? `${Math.round(sh * 100)}%` : "—";
        const mHasCausal = hasExplicitCausalProof(m);
        const mIsRank = isRankCheckOrItem(m);
        ctx.font = '700 10.5px "Cascadia Mono", Consolas, monospace';
        ctx.fillStyle = sel ? "#FFFFFF" : "#D6DFEE";
        const cLabel = String(m.category || "");
        const cShort = cLabel.length > 14 ? cLabel.slice(0, 13) + "…" : cLabel;
        const cPrefix = hunt.categories.length > 1 ? ` ${cShort}` : ` [${m.box_xywh[0]}, ${m.box_xywh[1]}]`;
        ctx.fillText(`#${navIdx + 1}${cPrefix}`, rx + 4, ry + 10);
        const stxt = isProposal
          ? `${shTxt} PROPOSAL`
          : (mIsRank
            ? `${shTxt} ${hunt.running ? "RANK CHECK" : "RANK VERIFIED"}`
            : (mHasCausal
              ? `${shTxt} -> ${Math.round(Number(m.hidden) * 100)}% ${isAmbiguous ? "PASS" : (isPartial ? "HIT" : "LOCK")}`
              : `${shTxt} ${hunt.running ? "CHECK" : (isAmbiguous ? "CANDIDATE" : (isPartial ? "HIT" : "VERIFIED"))}`));
        ctx.fillStyle = mCol;
        ctx.fillText(stxt, rx + colW - 4 - ctx.measureText(stxt).width, ry + 10);
        drawProbBar(rx + 4, ry + 20, colW - 8, sh, sel, false, barH);
      }
    } else {
      for (let j = 0; j < Math.min(4, hunt.checks.length); j++) {
        const rx = colX(j), ry = rowY(j);
        const ck = hunt.checks[j];
        const ckSc = ck.score != null ? Number(ck.score) : 0;
        const ckShTxt = ck.score != null ? `${Math.round(ckSc * 100)}%` : "—";
        const ckHasCausal = hasExplicitCausalProof(ck);
        const ckIsRank = isRankCheckOrItem(ck);
        ctx.font = '700 10.5px "Cascadia Mono", Consolas, monospace';
        ctx.fillStyle = "#D6DFEE";
        ctx.fillText(`CHECK #${j + 1}`, rx + 4, ry + 10);
        // Never emit RANK VERIFIED or LOCK when navOrdered is empty (no verified matches!).
        const stxt = ckIsRank
          ? `${ckShTxt} ${ck.accepted ? "RANK CHECK" : rankVetoDescriptor(ck).tag}`
          : (ckHasCausal
            ? `${ckShTxt} -> ${Math.round(Number(ck.hidden) * 100)}% ${ck.accepted ? "CHECK PASS" : "VETO"}`
            : `${ckShTxt} ${ck.accepted ? "CHECK PASS" : "VETO"}`);
        ctx.fillStyle = ck.accepted ? "#00F0FF" : "#FF1E8A";
        ctx.fillText(stxt, rx + colW - 4 - ctx.measureText(stxt).width, ry + 10);
        drawProbBar(rx + 4, ry + 20, colW - 8, ckSc, ck.accepted, !ck.accepted, barH);
      }
    }

    ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#E8EEF8";
    const demoFooterTag = hunt.isRecordedDemo ? "RECORDED JEV RUN" : "SIMULATED DEMO";
    const footer = isProposal ? "UNVERIFIED LOCAL PROPOSAL · 0 API"
      : (hunt.isDemo ? `${demoFooterTag} · ${hunt.requests} req · ${formatCostUsd(hunt.costUsd)}`
        : `${hunt.requests} req · ${formatTokensLower(hunt.tokens)} · ${formatCostUsd(hunt.costUsd)}`);
    ctx.fillText(`${speedText(nowS * 1000)} · ${hunt.isReplay ? "REPLAY · " : ""}${footer}`, cx0, lw.iy + lw.ih - 12, cw);
  }

  function renderWorkspace(t) {
    ctx.fillStyle = "#06060A";
    ctx.fillRect(0, 0, W, H);
    drawEdgeRails(t);

    const hasBoardError = Boolean(boardLoadError || workspaceImgError);
    const boards = Array.isArray(libraryState.boards) ? libraryState.boards : [];
    const selBoard = boards.find(b => b.id === libraryState.selected_board_id) || boards[0] || null;
    const isDefaultSelected = !selBoard || selBoard.id === "default:typesafe";
    let img = null;
    let label = workspaceImgLabel || "No image selected";
    if (!hasBoardError && workspaceImgReady && workspaceImg.naturalWidth > 0) {
      img = workspaceImg;
    } else if (!hasBoardError && isDefaultSelected && boards.length > 0 && boardReady && boardImg.naturalWidth > 0) {
      img = boardImg;
      label = `TypeSafe Board (${img.naturalWidth}x${img.naturalHeight})`;
    }

    ctx.fillStyle = "rgba(9,11,18,0.92)";
    ctx.fillRect(26, 12, W - 52, 30);
    ctx.strokeStyle = hasBoardError ? "rgba(255,30,138,0.65)" : "rgba(0,240,255,0.45)";
    ctx.lineWidth = 1;
    ctx.strokeRect(26.5, 12.5, W - 53, 29);
    ctx.fillStyle = hasBoardError ? "#FF1E8A" : "#00F0FF";
    ctx.fillRect(26, 12, 4, 30);
    ctx.font = '700 11px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = hasBoardError ? "#FF1E8A" : "#FFFFFF";
    const modeTag = huntMode === "logo" ? "LOGO MATCH" : (huntMode === "find" ? "FIND ONE" : "FIND ALL");
    const statusTag = hasBoardError
      ? "BOARD ERROR"
      : (img ? "READY" : (boards.length === 0 ? "NO IMAGE" : "LOADING"));
    ctx.fillText(`${statusTag}  ·  ${modeTag}  //  ${label}`, 42, 31);
    const keyReady = hasEnvKey || hasSavedKey;
    const rightTxt = hasEnvKey ? "ENV API KEY READY" : (hasSavedKey ? "SAVED API KEY READY" : "BYO KEY OR OFFLINE PROPOSAL");
    ctx.fillStyle = keyReady ? "#CCFF00" : "#9AA8BE";
    const rw = ctx.measureText(rightTxt).width;
    ctx.fillText(rightTxt, W - 38 - rw, 31);

    const vx = 26, vy = 52, vw = W - 52, vh = H - 118;
    ctx.fillStyle = "#040508";
    ctx.fillRect(vx, vy, vw, vh);
    if (img) {
      const bw = img.naturalWidth, bh = img.naturalHeight;
      const imgKey = `${img.src}|${bw}x${bh}`;
      if (wsCam.imgKey !== imgKey) {
        wsCam.imgKey = imgKey;
        wsCam.zoom = 1.0;
        wsCam.fx = bw * 0.5;
        wsCam.fy = bh * 0.5;
      }
      const baseScale = Math.min(vw / bw, vh / bh);
      const scale = baseScale * wsCam.zoom;
      const sw = bw * scale, sh = bh * scale;
      let ox = vw * 0.5 - wsCam.fx * scale;
      let oy = vh * 0.5 - wsCam.fy * scale;
      ox = sw <= vw ? (vw - sw) * 0.5 : Math.min(0, Math.max(vw - sw, ox));
      oy = sh <= vh ? (vh - sh) * 0.5 : Math.min(0, Math.max(vh - sh, oy));
      activeView = { vx, vy, vw, vh, bw, bh, baseScale, scale, ox, oy, mode: "workspace", loupe: null };

      drawBoardView(img, vx, vy, vw, vh, ox, oy, sw, sh);
      ctx.save();
      ctx.beginPath(); ctx.rect(vx, vy, vw, vh); ctx.clip();
      if (wsCam.revealAt > 0) {
        const rev = easeExpoOut(clamp01((t - wsCam.revealAt) / 0.36));
        drawBayerCurtain(vx, vy, vw, vh, rev);
      }
      ctx.strokeStyle = "rgba(255,30,138,0.65)";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(vx + ox + 0.5, vy + oy + 0.5, sw - 1, sh - 1);
      if (wsCam.zoom > 1.04) {
        const zLbl = `${wsCam.zoom.toFixed(1)}x · SCROLL ZOOM · DRAG PAN · DBL-CLICK RESET`;
        ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
        const zw = Math.ceil(ctx.measureText(zLbl).width + 14);
        ctx.fillStyle = "rgba(6,7,12,0.88)"; ctx.fillRect(vx + 10, vy + 10, zw, 20);
        ctx.strokeStyle = "#00F0FF"; ctx.strokeRect(vx + 10.5, vy + 10.5, zw - 1, 19);
        ctx.fillStyle = "#00F0FF"; ctx.fillText(zLbl, vx + 17, vy + 24);
      }
      ctx.restore();
      ctx.strokeStyle = "rgba(232,238,248,0.35)"; ctx.lineWidth = 1;
      ctx.strokeRect(vx + 0.5, vy + 0.5, vw - 1, vh - 1);
    } else {
      activeView = null;
      wsCam.imgKey = "";
      wsCam.zoom = 1.0;
      ctx.font = '700 14px "Cascadia Mono", Consolas, monospace';
      if (hasBoardError) {
        ctx.fillStyle = "#FF1E8A";
        ctx.fillText("BOARD IMAGE FAILED TO LOAD", vx + 30, vy + 44);
        ctx.font = '400 12px "Cascadia Mono", Consolas, monospace';
        ctx.fillStyle = "#E8EEF8";
        ctx.fillText(workspaceImgError || "Could not load selected board image.", vx + 30, vy + 68, vw - 60);
      } else {
        ctx.fillStyle = "#9AA8BE";
        ctx.fillText(
          boards.length === 0
            ? "No images in library. Drop an image in the sidebar or click Restore defaults."
            : "Loading image preview...",
          vx + 30,
          vy + 44
        );
      }
    }

    drawAudioDeck(26, H - 54, 412, 44, t);
    const hintLine = hasBoardError
      ? "Select another board image or re-upload from the Search panel."
      : (huntMode === "logo"
        ? "Select a logo. Run with Jev or test offline local proposal."
        : huntMode === "find"
          ? "Describe one target or select a target image."
          : "Use commas between targets or select images.");
    const buttonsX = 886;
    ctx.font = '700 12px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = "#E8EEF8";
    ctx.fillText(hintLine, 456, H - 28, buttonsX - 468);
    const wsButtons = hasBoardError
      ? [["[S] SEARCH", "toggle_sidebar"]]
      : [["[TAB] ZOOM", "toggle_zoom"], ["[S] SEARCH", "toggle_sidebar"]];
    drawKeyButtonBar(buttonsX, H - 54, W - 26 - buttonsX, 44, wsButtons, hasBoardError ? "#FF1E8A" : "#00F0FF");
  }

  function renderHunt(t, dt) {
    if (hunt.viewMode === "arrange") renderHuntArrange(t, dt);
    else renderHuntInspect(t, dt);
  }

  function renderCurrentScene(scene, t, dt) {
    if (scene === "hunt") renderHunt(t, dt);
    else renderWorkspace(t);
  }

  // ---- Main Locked 60 FPS Animation Loop ----
  let lastTs = performance.now();
  function tick(now) {
    ctx.setTransform(renderScale, 0, 0, renderScale, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    activeView = null;
    keyButtonTargets.length = 0;
    loupeBtnRects.min = loupeBtnRects.max = loupeBtnRects.close = loupeBtnRects.restore = null;
    const dt = Math.min(0.05, Math.max(0.001, (now - lastTs) / 1000));
    lastTs = now;
    const t = now / 1000;

    if (sceneElapsed < 3.4) {
      sceneElapsed = Math.min(3.4, sceneElapsed + dt);
    }

    sampleEQ(t);
    renderCurrentScene(currentScene, t, dt);

    if (wipeT < 1.0) {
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
    }

    window.__jevFrameCount++;
    fpsCount++;
    if (now - fpsLast >= 500) {
      const fps = Math.round((fpsCount * 1000) / (now - fpsLast));
      window.__jevFps = fps;
      fpsPill.textContent = `${fps} FPS`;
      fpsCount = 0; fpsLast = now;
    }
    requestAnimationFrame(tick);
  }

  function switchSceneLocal(scene) {
    prevSnapCtx.setTransform(1, 0, 0, 1, 0, 0);
    prevSnapCtx.drawImage(canvas, 0, 0);
    currentScene = scene;
    sceneElapsed = 0;
    wipeT = 0;
    hunt.lastHoveredCardIdx = -1;
    updateDockButtons();
  }

  function updateReplayButton() {
    if (!btnOpenReplay) return;
    btnOpenReplay.disabled = !activeReplayUrl;
  }

  function updateDockButtons() {
    if (btnSidebar) {
      btnSidebar.classList.toggle("active", !sidebarEl.classList.contains("collapsed"));
    }
    if (btnToysDemo) {
      btnToysDemo.style.display = hasToysBatch ? "inline-flex" : "none";
    }
    if (btnQuit) {
      btnQuit.style.display = hasTerminalHost ? "inline-flex" : "none";
      btnQuit.disabled = !hasTerminalHost;
    }
    updateReplayButton();
  }

  async function sendKey(k) {
    try {
      await fetch("/api/key", {
        method: "POST",
        headers: csrfHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify({ key: k })
      });
    } catch (_) {}
  }

  window.openActiveReplay = () => {
    if (!activeReplayUrl) {
      setStatus("Run a search or select a saved run with a replay first.", false);
      return;
    }
    window.open(activeReplayUrl, "_blank", "noopener");
  };

  window.toggleSearchPanel = () => {
    sidebarEl.classList.toggle("collapsed");
    updateDockButtons();
  };

  window.toggleCropMode = () => {
    if (currentScene === "hunt" && hunt.viewMode === "arrange") {
      return toggleArrangeIsolate();
    }
    sfx.shutterClick(false);
    if (currentScene === "hunt" && (hunt.matches.length > 0 || hunt.done)) {
      hunt.arrangeIsolate = true;
      enterArrangeMode();
    } else {
      setStatus(hunt.running ? "Waiting for matches to show in Match Grid." : "Run a search to open tight crops in Match Grid.", false);
    }
  };

  window.toggleArrangeMode = async () => {
    if (!audioUnlocked && !isMuted) window.unlockAudio();
    if (currentScene === "hunt" && (hunt.matches.length > 0 || hunt.done)) {
      if (hunt.viewMode === "arrange") {
        const nav = getFilteredMatches(true);
        const idx = nav.length > 0 ? (nav.some(x => x.origIdx === hunt.selectedMatchIdx) ? hunt.selectedMatchIdx : nav[0].origIdx) : hunt.selectedMatchIdx;
        diveIntoMatch(idx);
      } else {
        enterArrangeMode();
      }
      updateDockButtons();
      return;
    }
    if (inspectionItems().length > 0) {
      paused = true;
      switchSceneLocal("hunt");
      enterArrangeMode();
      updateDockButtons();
      return;
    }
    setStatus("Run a search (or click any Saved Run to replay) to open Match Grid.", false);
  };

  window.stepScene = (dir) => {
    if (!audioUnlocked && !isMuted) window.unlockAudio();
    if (currentScene === "hunt") {
      if (hunt.viewMode === "arrange") {
        const filtered = getFilteredMatches(true);
        const totalPages = Math.max(1, Math.ceil(filtered.length / 12));
        if (totalPages > 1) {
          hunt.arrangePage = (hunt.arrangePage + dir + totalPages) % totalPages;
        } else {
          cycleCategoryFilter(dir);
        }
        return;
      }
      if (stepWhipInspect(dir)) return;
    }
  };

  window.toggleZoom = () => {
    sfx.unlock(); sfx.shutterClick(false);
    if (currentScene === "workspace") {
      if (!activeView || boardLoadError || workspaceImgError) return;
      wsCam.zoom = wsCam.zoom > 1.05 ? 1.0 : 2.2;
      if (wsCam.zoom <= 1.05 && activeView) { wsCam.fx = activeView.bw * 0.5; wsCam.fy = activeView.bh * 0.5; }
      return;
    }
    whip.active = whip.locked = false;
    hunt.userZoomPan = false;
    zoomToggle = !zoomToggle;
    sendKey("tab");
  };

  window.toggleSfx = () => {
    sfxMuted = !sfxMuted;
    sfx.setMuted(sfxMuted);
    if (!sfxMuted) { sfx.unlock(); sfx.shutterClick(true); }
    applyAudio();
  };

  window.toggleMute = () => {
    isMuted = !isMuted; audioUnlocked = true; audioBanner.style.display = "none";
    sfx.unlock(); sfx.shutterClick(!isMuted);
    applyAudio(); sendKey("m");
  };

  window.quitApp = () => {
    if (hasTerminalHost) sendKey("q");
  };

  function inRect(x, y, r) {
    return Boolean(r && x >= r.x0 && x <= r.x1 && y >= r.y0 && y <= r.y1);
  }
  function canvasButtonAt(mx, my) {
    const hit = b => inRect(mx, my, b);
    return keyButtonTargets.find(hit) || (currentScene === "hunt" && hunt.actionTargets.find(hit));
  }
  function inViewport(mx, my, av) {
    if (!av) return false;
    if (mx < av.vx || mx > av.vx + av.vw || my < av.vy || my > av.vy + av.vh) return false;
    if (inRect(mx, my, av.loupe) || inRect(mx, my, loupeBtnRects.restore)) return false;
    return true;
  }
  function clampCamFocal(fx, fy, zoom, av) {
    const sc = av.baseScale * zoom;
    const sw = av.bw * sc, sh = av.bh * sc;
    const cFx = sw <= av.vw ? av.bw * 0.5 : Math.max(av.vw * 0.5 / sc, Math.min(av.bw - av.vw * 0.5 / sc, fx));
    const cFy = sh <= av.vh ? av.bh * 0.5 : Math.max(av.vh * 0.5 / sc, Math.min(av.bh - av.vh * 0.5 / sc, fy));
    return [cFx, cFy];
  }
  function canvasCoords(ev) {
    const rect = canvas.getBoundingClientRect();
    return [
      ((ev.clientX - rect.left) / Math.max(1, rect.width)) * W,
      ((ev.clientY - rect.top) / Math.max(1, rect.height)) * H,
    ];
  }

  canvas.addEventListener("pointerdown", (ev) => {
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
    try { canvas.setPointerCapture(ev.pointerId); } catch (_) {}
  });

  canvas.addEventListener("pointermove", (ev) => {
    const [mx, my] = canvasCoords(ev);
    mouseX = mx; mouseY = my;
    if (panDrag.active && activeView && activeView.mode === panDrag.mode) {
      const dx = mx - panDrag.startMx;
      const dy = my - panDrag.startMy;
      if (!panDrag.moved && Math.hypot(dx, dy) > 3) panDrag.moved = true;
      if (panDrag.moved) {
        const curZ = panDrag.mode === "workspace" ? wsCam.zoom : hunt.camZoom;
        const [nFx, nFy] = clampCamFocal(
          panDrag.startFx - dx / Math.max(1e-6, panDrag.scale),
          panDrag.startFy - dy / Math.max(1e-6, panDrag.scale),
          curZ,
          activeView
        );
        if (panDrag.mode === "workspace") {
          wsCam.fx = nFx; wsCam.fy = nFy;
        } else {
          hunt.ribbonDismissed = true;
          whip.active = whip.locked = false;
          hunt.userZoomPan = true;
          hunt.camFx = nFx; hunt.camFy = nFy;
        }
        canvas.style.cursor = "grabbing";
        return;
      }
    }
    if (inRect(mx, my, audioMuteRect) || canvasButtonAt(mx, my)) {
      canvas.style.cursor = "pointer";
      return;
    }
    if (currentScene === "hunt") {
      const hit = r => inRect(mx, my, r);
      const hovered = hunt.viewMode === "arrange"
        ? hunt.cardTargets.some(hit) || hunt.pillTargets.some(hit)
        : hunt.chipTargets.some(hit) || (inViewport(mx, my, activeView) &&
          (hunt.hitTargets.some(hit) || hunt.vetoTargets.some(hit)));
      if (hovered) { canvas.style.cursor = "pointer"; return; }
    }
    if ((currentScene === "workspace" || (currentScene === "hunt" && hunt.viewMode === "inspect")) && inViewport(mx, my, activeView)) {
      const curZ = currentScene === "workspace" ? wsCam.zoom : hunt.camZoom;
      canvas.style.cursor = curZ > 1.02 ? "grab" : "zoom-in";
      return;
    }
    canvas.style.cursor = "default";
  });

  function endPanDrag() {
    if (!panDrag.active) return;
    if (panDrag.moved) suppressNextClick = true;
    const pid = panDrag.pointerId;
    panDrag.active = false;
    panDrag.moved = false;
    panDrag.pointerId = null;
    try { if (pid !== null) canvas.releasePointerCapture(pid); } catch (_) {}
  }
  canvas.addEventListener("pointerup", endPanDrag);
  canvas.addEventListener("pointercancel", endPanDrag);
  canvas.addEventListener("mouseleave", () => {
    if (!panDrag.active) {
      mouseX = -1000; mouseY = -1000; hunt.lastHoveredCardIdx = -1; canvas.style.cursor = "default";
    }
  });

  canvas.addEventListener("dblclick", (ev) => {
    const [mx, my] = canvasCoords(ev);
    if (!activeView || !inViewport(mx, my, activeView)) return;
    sfx.unlock(); sfx.shutterClick(false);
    if (activeView.mode === "workspace") {
      wsCam.zoom = 1.0; wsCam.fx = activeView.bw * 0.5; wsCam.fy = activeView.bh * 0.5;
    } else if (activeView.mode === "hunt") {
      whip.active = whip.locked = false;
      hunt.userZoomPan = false; zoomToggle = false;
    }
  });

  canvas.addEventListener("wheel", (ev) => {
    if (currentScene === "hunt" && hunt.viewMode === "arrange") {
      const filtered = getFilteredMatches(true);
      const totalPages = Math.max(1, Math.ceil(filtered.length / 12));
      if (totalPages <= 1) return;
      ev.preventDefault();
      hunt.arrangePage = Math.max(0, Math.min(totalPages - 1, hunt.arrangePage + (ev.deltaY > 0 ? 1 : -1)));
      return;
    }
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
    if (av.mode === "workspace") {
      wsCam.zoom = newZoom;
      wsCam.fx = nFx;
      wsCam.fy = nFy;
    } else {
      hunt.ribbonDismissed = true;
      whip.active = whip.locked = false;
      hunt.userZoomPan = true;
      hunt.camZoom = newZoom;
      hunt.camFx = nFx;
      hunt.camFy = nFy;
    }
  }, { passive: false });

  function runCanvasAction(action) {
    sfx.unlock();
    if (action === "toggle_zoom") return window.toggleZoom();
    if (action === "open_crops" || action === "toggle_isolate") return window.toggleCropMode();

    sfx.shutterClick(false);
    switch (action) {
      case "ribbon_dismiss": hunt.ribbonDismissed = true; break;
      case "toggle_vetoes":
        hunt.showVetoes = !hunt.showVetoes;
        if (!hunt.showVetoes) {
          hunt.vetoTargets = [];
          clearVetoSelection();
        }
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
      case "page_next": {
        const pages = Math.max(1, Math.ceil(getFilteredMatches(true).length / 12));
        hunt.arrangePage = Math.min(pages - 1, hunt.arrangePage + 1);
        break;
      }
      case "loupe_min":
        hunt.loupeState = hunt.loupeState === "minimized" ? "normal" : "minimized";
        break;
      case "loupe_max":
        hunt.loupeState = hunt.loupeState === "maximized" ? "normal" : "maximized";
        break;
      case "loupe_close": hunt.loupeState = "closed"; break;
      case "loupe_restore": hunt.loupeState = "normal"; break;
    }
  }

  canvas.addEventListener("click", (ev) => {
    if (suppressNextClick) { suppressNextClick = false; return; }
    const [mx, my] = canvasCoords(ev);
    if (inRect(mx, my, audioMuteRect)) {
      window.toggleMute();
      return;
    }
    const button = canvasButtonAt(mx, my);
    if (button) return runCanvasAction(button.action);
    if (currentScene !== "hunt") return;

    if (hunt.viewMode === "arrange") {
      for (const p of hunt.pillTargets) {
        if (mx >= p.x0 && mx <= p.x1 && my >= p.y0 && my <= p.y1) {
          hunt.activeCatFilter = p.catIdx;
          hunt.arrangePage = 0;
          return;
        }
      }
      for (const card of hunt.cardTargets) {
        if (mx >= card.x0 && mx <= card.x1 && my >= card.y0 && my <= card.y1) {
          diveIntoMatch(card.origIdx);
          return;
        }
      }
      return;
    }

    for (const c of hunt.chipTargets) {
      if (mx >= c.x0 && mx <= c.x1 && my >= c.y0 && my <= c.y1) {
        triggerCameraWhip(c.idx, 0, "whip");
        return;
      }
    }
    if (!inViewport(mx, my, activeView)) return;
    const v = vetoAt(mx, my);
    if (v) {
      hunt.selectedVetoIdx = v.idx;
      if (hunt.loupeState === "closed" || hunt.loupeState === "minimized") hunt.loupeState = "normal";
      snapToBox(hunt.checks[v.idx].box, "#FF1E8A");
      sfx.shutterClick(false);
      return;
    }
    for (const h of hunt.hitTargets) {
      if (mx >= h.x0 && mx <= h.x1 && my >= h.y0 && my <= h.y1) {
        triggerCameraWhip(h.idx, 0, "whip");
        return;
      }
    }
  });

  // ---- Search Panel Controls & Persistent Library ----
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
  if (inMaxMatches) {
    try {
      const savedMax = parseInt(window.localStorage?.getItem("jev_max_matches") || "", 10);
      if (Number.isFinite(savedMax) && savedMax >= 1 && savedMax <= 200) inMaxMatches.value = String(savedMax);
    } catch (_) {}
    inMaxMatches.addEventListener("change", () => {
      const clamped = Math.max(1, Math.min(200, parseInt(inMaxMatches.value, 10) || 48));
      inMaxMatches.value = String(clamped);
      try { window.localStorage?.setItem("jev_max_matches", String(clamped)); } catch (_) {}
    });
  }
  if (inPrompt) {
    inPrompt.addEventListener("input", () => {
      if (huntMode === "logo") prepareLogoPreview();
    });
  }
  const liveStatus = document.getElementById("live-status");
  let logoWhereDraft = "";
  let findQueryDraft = "";

  function escHtml(s) {
    return String(s ?? "").replace(/[&<>"']/g, ch => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
  }

  function setStatus(msg, isError = false) {
    liveStatus.textContent = msg;
    liveStatus.classList.toggle("err", Boolean(isError));
  }

  function refreshActionButtons() {
    if (btnOffline) {
      btnOffline.style.display = huntMode === "logo" ? "block" : "none";
    }
  }

  function stopReplayTimer() {
    if (replayTimer !== null) {
      clearTimeout(replayTimer);
      replayTimer = null;
    }
  }

  function postCancelJob(jobId) {
    if (!jobId) return;
    try {
      fetch("/api/search/cancel", {
        method: "POST",
        headers: csrfHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify({ job_id: jobId }),
      }).catch(() => {});
    } catch (_) {}
  }

  window.cancelActiveHunt = () => {
    huntGen++;
    if (activeEventSource) { activeEventSource.close(); activeEventSource = null; }
    stopReplayTimer();
    const prevJob = activeJobId;
    activeJobId = "";
    postCancelJob(prevJob);
    if (hunt.running) {
      finishHunt(performance.now() / 1000);
      hunt.status = "cancelled";
      hunt.epistemicStatus = "failed";
      hunt.decision = "cancelled";
      hunt.matches = [];
      hunt.alternatives = [];
      hunt.rankedVetoes = [];
      hunt.selectedVetoIdx = -1;
      hunt.loupeFocus = null;
      hunt.pendingLoupeFocus = null;
      hunt.stageHead = "SEARCH CANCELLED";
      hunt.storyLine = "Search cancelled before completion.";
      setStatus("Search cancelled.", false);
    }
    if (btnCancelHunt) btnCancelHunt.style.display = "none";
  };

  function clearHuntForBoardChange() {
    huntGen++;
    if (activeEventSource) { activeEventSource.close(); activeEventSource = null; }
    if (activeJobId) { postCancelJob(activeJobId); activeJobId = ""; }
    stopReplayTimer();
    activeReplayId = "";
    activeReplayUrl = "";
    updateReplayButton();
    liveBoardReady = false;
    liveBoardError = "";
    clearCardThumbCache();
    lastBoardViewKey = "";
    lastLoupeCropKey = "";
    resetHuntState({ mode: huntMode, query: "", useLiveImg: false });
    hunt.active = false;
    hunt.running = false;
    hunt.done = false;
    hunt.status = "idle";
    hunt.epistemicStatus = "";
    hunt.viewMode = "inspect";
    hunt.stageHead = "";
    hunt.storyLine = "";
    if (btnCancelHunt) btnCancelHunt.style.display = "none";
    updateDockButtons();
  }

  function syncWorkspacePreview() {
    const boards = Array.isArray(libraryState.boards) ? libraryState.boards : [];
    const active = boards.find(b => b.id === libraryState.selected_board_id) || boards[0] || null;
    if (!active) {
      workspaceImgReady = false;
      boardLoadError = false;
      workspaceImgError = "";
      workspaceImgLabel = "No image selected";
      wsCam.imgKey = "";
      return;
    }
    workspaceImgLabel = `${active.name} (${active.width || "?"}x${active.height || "?"})`;
    const nextUrl = active.url;
    if (!workspaceImg.dataset) workspaceImg.dataset = {};
    if (workspaceImg.dataset.libUrl !== nextUrl) {
      workspaceImgReady = false;
      boardLoadError = false;
      workspaceImgError = "";
      workspaceImg.dataset.libUrl = nextUrl;
      workspaceImg.src = nextUrl;
    }
  }

  function renderBoardGrid() {
    const boards = Array.isArray(libraryState.boards) ? libraryState.boards : [];
    if (btnRestoreBoards) {
      btnRestoreBoards.style.display = libraryState.has_hidden_defaults ? "inline" : "none";
    }
    if (!boards.length) {
      boardGridEl.innerHTML = `<div class="empty-note" style="grid-column:1/-1;">No saved images. Drop one below or click Restore defaults.</div>`;
      return;
    }
    boardGridEl.innerHTML = boards.map(b => {
      const isAct = b.id === libraryState.selected_board_id;
      const safeId = escHtml(b.id);
      const thumbSrc = escHtml(b.thumb_url || b.url);
      return `<div class="sample-card${isAct ? " active" : ""}" data-id="${safeId}" onclick="selectBoardById('${safeId}')">`
        + `<button type="button" class="card-rm" title="Remove image" aria-label="Remove ${escHtml(b.name)}" onclick="removeBoard('${safeId}', event)">&times;</button>`
        + `<img src="${thumbSrc}" loading="lazy" alt="${escHtml(b.name)}" />`
        + `<span class="sample-name">${escHtml(b.name)}</span>`
        + `<span class="sample-meta">${escHtml(b.meta || "")}</span>`
        + `</div>`;
    }).join("");
  }

  function getActiveTargetRefIds() {
    const validIds = new Set((libraryState.logos || []).map(lg => lg.id));
    if (huntMode === "find") {
      const fid = typeof libraryState.selected_find_ref_id === "string" ? libraryState.selected_find_ref_id : "";
      return fid && validIds.has(fid) ? [fid] : [];
    }
    if (huntMode === "find_all") {
      const raw = Array.isArray(libraryState.selected_find_all_ref_ids) ? libraryState.selected_find_all_ref_ids : [];
      return raw.filter(id => validIds.has(id)).slice(0, MAX_FIND_ALL_REFS);
    }
    const lid = typeof libraryState.selected_logo_id === "string" ? libraryState.selected_logo_id : "";
    return lid && validIds.has(lid) ? [lid] : [];
  }

  function renderLogoGrid() {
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

    if (logoFieldLbl) {
      if (isLogoMode) logoFieldLbl.textContent = "Target Logo";
      else if (isFindOne) logoFieldLbl.textContent = "Target Image (optional)";
      else logoFieldLbl.textContent = "Target Image/s (optional)";
    }
    if (btnAddLogo) {
      btnAddLogo.textContent = isLogoMode ? "+ Add Target Logo" : "+ Add Target Image";
    }
    if (logoSelBadge) {
      if (isFindAll && activeAllIds.length > 0) {
        logoSelBadge.textContent = `${activeAllIds.length} selected`;
        logoSelBadge.style.display = "inline-block";
      } else {
        logoSelBadge.textContent = "";
        logoSelBadge.style.display = "none";
      }
    }
    if (btnClearRefs) {
      const showClear = (isFindOne && Boolean(activeFindId)) || (isFindAll && activeAllIds.length > 0);
      btnClearRefs.style.display = showClear ? "inline" : "none";
    }
    if (logoFieldHint) {
      if (isFindOne) {
        logoFieldHint.textContent = "Optional reference image to guide Jev alongside your text (or search by image alone).";
        logoFieldHint.style.display = "block";
      } else if (isFindAll) {
        logoFieldHint.textContent = "Optional reference image(s) to guide Jev alongside your text (or search by images alone).";
        logoFieldHint.style.display = "block";
      } else {
        logoFieldHint.textContent = "";
        logoFieldHint.style.display = "none";
      }
    }
    if (btnRestoreLogos) {
      btnRestoreLogos.style.display = libraryState.has_hidden_default_logos ? "inline" : "none";
    }
    if (!logos.length) {
      const emptyMsg = isLogoMode
        ? "No target logo. Add one below or restore default."
        : "No saved target images. Add one below or restore default.";
      logoGridEl.innerHTML = `<div class="empty-note" style="grid-column:1/-1;">${emptyMsg}</div>`;
      return;
    }
    logoGridEl.innerHTML = logos.map(lg => {
      const isAct = isLogoMode
        ? (lg.id === libraryState.selected_logo_id)
        : (isFindOne ? (lg.id === activeFindId) : activeAllSet.has(lg.id));
      const safeId = escHtml(lg.id);
      const cls = "logo-card"
        + (lg.is_default ? " is-default" : "")
        + (isAct ? (isFindAll ? " active active-all" : " active") : "");
      const thumbSrc = escHtml(lg.thumb_url || lg.url);
      return `<div class="${cls}" data-id="${safeId}" aria-pressed="${isAct ? "true" : "false"}" onclick="selectLogoById('${safeId}')">`
        + `<button type="button" class="card-rm" title="Remove target image" aria-label="Remove ${escHtml(lg.name)}" onclick="removeLogo('${safeId}', event)">&times;</button>`
        + `<img src="${thumbSrc}" loading="lazy" alt="${escHtml(lg.name)}" />`
        + `<span class="logo-card-name" title="${escHtml(lg.name)}">${escHtml(lg.name)}</span>`
        + `</div>`;
    }).join("");
  }

  function renderSavedKeyUi() {
    if (hasSavedKey) {
      savedKeyPill.style.display = "flex";
      savedKeyText.textContent = libraryState.saved_key_hint
        ? `Saved locally · ${libraryState.saved_key_hint}`
        : "Saved locally";
      keyInputRow.style.display = "none";
      keyLbl.textContent = "TYPESAFE_API_KEY (saved locally)";
    } else {
      savedKeyPill.style.display = "none";
      keyInputRow.style.display = "flex";
      if (hasEnvKey) {
        keyLbl.textContent = "TYPESAFE_API_KEY (detected from environment)";
        inKey.placeholder = "Environment key detected — or paste to save";
      } else {
        keyLbl.textContent = "TYPESAFE_API_KEY (saved locally)";
        inKey.placeholder = "Paste key (auto-saved locally)";
      }
    }
  }

  function renderRunsList() {
    const runs = Array.isArray(libraryState.runs) ? libraryState.runs : [];
    if (runsCountEl) runsCountEl.textContent = String(runs.length);
    if (!runs.length) {
      runsListEl.innerHTML = `<div class="empty-note">Runs auto-record here so you can replay any search.</div>`;
      return;
    }
    runsListEl.innerHTML = runs.map(r => {
      const isAct = r.id === activeReplayId;
      const safeId = escHtml(r.id);
      const cnt = Number(r.match_count || 0);
      const ms = Math.round(Number(r.search_ms || 0));
      const normEpi = normalizeEpistemicStatus(r.epistemic_status, "");
      const isFailedRun = normEpi === "failed" || r.status === "failed" || r.status === "error" || r.status === "cancelled";
      const isProp = !isFailedRun && Boolean(r.offline || normEpi === "proposal" || r.status === "proposal");
      const isPartial = !isFailedRun && !isProp && Boolean(r.truncated || normEpi === "partial");
      const modeLabel = r.offline ? "OFFLINE" : (r.mode === "logo" ? "LOGO" : (r.mode === "find" ? "FIND ONE" : "FIND ALL"));
      const refCnt = Number(r.ref_count || 0);
      const refNote = refCnt > 0 ? ` · ${refCnt} IMG` : "";
      const badgeCls = isFailedRun ? "run-badge zero"
        : (isProp ? "run-badge proposal"
          : (isPartial ? "run-badge partial" : (cnt > 0 ? "run-badge" : "run-badge zero")));
      const badgeTxt = isFailedRun
        ? "FAILED"
        : (isProp
          ? (cnt > 0 ? "PROPOSAL" : "0 PROPOSALS")
          : (isPartial
            ? `PARTIAL ${cnt} HIT${cnt === 1 ? "" : "S"}`
            : (cnt > 0
              ? `${cnt} HIT${cnt === 1 ? "" : "S"}`
              : (normEpi === "ambiguous" ? "AMBIGUOUS" : (r.status === "uncertain" || normEpi === "no_match" ? "NO MATCH" : "0 HITS")))));
      const thumbSrc = escHtml(r.thumb_url || r.board_url);
      return `<div class="run-item${isAct ? " active" : ""}" data-id="${safeId}" onclick="replaySavedRun('${safeId}')" title="Click to replay this run">`
        + `<img src="${thumbSrc}" loading="lazy" alt="${escHtml(r.board_name || "Run")}" />`
        + `<div class="run-meta">`
        + `<span class="run-title">${escHtml(r.query || r.board_name || "Saved run")}</span>`
        + `<span class="run-sub"><span class="${badgeCls}">${badgeTxt}</span> · ${modeLabel}${refNote} · ${ms} ms · ${escHtml(r.created_label || "")}</span>`
        + `</div>`
        + `<button type="button" class="card-rm" title="Remove saved run" aria-label="Remove saved run" onclick="deleteSavedRun('${safeId}', event)">&times;</button>`
        + `</div>`;
    }).join("");
  }

  let prepSelection = "";
  let prepTimer = null;
  let prepController = null;
  function prepareLogoPreview() {
    const board = libraryState.boards.find(b => b.id === libraryState.selected_board_id);
    const logo = libraryState.selected_logo_id;
    const whereVal = (inPrompt && typeof inPrompt.value === "string") ? inPrompt.value.trim() : "";
    const hint = document.getElementById("logo-prep");
    const selection = huntMode === "logo" && !whereVal && logo && board && board.width * board.height >= 8000000
      ? JSON.stringify({ board_id: board.id, logo_id: logo, mode: huntMode, where: whereVal }) : "";
    if (selection === prepSelection) return;
    const hadPrep = Boolean(prepSelection);
    prepSelection = selection;
    clearTimeout(prepTimer);
    if (prepController) {
      try { prepController.abort(); } catch (_) {}
      prepController = null;
    }
    if (hint) hint.hidden = !selection;
    if (!selection) {
      if (hadPrep) {
        fetch("/api/search/prepare", {
          method: "POST",
          headers: csrfHeaders({ "Content-Type": "application/json" }),
          body: JSON.stringify({ cancel: true, mode: huntMode, where: whereVal }),
        }).catch(() => {});
      }
      return;
    }
    if (hint) hint.textContent = "Preparing local scan…";
    prepTimer = setTimeout(async () => {
      const start = performance.now();
      const ctrl = typeof AbortController !== "undefined" ? new AbortController() : null;
      prepController = ctrl;
      try {
        const res = await fetch("/api/search/prepare", {
          method: "POST",
          headers: csrfHeaders({ "Content-Type": "application/json" }),
          body: selection,
          signal: ctrl ? ctrl.signal : undefined,
        });
        const payload = res.ok ? await res.json() : { ready: false };
        const ready = Boolean(payload.ready);
        if (selection !== prepSelection) return;
        if (hint) {
          hint.hidden = !ready;
          if (ready) hint.textContent = `Local scan ready · ${Math.round(performance.now() - start)} ms preparation`;
        }
      } catch (_) {
        if (selection === prepSelection && hint) hint.hidden = true;
      } finally {
        if (prepController === ctrl) prepController = null;
      }
    }, 150);
  }

  function applyLibrarySnapshot(snap, opts = {}) {
    if (!snap || typeof snap !== "object") return;
    const prevSelectedBoard = libraryState.selected_board_id;
    const prevSelectedLogo = libraryState.selected_logo_id;
    const prevSelectedFindRef = typeof libraryState.selected_find_ref_id === "string"
      ? libraryState.selected_find_ref_id
      : "";
    const prevSelectedFindAll = Array.isArray(libraryState.selected_find_all_ref_ids)
      ? libraryState.selected_find_all_ref_ids
      : [];
    const nextBoards = Array.isArray(snap.boards) ? snap.boards : [];
    const nextLogos = Array.isArray(snap.logos) ? snap.logos : [];
    const nextBoardIds = new Set(nextBoards.filter(b => b && b.id).map(b => b.id));
    const nextLogoIds = new Set(nextLogos.filter(lg => lg && lg.id).map(lg => lg.id));

    const preserveBoard =
      opts.preserveSelectedBoard !== undefined
        ? Boolean(opts.preserveSelectedBoard)
        : hasLocalBoardSelection;
    const preserveLogo =
      opts.preserveSelectedLogo !== undefined
        ? Boolean(opts.preserveSelectedLogo)
        : hasLocalLogoSelection;
    const preserveFindRef =
      opts.preserveSelectedFindRef !== undefined
        ? Boolean(opts.preserveSelectedFindRef)
        : hasLocalFindRefSelection;
    const preserveFindAll =
      opts.preserveSelectedFindAllRefs !== undefined
        ? Boolean(opts.preserveSelectedFindAllRefs)
        : hasLocalFindAllSelection;

    const keepLocalBoard = Boolean(preserveBoard && prevSelectedBoard && nextBoardIds.has(prevSelectedBoard));
    const keepLocalLogo = Boolean(preserveLogo && prevSelectedLogo && nextLogoIds.has(prevSelectedLogo));
    const keepLocalFindRef = Boolean(
      preserveFindRef && (prevSelectedFindRef === "" || nextLogoIds.has(prevSelectedFindRef))
    );

    libraryState = {
      ...libraryState,
      ...snap,
      boards: nextBoards,
      logos: nextLogos,
      runs: Array.isArray(snap.runs) ? snap.runs : [],
      selected_board_id: keepLocalBoard ? prevSelectedBoard : snap.selected_board_id,
      selected_logo_id: keepLocalLogo ? prevSelectedLogo : snap.selected_logo_id,
      selected_find_ref_id: keepLocalFindRef
        ? prevSelectedFindRef
        : (typeof snap.selected_find_ref_id === "string" ? snap.selected_find_ref_id : ""),
      selected_find_all_ref_ids: preserveFindAll
        ? prevSelectedFindAll.filter(id => nextLogoIds.has(id))
        : (Array.isArray(snap.selected_find_all_ref_ids) ? snap.selected_find_all_ref_ids : []),
    };
    hasSavedKey = Boolean(libraryState.has_saved_key);
    hasEnvKey = Boolean(libraryState.has_env_key);
    renderBoardGrid();
    renderLogoGrid();
    renderSavedKeyUi();
    renderRunsList();
    syncWorkspacePreview();
    prepareLogoPreview();
  }

  function applySelectionDomainFromSnapshot(snap, domain) {
    if (!snap || typeof snap !== "object") return;
    if (domain === "board") {
      const validBoardIds = new Set((libraryState.boards || []).filter(b => b && b.id).map(b => b.id));
      if (typeof snap.selected_board_id === "string" && validBoardIds.has(snap.selected_board_id)) {
        libraryState.selected_board_id = snap.selected_board_id;
        hasLocalBoardSelection = true;
        renderBoardGrid();
        syncWorkspacePreview();
        prepareLogoPreview();
      }
      return;
    }
    const validLogoIds = new Set((libraryState.logos || []).filter(lg => lg && lg.id).map(lg => lg.id));
    if (domain === "logo") {
      if (typeof snap.selected_logo_id === "string" && validLogoIds.has(snap.selected_logo_id)) {
        libraryState.selected_logo_id = snap.selected_logo_id;
        hasLocalLogoSelection = true;
        renderLogoGrid();
        prepareLogoPreview();
      }
      return;
    }
    if (domain === "find_ref") {
      const nextFindRef = typeof snap.selected_find_ref_id === "string" ? snap.selected_find_ref_id : "";
      if (nextFindRef === "" || validLogoIds.has(nextFindRef)) {
        libraryState.selected_find_ref_id = nextFindRef;
        hasLocalFindRefSelection = true;
        renderLogoGrid();
      }
      return;
    }
    if (domain === "find_all_refs") {
      if (Array.isArray(snap.selected_find_all_ref_ids)) {
        libraryState.selected_find_all_ref_ids = snap.selected_find_all_ref_ids.filter(id => validLogoIds.has(id));
        hasLocalFindAllSelection = true;
        renderLogoGrid();
      }
    }
  }

  function applyDomainSliceFromSnapshot(snap, domain, opts = {}) {
    if (!snap || typeof snap !== "object") return;
    if (domain === "boards") {
      const prevSelectedBoard = libraryState.selected_board_id;
      const nextBoards = Array.isArray(snap.boards) ? snap.boards : [];
      const nextBoardIds = new Set(nextBoards.filter(b => b && b.id).map(b => b.id));
      const preserveBoard =
        opts.preserveSelectedBoard !== undefined
          ? Boolean(opts.preserveSelectedBoard)
          : hasLocalBoardSelection;
      const keepLocalBoard = Boolean(preserveBoard && prevSelectedBoard && nextBoardIds.has(prevSelectedBoard));
      libraryState = {
        ...libraryState,
        boards: nextBoards,
        has_hidden_defaults: snap.has_hidden_defaults !== undefined
          ? Boolean(snap.has_hidden_defaults)
          : libraryState.has_hidden_defaults,
        selected_board_id: keepLocalBoard ? prevSelectedBoard : snap.selected_board_id,
      };
      if (!keepLocalBoard && opts.markLocalSelection && libraryState.selected_board_id) {
        hasLocalBoardSelection = true;
      }
      renderBoardGrid();
      syncWorkspacePreview();
      prepareLogoPreview();
      return;
    }
    if (domain === "logos") {
      const prevSelectedLogo = libraryState.selected_logo_id;
      const prevSelectedFindRef = typeof libraryState.selected_find_ref_id === "string"
        ? libraryState.selected_find_ref_id
        : "";
      const prevSelectedFindAll = Array.isArray(libraryState.selected_find_all_ref_ids)
        ? libraryState.selected_find_all_ref_ids
        : [];
      const nextLogos = Array.isArray(snap.logos) ? snap.logos : [];
      const nextLogoIds = new Set(nextLogos.filter(lg => lg && lg.id).map(lg => lg.id));
      const preserveLogo =
        opts.preserveSelectedLogo !== undefined
          ? Boolean(opts.preserveSelectedLogo)
          : hasLocalLogoSelection;
      const preserveFindRef =
        opts.preserveSelectedFindRef !== undefined
          ? Boolean(opts.preserveSelectedFindRef)
          : hasLocalFindRefSelection;
      const preserveFindAll =
        opts.preserveSelectedFindAllRefs !== undefined
          ? Boolean(opts.preserveSelectedFindAllRefs)
          : hasLocalFindAllSelection;
      const keepLocalLogo = Boolean(preserveLogo && prevSelectedLogo && nextLogoIds.has(prevSelectedLogo));
      const keepLocalFindRef = Boolean(
        preserveFindRef && (prevSelectedFindRef === "" || nextLogoIds.has(prevSelectedFindRef))
      );
      libraryState = {
        ...libraryState,
        logos: nextLogos,
        has_hidden_default_logos: snap.has_hidden_default_logos !== undefined
          ? Boolean(snap.has_hidden_default_logos)
          : libraryState.has_hidden_default_logos,
        selected_logo_id: keepLocalLogo ? prevSelectedLogo : snap.selected_logo_id,
        selected_find_ref_id: keepLocalFindRef
          ? prevSelectedFindRef
          : (typeof snap.selected_find_ref_id === "string" ? snap.selected_find_ref_id : ""),
        selected_find_all_ref_ids: preserveFindAll
          ? prevSelectedFindAll.filter(id => nextLogoIds.has(id))
          : (Array.isArray(snap.selected_find_all_ref_ids) ? snap.selected_find_all_ref_ids : []),
      };
      if (opts.markLocalSelection === "logo" && !keepLocalLogo && libraryState.selected_logo_id) {
        hasLocalLogoSelection = true;
      } else if (opts.markLocalSelection === "find_ref" && !keepLocalFindRef) {
        hasLocalFindRefSelection = true;
      } else if (opts.markLocalSelection === "find_all_refs" && !preserveFindAll) {
        hasLocalFindAllSelection = true;
      }
      renderLogoGrid();
      prepareLogoPreview();
      return;
    }
    if (domain === "runs") {
      libraryState = {
        ...libraryState,
        runs: Array.isArray(snap.runs) ? snap.runs : [],
      };
      renderRunsList();
      return;
    }
    if (domain === "saved_key") {
      libraryState = {
        ...libraryState,
        has_saved_key: Boolean(snap.has_saved_key),
        saved_key_hint: typeof snap.saved_key_hint === "string" ? snap.saved_key_hint : "",
        has_env_key: Boolean(snap.has_env_key),
      };
      hasSavedKey = Boolean(libraryState.has_saved_key);
      hasEnvKey = Boolean(libraryState.has_env_key);
      renderSavedKeyUi();
    }
  }

  async function loadLibrary(opts = {}) {
    const reqGen = ++libraryGen;
    const myBoardListGen = boardListGen;
    const myLogoListGen = logoListGen;
    const myRunsListGen = runsListGen;
    const mySavedKeySeq = savedKeySeq;
    const myBoardGen = boardSelectionGen;
    const myLogoGen = logoSelectionGen;
    const myFindRefGen = findRefSelectionGen;
    const myFindAllGen = findAllRefsSelectionGen;
    try {
      const res = await fetch("/api/library");
      if (res.ok) {
        const snap = await res.json();
        if (
          reqGen !== libraryGen
          || myBoardListGen !== boardListGen
          || myLogoListGen !== logoListGen
          || myRunsListGen !== runsListGen
          || mySavedKeySeq !== savedKeySeq
        ) {
          return;
        }
        const preserveSelectedBoard = Boolean(
          opts.preserveSelectedBoard || myBoardGen !== boardSelectionGen || hasLocalBoardSelection
        );
        const preserveSelectedLogo = Boolean(
          opts.preserveSelectedLogo || myLogoGen !== logoSelectionGen || hasLocalLogoSelection
        );
        const preserveSelectedFindRef = Boolean(
          opts.preserveSelectedFindRef || myFindRefGen !== findRefSelectionGen || hasLocalFindRefSelection
        );
        const preserveSelectedFindAllRefs = Boolean(
          opts.preserveSelectedFindAllRefs || myFindAllGen !== findAllRefsSelectionGen || hasLocalFindAllSelection
        );
        applyLibrarySnapshot(snap, {
          preserveSelectedBoard,
          preserveSelectedLogo,
          preserveSelectedFindRef,
          preserveSelectedFindAllRefs,
        });
      }
    } catch (_) {}
  }

  async function postLibraryJson(url, body, opts = {}) {
    const reqGen = ++libraryGen;
    const listDomain = opts.listDomain || "";
    const selectionDomain = opts.selectionDomain || "";
    let myDomainListGen = 0;
    if (listDomain === "boards") myDomainListGen = ++boardListGen;
    else if (listDomain === "logos") myDomainListGen = ++logoListGen;
    else if (listDomain === "runs") myDomainListGen = ++runsListGen;
    else if (listDomain === "saved_key") myDomainListGen = ++savedKeySeq;
    else if (!selectionDomain) {
      ++boardListGen;
      ++logoListGen;
      ++runsListGen;
      ++savedKeySeq;
    }
    const res = await fetch(url, {
      method: "POST",
      headers: csrfHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify(body || {}),
    });
    const data = await res.json();
    if (!res.ok || !data.ok) {
      throw new Error(data.error || "Library request failed.");
    }
    const allowApply = typeof opts.shouldApply === "function" ? Boolean(opts.shouldApply()) : true;
    if (data.library) {
      if (selectionDomain) {
        if (allowApply) {
          applySelectionDomainFromSnapshot(data.library, selectionDomain);
        }
      } else if (listDomain) {
        const isListCurrent =
          (listDomain === "boards" && myDomainListGen === boardListGen)
          || (listDomain === "logos" && myDomainListGen === logoListGen)
          || (listDomain === "runs" && myDomainListGen === runsListGen)
          || (listDomain === "saved_key" && myDomainListGen === savedKeySeq);
        if (isListCurrent) {
          if (allowApply) {
            applyDomainSliceFromSnapshot(data.library, listDomain, opts);
          } else if (opts.mergeListWhenSelectionStale) {
            applyDomainSliceFromSnapshot(data.library, listDomain, {
              ...opts,
              preserveSelectedBoard: true,
              preserveSelectedLogo: true,
              preserveSelectedFindRef: true,
              preserveSelectedFindAllRefs: true,
              markLocalSelection: "",
            });
          }
        }
      } else if (reqGen === libraryGen && allowApply) {
        applyLibrarySnapshot(data.library, opts);
      }
    }
    return data;
  }

  window.setHuntMode = (m) => {
    const prevMode = huntMode;
    const prevWasLogo = huntMode === "logo";
    const nextIsLogo = m === "logo";
    if (prevWasLogo !== nextIsLogo) {
      if (prevWasLogo) logoWhereDraft = inPrompt.value;
      else findQueryDraft = inPrompt.value;
      inPrompt.value = nextIsLogo ? logoWhereDraft : findQueryDraft;
    }
    huntMode = m;
    if (prevMode !== m && (audioUnlocked || sfxUnlocked)) sfx.shutterClick(true);
    document.getElementById("m-logo").className = "mode-btn" + (m === "logo" ? " sel" : "");
    document.getElementById("m-find").className = "mode-btn" + (m === "find" ? " sel" : "");
    document.getElementById("m-all").className = "mode-btn" + (m === "find_all" ? " sel-all" : "");
    logoField.style.display = "flex";
    if (maxMatchesRow) maxMatchesRow.style.display = m === "find_all" ? "flex" : "none";
    if (m === "logo") {
      promptLbl.textContent = "Location Filter (optional --where)";
      inPrompt.placeholder = "e.g. left side of the board";
      promptHint.textContent = "Optional spatial hint for Logo Match. Leave blank to find the exact logo anywhere.";
    } else if (m === "find") {
      promptLbl.textContent = "What to Find (plain English)";
      inPrompt.placeholder = "e.g. green cartoon octopus (or leave blank with target image)";
      promptHint.textContent = "Describe a target in plain English, select a Target Image, or combine both.";
    } else {
      promptLbl.textContent = "What to Find (comma-separated for counts)";
      inPrompt.placeholder = "e.g. octopus, people wearing red and white stripes";
      promptHint.textContent = "Enter comma-separated targets in plain English, select Target Image/s, or combine both.";
    }
    renderLogoGrid();
    refreshActionButtons();
    prepareLogoPreview();
  };

  window.selectBoardById = async (id) => {
    const myBoardGen = ++boardSelectionGen;
    // Switching boards immediately invalidates & resets all hunt state, match grid, overlays, and streams!
    clearHuntForBoardChange();

    sfx.unlock(); sfx.shutterClick(true);
    libraryState.selected_board_id = id;
    hasLocalBoardSelection = true;
    boardLoadError = false;
    workspaceImgError = "";
    if (workspaceImg.dataset) workspaceImg.dataset.libUrl = "";
    renderBoardGrid();
    syncWorkspacePreview();
    prepareLogoPreview();
    switchSceneLocal("workspace");
    const chosen = (libraryState.boards || []).find(b => b.id === id);
    if (chosen) setStatus(`Selected ${chosen.name} (${chosen.width}x${chosen.height}). Persists across modes & launches.`);
    try {
      await postLibraryJson(
        "/api/library/boards/select",
        { id, client_id: clientSessionId, selection_gen: myBoardGen },
        { selectionDomain: "board", shouldApply: () => myBoardGen === boardSelectionGen, preserveSelectedBoard: true }
      );
    } catch (_) {}
  };

  window.removeBoard = async (id, ev) => {
    if (ev) ev.stopPropagation();
    sfx.unlock(); sfx.shutterClick(false);
    const wasSelected = id === libraryState.selected_board_id;
    const myBoardGen = wasSelected ? ++boardSelectionGen : boardSelectionGen;
    try {
      await postLibraryJson(
        "/api/library/boards/delete",
        { id },
        {
          listDomain: "boards",
          shouldApply: () => !wasSelected || myBoardGen === boardSelectionGen,
          preserveSelectedBoard: wasSelected ? false : undefined,
          mergeListWhenSelectionStale: true,
        }
      );
      if (wasSelected && myBoardGen === boardSelectionGen) {
        clearHuntForBoardChange();
        switchSceneLocal("workspace");
      }
      if (currentScene === "workspace" && (!wasSelected || myBoardGen === boardSelectionGen)) syncWorkspacePreview();
      if (!wasSelected || myBoardGen === boardSelectionGen) setStatus("Image removed from library.");
    } catch (err) {
      if (!wasSelected || myBoardGen === boardSelectionGen) setStatus("Error: " + err.message, true);
    }
  };

  window.selectLogoById = async (id) => {
    sfx.unlock(); sfx.shutterClick(true);
    if (huntMode === "find") {
      const prevFindRef = typeof libraryState.selected_find_ref_id === "string"
        ? libraryState.selected_find_ref_id
        : "";
      const prevHasFindRef = hasLocalFindRefSelection;
      const nextId = prevFindRef === id ? "" : id;
      const myFindRefGen = ++findRefSelectionGen;
      libraryState.selected_find_ref_id = nextId;
      hasLocalFindRefSelection = true;
      renderLogoGrid();
      if (nextId) {
        const chosen = (libraryState.logos || []).find(lg => lg.id === nextId);
        if (chosen) setStatus(`Selected target image: ${chosen.name}. Click again to deselect.`);
      } else {
        setStatus("Cleared optional target image for Find One.");
      }
      try {
        await postLibraryJson(
          "/api/library/find-ref/select",
          { id: nextId },
          { selectionDomain: "find_ref", shouldApply: () => myFindRefGen === findRefSelectionGen, preserveSelectedFindRef: true }
        );
      } catch (err) {
        if (myFindRefGen === findRefSelectionGen) {
          libraryState.selected_find_ref_id = prevFindRef;
          hasLocalFindRefSelection = prevHasFindRef;
          renderLogoGrid();
          setStatus("Error saving target image: " + err.message, true);
        }
      }
      return;
    }
    if (huntMode === "find_all") {
      const prevFindAll = Array.isArray(libraryState.selected_find_all_ref_ids)
        ? [...libraryState.selected_find_all_ref_ids]
        : [];
      const prevHasFindAll = hasLocalFindAllSelection;
      const cur = [...prevFindAll];
      const idx = cur.indexOf(id);
      if (idx >= 0) {
        cur.splice(idx, 1);
      } else {
        if (cur.length >= MAX_FIND_ALL_REFS) {
          setStatus(`Up to ${MAX_FIND_ALL_REFS} target images can be selected in Find All. Deselect one or click Clear first.`, true);
          return;
        }
        cur.push(id);
      }
      const myFindAllGen = ++findAllRefsSelectionGen;
      libraryState.selected_find_all_ref_ids = cur;
      hasLocalFindAllSelection = true;
      renderLogoGrid();
      setStatus(
        cur.length
          ? `Find All target images: ${cur.length} selected.`
          : "Cleared optional target images for Find All."
      );
      try {
        await postLibraryJson(
          "/api/library/find-all-refs/set",
          { ids: cur },
          { selectionDomain: "find_all_refs", shouldApply: () => myFindAllGen === findAllRefsSelectionGen, preserveSelectedFindAllRefs: true }
        );
      } catch (err) {
        if (myFindAllGen === findAllRefsSelectionGen) {
          libraryState.selected_find_all_ref_ids = prevFindAll;
          hasLocalFindAllSelection = prevHasFindAll;
          renderLogoGrid();
          setStatus("Error saving target images: " + err.message, true);
        }
      }
      return;
    }
    const prevLogoId = libraryState.selected_logo_id;
    const prevHasLogo = hasLocalLogoSelection;
    const myLogoGen = ++logoSelectionGen;
    libraryState.selected_logo_id = id;
    hasLocalLogoSelection = true;
    renderLogoGrid();
    prepareLogoPreview();
    const chosen = (libraryState.logos || []).find(lg => lg.id === id);
    if (chosen) setStatus(`Selected target logo: ${chosen.name}.`);
    try {
      await postLibraryJson(
        "/api/library/logos/select",
        { id },
        { selectionDomain: "logo", shouldApply: () => myLogoGen === logoSelectionGen, preserveSelectedLogo: true }
      );
    } catch (err) {
      if (myLogoGen === logoSelectionGen) {
        libraryState.selected_logo_id = prevLogoId;
        hasLocalLogoSelection = prevHasLogo;
        renderLogoGrid();
        prepareLogoPreview();
        setStatus("Error saving target logo: " + err.message, true);
      }
    }
  };

  window.clearTargetRefs = async () => {
    sfx.unlock(); sfx.shutterClick(false);
    if (huntMode === "find") {
      const prevFindRef = typeof libraryState.selected_find_ref_id === "string"
        ? libraryState.selected_find_ref_id
        : "";
      const prevHasFindRef = hasLocalFindRefSelection;
      const myFindRefGen = ++findRefSelectionGen;
      libraryState.selected_find_ref_id = "";
      hasLocalFindRefSelection = true;
      renderLogoGrid();
      setStatus("Cleared optional target image for Find One.");
      try {
        await postLibraryJson(
          "/api/library/find-ref/select",
          { id: "" },
          { selectionDomain: "find_ref", shouldApply: () => myFindRefGen === findRefSelectionGen, preserveSelectedFindRef: true }
        );
      } catch (err) {
        if (myFindRefGen === findRefSelectionGen) {
          libraryState.selected_find_ref_id = prevFindRef;
          hasLocalFindRefSelection = prevHasFindRef;
          renderLogoGrid();
          setStatus("Error clearing target image: " + err.message, true);
        }
      }
    } else if (huntMode === "find_all") {
      const prevFindAll = Array.isArray(libraryState.selected_find_all_ref_ids)
        ? [...libraryState.selected_find_all_ref_ids]
        : [];
      const prevHasFindAll = hasLocalFindAllSelection;
      const myFindAllGen = ++findAllRefsSelectionGen;
      libraryState.selected_find_all_ref_ids = [];
      hasLocalFindAllSelection = true;
      renderLogoGrid();
      setStatus("Cleared optional target images for Find All.");
      try {
        await postLibraryJson(
          "/api/library/find-all-refs/set",
          { ids: [] },
          { selectionDomain: "find_all_refs", shouldApply: () => myFindAllGen === findAllRefsSelectionGen, preserveSelectedFindAllRefs: true }
        );
      } catch (err) {
        if (myFindAllGen === findAllRefsSelectionGen) {
          libraryState.selected_find_all_ref_ids = prevFindAll;
          hasLocalFindAllSelection = prevHasFindAll;
          renderLogoGrid();
          setStatus("Error clearing target images: " + err.message, true);
        }
      }
    }
  };

  window.removeLogo = async (id, ev) => {
    if (ev) ev.stopPropagation();
    sfx.unlock(); sfx.shutterClick(false);
    const wasLogo = id === libraryState.selected_logo_id;
    const wasFindRef = id === libraryState.selected_find_ref_id;
    const wasFindAll = Array.isArray(libraryState.selected_find_all_ref_ids)
      && libraryState.selected_find_all_ref_ids.includes(id);
    const myLogoGen = wasLogo ? ++logoSelectionGen : logoSelectionGen;
    const myFindRefGen = wasFindRef ? ++findRefSelectionGen : findRefSelectionGen;
    const myFindAllGen = wasFindAll ? ++findAllRefsSelectionGen : findAllRefsSelectionGen;
    const reqOpts = {
      listDomain: "logos",
      mergeListWhenSelectionStale: true,
      shouldApply: () =>
        (!wasLogo || myLogoGen === logoSelectionGen)
        && (!wasFindRef || myFindRefGen === findRefSelectionGen)
        && (!wasFindAll || myFindAllGen === findAllRefsSelectionGen),
    };
    if (wasLogo) reqOpts.preserveSelectedLogo = false;
    if (wasFindRef) reqOpts.preserveSelectedFindRef = false;
    if (wasFindAll) reqOpts.preserveSelectedFindAllRefs = false;
    try {
      await postLibraryJson("/api/library/logos/delete", { id }, reqOpts);
      if (reqOpts.shouldApply()) {
        setStatus(huntMode === "logo" ? "Target logo removed." : "Target image removed.");
      }
    } catch (err) {
      if (reqOpts.shouldApply()) setStatus("Error: " + err.message, true);
    }
  };

  window.restoreDefaults = async (kind) => {
    sfx.unlock(); sfx.shutterClick(true);
    const targetKind = kind || "all";
    const opts = targetKind === "boards"
      ? { listDomain: "boards" }
      : (targetKind === "logos" ? { listDomain: "logos" } : {});
    try {
      await postLibraryJson("/api/library/restore-defaults", { kind: targetKind }, opts);
      setStatus("Restored default images.");
    } catch (err) {
      setStatus("Error: " + err.message, true);
    }
  };

  window.saveKeyNow = async () => {
    const k = inKey.value.trim();
    if (!k) {
      setStatus("Paste your TYPESAFE_API_KEY first.", true);
      inKey.focus();
      return;
    }
    sfx.unlock(); sfx.shutterClick(true);
    try {
      await postLibraryJson("/api/saved-key", { api_key: k }, { listDomain: "saved_key" });
      inKey.value = "";
      setStatus("API key saved locally. It will stay saved until you click ×.");
    } catch (err) {
      setStatus("Error: " + err.message, true);
    }
  };

  window.removeSavedKey = async () => {
    sfx.unlock(); sfx.shutterClick(false);
    try {
      await postLibraryJson("/api/saved-key/delete", {}, { listDomain: "saved_key" });
      inKey.value = "";
      setStatus("Saved API key removed.");
      inKey.focus();
    } catch (err) {
      setStatus("Error: " + err.message, true);
    }
  };

  async function uploadAndSaveBoard(file) {
    if (!file) return;
    const myBoardGen = ++boardSelectionGen;
    sfx.unlock(); sfx.shutterClick(true);
    setStatus(`Saving ${file.name} to local library...`);
    try {
      const dataUrl = await readDataURL(file);
      if (myBoardGen !== boardSelectionGen) return;
      const res = await postLibraryJson(
        "/api/library/boards",
        { name: file.name, data_url: dataUrl, select: false },
        {
          listDomain: "boards",
          shouldApply: () => myBoardGen === boardSelectionGen,
          preserveSelectedBoard: true,
          mergeListWhenSelectionStale: true,
        }
      );
      if (myBoardGen !== boardSelectionGen) return;
      const savedName = res.item?.name || file.name;
      if (res.item?.id) {
        await window.selectBoardById(res.item.id);
        if (libraryState.selected_board_id === res.item.id) {
          setStatus(`Saved ${savedName}. Persists across launches and mode swaps.`);
        }
      } else {
        clearHuntForBoardChange();
        switchSceneLocal("workspace");
        setStatus(`Saved ${savedName}. Persists across launches and mode swaps.`);
      }
    } catch (err) {
      if (myBoardGen === boardSelectionGen) {
        setStatus("Could not add image: " + err.message, true);
      }
    }
  }

  async function uploadAndSaveLogo(file) {
    if (!file) return;
    sfx.unlock(); sfx.shutterClick(true);
    const uploadMode = huntMode;
    const kindLbl = uploadMode === "logo" ? "target logo" : "target image";
    const myDomainGen = uploadMode === "find"
      ? ++findRefSelectionGen
      : (uploadMode === "find_all" ? ++findAllRefsSelectionGen : ++logoSelectionGen);
    const isStillCurrent = () => (
      uploadMode === "find"
        ? myDomainGen === findRefSelectionGen
        : (uploadMode === "find_all" ? myDomainGen === findAllRefsSelectionGen : myDomainGen === logoSelectionGen)
    );
    const reqOpts = {
      listDomain: "logos",
      shouldApply: isStillCurrent,
      mergeListWhenSelectionStale: true,
    };
    if (uploadMode === "find") {
      reqOpts.preserveSelectedFindRef = false;
      reqOpts.markLocalSelection = "find_ref";
    } else if (uploadMode === "find_all") {
      reqOpts.preserveSelectedFindAllRefs = false;
      reqOpts.markLocalSelection = "find_all_refs";
    } else {
      reqOpts.preserveSelectedLogo = false;
      reqOpts.markLocalSelection = "logo";
    }
    setStatus(`Saving ${kindLbl} ${file.name}...`);
    try {
      const dataUrl = await readDataURL(file);
      if (!isStillCurrent()) return;
      const res = await postLibraryJson(
        "/api/library/logos",
        { name: file.name, data_url: dataUrl, mode: uploadMode },
        reqOpts
      );
      if (isStillCurrent()) {
        setStatus(`Saved ${kindLbl} ${res.item?.name || file.name}. Persists across launches & mode swaps.`);
      }
    } catch (err) {
      if (isStillCurrent()) {
        setStatus(`Could not add ${kindLbl}: ` + err.message, true);
      }
    }
  }

  function abortPendingHuntStart(myGen, errMsg, decision = "start_rejected") {
    if (myGen !== huntGen) return;
    if (hunt.running) {
      finishHunt(performance.now() / 1000);
      hunt.status = "error";
      hunt.epistemicStatus = "failed";
      hunt.decision = decision;
      hunt.matches = [];
      hunt.alternatives = [];
      hunt.rankedVetoes = [];
      hunt.selectedVetoIdx = -1;
      hunt.loupeFocus = null;
      hunt.pendingLoupeFocus = null;
      hunt.error = errMsg;
      hunt.stageHead = "FAILED · EXIT 1";
      hunt.storyLine = errMsg;
      updateDockButtons();
    } else {
      hunt.running = false;
      if (btnCancelHunt) btnCancelHunt.style.display = "none";
    }
    setStatus(errMsg, true);
  }

  window.replaySavedRun = async (runId) => {
    if (!runId) return;
    boardSelectionGen++;
    const myGen = ++huntGen;
    if (!audioUnlocked && !isMuted) window.unlockAudio();
    sfx.unlock(); sfx.radarPing(true, 0);
    if (activeEventSource) { activeEventSource.close(); activeEventSource = null; }
    if (activeJobId) { postCancelJob(activeJobId); activeJobId = ""; }
    stopReplayTimer();
    try {
      const res = await fetch("/api/runs/" + encodeURIComponent(runId));
      let data = {};
      try { data = await res.json(); } catch (_) { data = {}; }
      if (myGen !== huntGen) return;
      if (!res.ok || !data.ok) {
        abortPendingHuntStart(myGen, data.error || "Could not load saved run.", "replay_load_failed");
        return;
      }
      const meta = data.meta || {};
      const events = Array.isArray(data.events) ? data.events : [];
      activeReplayId = runId;
      activeReplayUrl = meta.has_replay_html ? (meta.replay_url || `/api/runs/${encodeURIComponent(runId)}/replay`) : "";
      updateReplayButton();
      renderRunsList();

      liveBoardReady = false;
      liveBoardError = "";
      liveBoardImg.onload = () => {
        if (myGen !== huntGen) return;
        liveBoardReady = true;
        liveBoardError = "";
        clearCardThumbCache();
        lastBoardViewKey = "";
        lastLoupeCropKey = "";
      };
      liveBoardImg.onerror = () => {
        if (myGen !== huntGen) return;
        liveBoardReady = false;
        liveBoardError = "Failed to load saved replay board image.";
        setStatus("Could not load saved replay board image.", true);
      };
      const bUrl = `/api/runs/${encodeURIComponent(runId)}/board`;
      liveBoardImg.src = bUrl + (bUrl.includes("?") ? "&" : "?") + "t=" + Date.now();

      resetHuntState({
        isDemo: false,
        isOffline: Boolean(meta.offline),
        isReplay: true,
        model: meta.model || "",
        mode: meta.mode || "find_all",
        query: meta.query || "Saved run",
        useLiveImg: true,
        autoArrangeOnDone: false,
      });
      paused = true;
      switchSceneLocal("hunt");
      setStatus(`Replaying saved run: ${meta.query || meta.board_name}...`);

      const stepMs = events.length > 25 ? 70 : (events.length > 10 ? 120 : 185);
      let idx = 0;
      const playNext = () => {
        if (myGen !== huntGen) {
          replayTimer = null;
          return;
        }
        if (idx >= events.length) {
          replayTimer = null;
          if (hunt.running) finishHunt(performance.now() / 1000);
          updateDockButtons();
          const cnt = Number(meta.match_count || hunt.matches.length || 0);
          setStatus(isProposalState()
            ? "Replay finished (unverified local proposal). Press [G] for Match Grid."
            : `Replay finished (${cnt} hit${cnt === 1 ? "" : "s"}). Press [G] for Match Grid, [<-/->] to step, or scroll to zoom.`);
          return;
        }
        const ev = events[idx++];
        handleHuntEvent(ev);
        if (ev && ev.type === "complete") {
          replayTimer = null;
          updateDockButtons();
          const cnt = Number(ev.match_count || 0);
          setStatus(isProposalState()
            ? "Replay finished (unverified local proposal). Press [G] for Match Grid."
            : (cnt === 0 ? hunt.storyLine : `Replay finished (${cnt} hit${cnt === 1 ? "" : "s"}). Press [G] for Match Grid, [<-/->] to step, or scroll to zoom.`));
          return;
        }
        const dly = (ev && (ev.type === "init" || ev.type === "category_start")) ? 90 : stepMs;
        replayTimer = setTimeout(playNext, dly);
      };
      playNext();
    } catch (err) {
      abortPendingHuntStart(myGen, "Replay error: " + err.message, "replay_load_failed");
    }
  };

  window.deleteSavedRun = async (runId, ev) => {
    if (ev) ev.stopPropagation();
    sfx.unlock(); sfx.shutterClick(false);
    if (activeReplayId === runId) {
      stopReplayTimer();
      activeReplayId = "";
      activeReplayUrl = "";
      updateReplayButton();
    }
    try {
      await postLibraryJson("/api/runs/delete", { id: runId }, { listDomain: "runs" });
      setStatus("Saved run removed.");
    } catch (err) {
      setStatus("Error: " + err.message, true);
    }
  };

  window.openLiveModal = () => {
    sidebarEl.classList.remove("collapsed");
    updateDockButtons();
    inPrompt.focus();
  };
  window.closeLiveModal = () => {
    sidebarEl.classList.add("collapsed");
    updateDockButtons();
  };

  inBoard.addEventListener("change", () => {
    const f = inBoard.files?.[0];
    inBoard.value = "";
    if (f) uploadAndSaveBoard(f);
  });
  inLogo.addEventListener("change", () => {
    const f = inLogo.files?.[0];
    inLogo.value = "";
    if (f) uploadAndSaveLogo(f);
  });
  dropZone.addEventListener("dragover", e => { e.preventDefault(); dropZone.classList.add("drag"); });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag"));
  dropZone.addEventListener("drop", e => {
    e.preventDefault(); dropZone.classList.remove("drag");
    if (e.dataTransfer.files?.[0]) uploadAndSaveBoard(e.dataTransfer.files[0]);
  });

  function readDataURL(file) {
    return new Promise((res, rej) => {
      const fr = new FileReader();
      fr.onload = () => res(fr.result);
      fr.onerror = rej;
      fr.readAsDataURL(file);
    });
  }

  function logoCompletionVerdict(ev, evEpi, cnt) {
    if (evEpi === "failed") return "Search failed.";
    if (evEpi === "partial") {
      return cnt > 0
        ? "Partial match — search truncated before completing."
        : "Partial search — truncated before completing.";
    }
    if (evEpi === "ambiguous") return "Ambiguous candidates — no single verified match.";
    if (evEpi === "no_match" || cnt <= 0) return "No verified match.";
    if (evEpi === "proposal") return "Local proposal (unverified) — live Jev verification did not run.";
    const evMatches = hunt.matches.length > 0 ? hunt.matches : (Array.isArray(ev.matches) ? ev.matches : []);
    const isRankOutcome = evMatches.length > 0
      ? evMatches.every(isRankCheckOrItem)
      : (isRankMatchKind(ev.match_kind) || isRankDecision(ev.decision || hunt.decision) || String(ev.mode || "").trim().toLowerCase() === "rank");
    if (isRankOutcome) return "Rank match verified.";
    const isCausalOutcome = evMatches.some(hasExplicitCausalProof)
      || String(ev.match_kind || "").trim().toLowerCase() === "causal"
      || evMatches.some(m => String(m?.match_kind || "").trim().toLowerCase() === "causal");
    if (isCausalOutcome) return "Causal match verified.";
    return "Match verified.";
  }

  async function launchStreamHunt(payload, startedAt) {
    boardSelectionGen++;
    const myGen = ++huntGen;
    if (activeEventSource) { activeEventSource.close(); activeEventSource = null; }
    if (activeJobId) { postCancelJob(activeJobId); activeJobId = ""; }
    stopReplayTimer();
    activeReplayId = "";
    activeReplayUrl = "";
    updateReplayButton();
    const abortPendingStart = (errMsg) => abortPendingHuntStart(myGen, errMsg, "start_rejected");
    sfx.unlock(); sfx.radarPing(true, 0);
    setStatus(
      payload.offline
        ? "Running local Rust + OpenCV logo proposal (unverified)..."
        : (payload.preset === "toys_batch"
          ? "Streaming recorded Toys Batch multi-category demo..."
          : "Running live jev-1.16.0 search..."),
      false
    );
    try {
      const reqPayload = { ...payload, client_id: clientSessionId, client_gen: myGen };
      const resp = await fetch("/api/search/start", {
        method: "POST",
        headers: csrfHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify(reqPayload),
      });
      let data = {};
      try { data = await resp.json(); } catch (_) { data = {}; }
      if (myGen !== huntGen) {
        if (data && data.job_id) postCancelJob(data.job_id);
        return;
      }
      if (!resp.ok || !data.ok) {
        abortPendingStart(data.error || "Could not start search.");
        return;
      }
      activeJobId = data.job_id || "";
      if (payload.save_key && payload.api_key) {
        inKey.value = "";
        loadLibrary({ preserveSelectedBoard: true });
      }
      const hasCustomBoard = Boolean(data.board_url || payload.board_data_url);
      if (hasCustomBoard) {
        liveBoardReady = false;
        liveBoardError = "";
        liveBoardImg.onload = () => {
          if (myGen !== huntGen) return;
          liveBoardReady = true;
          liveBoardError = "";
          clearCardThumbCache();
          lastBoardViewKey = "";
          lastLoupeCropKey = "";
        };
        liveBoardImg.onerror = () => {
          if (myGen !== huntGen) return;
          liveBoardReady = false;
          liveBoardError = "Failed to load board image.";
          setStatus("Could not load board image.", true);
        };
        const bUrl = data.board_url || ("/api/live-board?job=" + encodeURIComponent(data.job_id || ""));
        liveBoardImg.src = bUrl + (bUrl.includes("?") ? "&" : "?") + "t=" + Date.now();
      } else {
        liveBoardReady = false;
        liveBoardError = "";
        lastBoardViewKey = "";
        lastLoupeCropKey = "";
      }
      const fallbackQuery = (Array.isArray(payload.ref_ids) && payload.ref_ids.length)
        ? (payload.ref_ids.length === 1 ? "Visual target search" : `Visual target search (${payload.ref_ids.length} images)`)
        : (payload.preset === "toys_batch" ? "Toys Batch Demo" : "Logo Match");
      resetHuntState({
        startedAt,
        isDemo: Boolean(payload.demo),
        isOffline: Boolean(payload.offline),
        isReplay: false,
        mode: payload.mode || huntMode,
        query: payload.query || payload.prompt || fallbackQuery,
        useLiveImg: hasCustomBoard,
        autoArrangeOnDone: Boolean(payload.autoArrangeOnDone),
      });
      paused = true;
      switchSceneLocal("hunt");

      const es = new EventSource(data.stream_url);
      activeEventSource = es;
      es.onmessage = (msg) => {
        if (myGen !== huntGen) {
          es.close();
          return;
        }
        try {
          const ev = JSON.parse(msg.data);
          handleHuntEvent(ev);
          if (ev.type === "result" || ev.type === "complete") {
            const cnt = Number(ev.match_count || 0);
            const ms = Math.round(Number(ev.search_ms || 0));
            const evEpi = currentEpistemicStatus() || classifyEpistemicStatus(ev, hunt.isOffline);
            const hasSavedRun = Boolean(ev.saved_run_id && !ev.demo);
            if (hasSavedRun) activeReplayId = ev.saved_run_id;
            if (ev.replay_url) activeReplayUrl = ev.replay_url;
            updateReplayButton();
            if (evEpi === "proposal" || ev.offline || ev.status === "proposal") {
              const repSuffix = ev.type === "result"
                ? (hasSavedRun ? " Building replay…" : "")
                : (ev.has_replay_html ? " Replay ready." : "");
              setStatus(cnt > 0
                ? `Local proposal (unverified) in ${ms} ms — live Jev verification did not run.${repSuffix}`
                : `Offline proposal scan finished in ${ms} ms (no candidates).${repSuffix}`, false);
            } else if (hunt.mode === "logo") {
              const rawWarn = typeof ev.export_warning === "string" ? ev.export_warning : "";
              const safeWarn = (!hasSavedRun && /run history saved/i.test(rawWarn))
                ? "Run history and replay export unavailable."
                : rawWarn;
              const save = ev.type === "result"
                ? (hasSavedRun ? "Auto-saved to Replays; building replay…" : "Building replay…")
                : (ev.has_replay_html ? "Replay ready." : (safeWarn || (hasSavedRun ? "Auto-saved to Replays." : "")));
              const verdict = logoCompletionVerdict(ev, evEpi, cnt);
              const scan = ev.window_cache_hit ? " Reused local scan." : "";
              const timing = hunt.resultMs != null
                ? `Click to result ${Math.round(hunt.resultMs)} ms · Solver ${ms} ms.`
                : `Solver ${ms} ms.`;
              setStatus(`${verdict} ${timing}${scan} ${save}`.trim(), evEpi === "failed");
            } else {
              const truncTxt = (evEpi === "partial" || ev.truncated) ? ` (PARTIAL: ${ev.stop_reason || hunt.stopReason || "truncated"})` : "";
              const savedNote = !hasSavedRun
                ? ""
                : (ev.type === "result"
                  ? " Auto-saved to Replays; building replay…"
                  : (ev.has_replay_html ? " Auto-saved to Replays · Replay ready." : " Auto-saved to Replays."));
              const label = ev.demo
                ? `Recorded playback finished (${ms} ms) — ${cnt} match${cnt === 1 ? "" : "es"}${truncTxt}.`
                : `Done in ${ms} ms — ${cnt} match${cnt === 1 ? "" : "es"}${truncTxt}.${savedNote}`;
              setStatus(cnt === 0 ? `Done in ${ms} ms. ${hunt.storyLine}${savedNote}` : label, evEpi === "failed");
            }
            if (ev.type === "result") return;
            if (hasSavedRun) loadLibrary({ preserveSelectedBoard: true });
            updateDockButtons();
          } else if (ev.type === "error") {
            setStatus(hunt.resultMs != null ? "Result received. Replay export unavailable." : (ev.error || "Search error."), true);
          } else if (ev.type === "cancelled") {
            setStatus("Search cancelled.", false);
          }
        } catch (_) {}
      };
      es.onerror = () => {
        es.close();
        if (activeEventSource === es) activeEventSource = null;
        if (myGen !== huntGen) return;
        activeJobId = "";
        if (hunt.resultMs != null) {
          setStatus("Result received. Replay save unconfirmed.", true);
          return;
        }
        if (hunt.running) {
          finishHunt(performance.now() / 1000);
          // Never leave partial uncompleted hits displayed as LOCKED on an interrupted stream!
          hunt.matches = [];
          hunt.alternatives = [];
          hunt.rankedVetoes = [];
          hunt.selectedVetoIdx = -1;
          hunt.loupeFocus = null;
          hunt.pendingLoupeFocus = null;
          hunt.status = "error";
          hunt.epistemicStatus = "failed";
          hunt.decision = "stream_error";
          hunt.stageHead = "CONNECTION INTERRUPTED";
          hunt.storyLine = "Search stream ended early — results were not verified. Retry from the Search panel.";
          setStatus("Search stream interrupted before verification completed.", true);
        }
      };
    } catch (err) {
      abortPendingStart("Error: " + err.message);
    }
  }

  window.runToysBatchDemo = async () => {
    if (!audioUnlocked && !isMuted) window.unlockAudio();
    try {
      await launchStreamHunt({
        demo: true,
        preset: "toys_batch",
        mode: "find_all",
        use_sample: false,
        autoArrangeOnDone: false,
      });
    } catch (err) {
      setStatus("Error: " + err.message, true);
    }
  };

  window.runOfflineLogoMatch = async (autoArrange = false) => {
    if (!audioUnlocked && !isMuted) window.unlockAudio();
    const selBoard = (libraryState.boards || []).find(b => b.id === libraryState.selected_board_id);
    const selLogo = (libraryState.logos || []).find(lg => lg.id === libraryState.selected_logo_id);
    if (!selBoard) {
      setStatus("Add an image or click Restore defaults first.", true);
      return;
    }
    if (!selLogo) {
      setStatus("Add a target logo or click Restore default first.", true);
      return;
    }
    try {
      await launchStreamHunt({
        offline: true,
        demo: false,
        mode: "logo",
        board_id: selBoard.id,
        board_name: selBoard.name,
        logo_id: selLogo.id,
        logo_name: selLogo.name,
        query: `logo match (${selLogo.name})`,
        autoArrangeOnDone: Boolean(autoArrange),
      });
    } catch (err) {
      setStatus("Error: " + err.message, true);
    }
  };

  window.runLiveSearch = async () => {
    const startedAt = performance.now();
    if (!audioUnlocked && !isMuted) window.unlockAudio();
    const selBoard = (libraryState.boards || []).find(b => b.id === libraryState.selected_board_id);
    const selLogo = (libraryState.logos || []).find(lg => lg.id === libraryState.selected_logo_id);
    if (!selBoard) {
      setStatus("Add an image or click Restore defaults first.", true);
      return;
    }
    if (huntMode === "logo" && !selLogo) {
      setStatus("Add a target logo or click Restore default first.", true);
      return;
    }
    const promptVal = inPrompt.value.trim();
    const activeRefIds = huntMode === "logo" ? [] : getActiveTargetRefIds();
    if (huntMode !== "logo" && !promptVal && activeRefIds.length === 0) {
      setStatus("Enter a query above or select at least one Target Image first.", true);
      inPrompt.focus();
      return;
    }
    const typedKey = inKey.value.trim();
    const parsedQueries = parseClientQueries(promptVal);
    const effectiveMode = (huntMode !== "logo" && parsedQueries.length >= 2) ? "find_all" : huntMode;
    const maxMatchesVal = (effectiveMode === "find_all" && inMaxMatches)
      ? Math.max(1, Math.min(200, parseInt(inMaxMatches.value, 10) || 48))
      : 48;
    try {
      await launchStreamHunt({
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
      }, effectiveMode === "logo" ? startedAt : undefined);
    } catch (err) {
      setStatus("Error: " + err.message, true);
    }
  };

  function unlockOnFirstGesture(ev) {
    if (!sfxUnlocked) sfx.unlock();
    if (audioUnlocked || isMuted) return;
    if (ev && ev.type === "keydown") {
      const lk = String(ev.key || "").toLowerCase();
      if (lk === "m" || lk === "q") return;
    }
    window.unlockAudio();
  }
  window.addEventListener("pointerdown", unlockOnFirstGesture, { passive: true });
  window.addEventListener("keydown", unlockOnFirstGesture, { passive: true });

  window.addEventListener("keydown", ev => {
    const tag = (document.activeElement && document.activeElement.tagName) ? document.activeElement.tagName.toUpperCase() : "";
    if (tag === "INPUT" || tag === "TEXTAREA") {
      if (ev.key === "Enter" && document.activeElement === inPrompt) {
        ev.preventDefault();
        window.runLiveSearch();
      } else if (ev.key === "Enter" && document.activeElement === inKey) {
        ev.preventDefault();
        window.saveKeyNow();
      }
      if (ev.key === "Escape") document.activeElement.blur();
      return;
    }
    const k = ev.key;
    if (k === "ArrowLeft") { ev.preventDefault(); stepScene(-1); }
    else if (k === "ArrowRight") { ev.preventDefault(); stepScene(1); }
    else if (k === "ArrowUp" && currentScene === "hunt" && hunt.viewMode === "arrange") { ev.preventDefault(); cycleCategoryFilter(-1); }
    else if (k === "ArrowDown" && currentScene === "hunt" && hunt.viewMode === "arrange") { ev.preventDefault(); cycleCategoryFilter(1); }
    else if (k === "Tab") { ev.preventDefault(); toggleZoom(); }
    else if (k.toLowerCase() === "g") { ev.preventDefault(); window.toggleArrangeMode(); }
    else if (k.toLowerCase() === "d" && !ev.ctrlKey && !ev.metaKey && hasToysBatch) { ev.preventDefault(); window.runToysBatchDemo(); }
    else if (k.toLowerCase() === "v" && !ev.ctrlKey && !ev.metaKey && currentScene === "hunt" && hunt.viewMode === "inspect") {
      ev.preventDefault();
      if (!ev.repeat) runCanvasAction("toggle_vetoes");
    }
    else if (k.toLowerCase() === "i" && currentScene === "hunt") { ev.preventDefault(); window.toggleCropMode(); }
    else if (k.toLowerCase() === "o" && currentScene === "hunt" && hunt.viewMode === "arrange") { ev.preventDefault(); cycleSortMode(); }
    else if (k.toLowerCase() === "s") { ev.preventDefault(); window.toggleSearchPanel(); }
    else if (k.toLowerCase() === "m") toggleMute();
    else if (k.toLowerCase() === "l") window.openLiveModal();
    else if (k === "Escape") {
      if (currentScene === "hunt" && hunt.viewMode === "inspect" && (hunt.matches.length > 0 || hunt.done)) {
        enterArrangeMode();
        updateDockButtons();
      }
    }
    else if (k.toLowerCase() === "q" && hasTerminalHost) quitApp();
  });

  window.__jevState = () => ({
    keyButtonRects: keyButtonTargets.map(b => ({ ...b })),
    loupeState: hunt.loupeState,
    loupeBtnRects: { ...loupeBtnRects },
    canvasBackingW: canvas.width,
    canvasBackingH: canvas.height,
    renderScale: Number(renderScale.toFixed(3)),
    scene: currentScene,
    viewMode: hunt.viewMode,
    done: hunt.done,
    running: hunt.running,
    isReplay: Boolean(hunt.isReplay),
    isOffline: Boolean(hunt.isOffline),
    model: hunt.model,
    tokens: hunt.tokens,
    costUsd: hunt.costUsd,
    liveBoardError,
    boardLoadError,
    workspaceImgError,
    epistemicStatus: hunt.epistemicStatus,
    truncated: Boolean(hunt.truncated),
    stopReason: hunt.stopReason,
    huntGen,
    matches: hunt.matches.length,
    alternatives: hunt.alternatives.length,
    decision: hunt.decision,
    categories: hunt.categories.map(c => ({ index: c.index, query: c.query, count: c.count })),
    activeCatFilter: hunt.activeCatFilter,
    selectedMatchIdx: hunt.selectedMatchIdx,
    selectedVetoIdx: hunt.selectedVetoIdx,
    showVetoes: hunt.showVetoes,
    vetoRects: hunt.vetoTargets.map(r => ({ ...r })),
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
    audioMuteRect: audioMuteRect ? { ...audioMuteRect } : null,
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
    hasToysBatch,
    activeReplayId,
    activeReplayUrl,
    cardRects: hunt.cardTargets.map(c => ({ origIdx: c.origIdx, x0: c.x0, y0: c.y0, x1: c.x1, y1: c.y1 })),
    pillRects: hunt.pillTargets.map(p => ({ catIdx: p.catIdx, x0: p.x0, y0: p.y0, x1: p.x1, y1: p.y1 })),
    fps: window.__jevFps,
    frames: window.__jevFrameCount,
  });

  window.__jevSfx = {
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
    createOfflineEngine: (offlineCtx, opts = {}) => createSfxEngine({ ...opts, context: offlineCtx }),
  };

  window.__jevAudio = () => ({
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
  });

  async function syncState() {
    try {
      const res = await fetch("/api/state");
      if (!res.ok) return;
      const st = await res.json();
      if (typeof st.has_toys_batch === "boolean" && st.has_toys_batch !== hasToysBatch) {
        hasToysBatch = st.has_toys_batch;
        updateDockButtons();
      }
      if (typeof st.has_terminal_host === "boolean" && st.has_terminal_host !== hasTerminalHost) {
        hasTerminalHost = st.has_terminal_host;
        updateDockButtons();
      }
      if (st.has_local_audio && audioMode !== "local") {
        if (ytFrame) {
          postYT("mute");
          postYT("stopVideo");
          ytFrame.remove();
          ytFrame = null;
        }
        audioMode = "local";
        localAudio.src = "/api/audio";
        localAudio.muted = isMuted;
        if (!isMuted && audioUnlocked) {
          localAudio.play().then(() => {
            ensureAnalyser();
            audioBanner.style.display = "none";
          }).catch(() => {});
        }
      }
      if (typeof st.muted === "boolean" && st.muted !== lastServerMuted) {
        lastServerMuted = st.muted;
        if (st.muted !== isMuted) { isMuted = st.muted; applyAudio(); }
      }
    } catch (_) {}
  }

  async function boot() {
    syncCanvasResolution();
    new ResizeObserver(syncCanvasResolution).observe(stageEl);
    window.addEventListener("resize", syncCanvasResolution);
    try {
      const bootLibGen = ++libraryGen;
      const bootBoardGen = boardSelectionGen;
      const bootLogoGen = logoSelectionGen;
      const bootFindRefGen = findRefSelectionGen;
      const bootFindAllGen = findAllRefsSelectionGen;
      const [sRes, lRes] = await Promise.all([fetch("/api/state"), fetch("/api/library")]);
      if (lRes.ok) {
        const bootSnap = await lRes.json();
        if (
          bootLibGen === libraryGen && bootBoardGen === boardSelectionGen
          && bootLogoGen === logoSelectionGen
          && bootFindRefGen === findRefSelectionGen
          && bootFindAllGen === findAllRefsSelectionGen
        ) {
          applyLibrarySnapshot(bootSnap);
        }
      }
      if (sRes.ok) {
        const st = await sRes.json();
        if (!st.has_local_audio && window.location.hostname === "127.0.0.1" && !window.location.search.includes("no_localhost_redirect=1")) {
          window.location.replace(window.location.href.replace("127.0.0.1", "localhost"));
          return;
        }
        isMuted = !!st.muted; lastServerMuted = st.muted;
        paused = true;
        hasEnvKey = Boolean(st.has_env_key);
        hasToysBatch = Boolean(st.has_toys_batch);
        hasTerminalHost = Boolean(st.has_terminal_host);
        if (typeof st.has_saved_key === "boolean") hasSavedKey = st.has_saved_key;
        renderSavedKeyUi();
        if (st.has_local_audio) {
          audioMode = "local";
          localAudio.src = "/api/audio";
          localAudio.muted = isMuted;
          if (!isMuted) {
            localAudio.play().then(() => {
              audioUnlocked = true; ensureAnalyser(); sfx.unlock();
            }).catch(() => { audioBanner.style.display = "block"; });
          }
        } else {
          audioMode = "youtube";
          if (!isMuted) audioBanner.style.display = "block";
        }
        applyAudio();
      }
    } catch (_) {}
    window.setHuntMode("logo");
    refreshActionButtons();
    updateDockButtons();
    setInterval(syncState, 1000);
    requestAnimationFrame(tick);
  }
  boot();
})();
