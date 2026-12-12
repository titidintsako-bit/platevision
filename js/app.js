import { PlateDetector } from "./detector.js";
import { CrnnRecognizer } from "./crnn.js";
import { enhanceCrop } from "./vision.js";
import { OcrEngine, analysePlate, normalizePlate, setLocale } from "./ocr.js";
import { PlateTracker, POOL_EDITS, decide, editDistance, samePlateBox } from "./tracker.js";
import { buildWatchlist, matchWatch, parseWatchlist, watchKey } from "./watchlist.js";
import { listShots, saveShot } from "./photos.js";
import { ZoneEditor } from "./zone.js";

const W = 1280;
const H = 720;
const HISTORY_LIMIT = 40;
const MIN_SCORE = 0.35;
const OCR_QUEUE_MAX = 3;
// How long two published boxes count as one vehicle. A car needs about ten seconds
// to cross this gate and fifteen covers a slow queue, so a plate printed twice
// inside this window is the detector splitting one car, not a second vehicle.
const SAME_VEHICLE_MS = 15000;
const READ_LOG_MAX = 600;
const RAW_LOG_MAX = 600;

const $ = (id) => document.getElementById(id);
const els = {
  feed: $("feed"),
  overlay: $("overlay"),
  clock: $("clockValue"),
  live: $("liveBadge"),
  status: $("statusText"),
  fps: $("fpsValue"),
  model: $("modelLabel"),
  source: $("sourceLabel"),
  plates: $("statPlates"),
  noRead: $("statNoRead"),
  vehicles: $("statVehicles"),
  confidence: $("statConfidence"),
  accuracy: $("statAccuracy"),
  accuracyNote: $("accuracyNote"),
  plateVotes: $("plateVotes"),
  zoomState: $("zoomState"),
  plateZoom: $("plateZoom"),
  plateText: $("plateText"),
  plateConf: $("plateConf"),
  plateBar: $("plateBar"),
  detMs: $("detMs"),
  latency: $("statLatency"),
  plateFrames: $("plateFrames"),
  logCount: $("logCount"),
  history: $("historyBody"),
  countDetect: $("countDetect"),
  countZone: $("countZone"),
  countEnhance: $("countEnhance"),
  countOcr: $("countOcr"),
  countVotes: $("countVotes"),
  countDropped: $("countDropped"),
  ocrMs: $("ocrMs"),
  play: $("btnPlay"),
  reset: $("btnReset"),
  file: $("fileInput"),
  clip: $("btnClip"),
  watchList: $("btnWatchlist"),
  watchFile: $("watchlistInput"),
  watchBanner: $("watchBanner"),
  watchBannerPlate: $("watchBannerPlate"),
  watchBannerReason: $("watchBannerReason"),
  watchBannerMeta: $("watchBannerMeta"),
  watchBannerShot: $("watchBannerShot"),
  watchDismiss: $("btnWatchDismiss"),
  shots: $("shotsList"),
  shotsCount: $("shotsCount"),
  boardToggle: $("btnBoard"),
  boardExit: $("btnBoardExit"),
  boardCamera: $("boardCamera"),
  boardHero: $("boardHero"),
  boardHeroPlate: $("boardHeroPlate"),
  boardHeroMeta: $("boardHeroMeta"),
  boardPlates: $("boardPlates"),
  boardHits: $("boardHits"),
  boardVehicles: $("boardVehicles"),
  boardConfidence: $("boardConfidence"),
  boardCount: $("boardCount"),
  boardList: $("boardList"),
  camera: $("btnCamera"),
  alarmTest: $("btnAlarmTest"),
  privacy: $("btnPrivacy"),
  story: $("story"),
  storyVideo: $("storyVideo"),
  storyCrop: $("storyCrop"),
  storyNote: $("storyNote"),
  storyPlate: $("storyPlate"),
  storyMeta: $("storyMeta"),
  storyClose: $("btnStoryClose"),
};

// Experiment knobs, all optional and off by default:
//   ?clip=gate-a       which footage/<id>.mp4 and <id>.labels.json to play
//   ?ocr=tess|crnn     recogniser under test
//   ?score=0.5         detector score threshold
//   ?det=full          detect on the whole frame instead of the gate crop
//   ?binarize=0       plain upscaling instead of the default Otsu threshold
  //   ?vote=off          publish on the first read instead of a stable vote
  //   ?board=1           open on the Live Gate Board instead of the dashboard
const params = new URLSearchParams(location.search);
// A clip is a slug, never a path: the video and its labels file are both derived
// from it, so a second clip can be measured without editing the code.
const CLIP_ID = /^[a-z0-9][a-z0-9-]*$/.test(params.get("clip") || "")
  ? params.get("clip")
  : "gate-a";
const CLIP_URL = `footage/${CLIP_ID}.mp4`;
const LABELS_URL = `footage/${CLIP_ID}.labels.json`;
// A list of plates the gate must shout about. It ships with the project and is
// read from disk; loading another one replaces it for this session only.
const WATCHLIST_URL = "watchlist.json";

const CONFIG = {
  ocr: params.get("ocr") || "tess",
  score: Number(params.get("score")) || MIN_SCORE,
  det: params.get("det") === "full" ? "full" : "roi",
  binarize: params.get("binarize") !== "0",
  vote: params.get("vote") !== "off",
  // ?mode=offline steps the clip instead of racing it: every analysed frame is one
  // the pipeline chose, and the OCR queue is drained between frames. See
  // offlineLoop().
  mode: params.get("mode") === "offline" ? "offline" : "live",
  stepFps: Math.min(15, Math.max(1, Number(params.get("fps")) || 5)),
};

/**
 * The clock the tracker and its windows run on. Live, that is wall time. In an
 * offline pass it is the clip's own time, because the pass decides when the next
 * frame happens: a 2 s coast window must mean 2 s of footage, not two seconds of
 * however long the detector queue took.
 */
function pipelineClock() {
  if (CONFIG.mode === "offline") {
    // The step's own timestamp, not the element's: after a seek the media element
    // reports the frame it snapped to, and the fraction it paused at before the
    // first seek would otherwise leak into every read's timestamp.
    const step = state.offlineTime;
    if (Number.isFinite(step)) return step * 1000;
    return els.feed.currentTime * 1000;
  }
  return performance.now();
}

const zone = new ZoneEditor(els.overlay);
const tracker = new PlateTracker({ coastMs: 2000, readIntervalMs: 400, maxReads: 12 });
const detector = new PlateDetector({
  scoreThreshold: CONFIG.score,
});
let ocr = new CrnnRecognizer();

// Everything downstream of capture works in this fixed 1280x720 analysis space,
// so the ROI, the overlay and the model all share one coordinate system.
const frame = document.createElement("canvas");
frame.width = W;
frame.height = H;
const frameCtx = frame.getContext("2d", { willReadFrequently: true });

const gateCanvas = document.createElement("canvas");
const gateCtx = gateCanvas.getContext("2d", { willReadFrequently: true });

const state = {
  running: true,
  onClip: true,
  uploadUrl: null,
  processing: false,
  candidates: [],
  tracks: [],
  counters: { detect: 0, zone: 0, enhance: 0, ocr: 0, votes: 0, reject: 0, dropped: 0 },
  history: [],
  published: new Map(),
  confidenceSum: 0,
  labels: [],
  labelsMatched: new Set(),
  unmatched: 0,
  ocrQueue: [],
  ocrBusy: false,
  lastOcrMs: null,
  offlineDone: false,
  offlinePct: 0,
  // How many steps the pass took and how many it could not land on a frame for.
  // A skipped step is a step the pipeline never analysed, so it must be visible
  // rather than silently folding into the pass.
  offlineSteps: 0,
  offlineSkipped: 0,
  offlineTime: NaN,
  // Every accepted read, in order. Bounded so a long session cannot grow it
  // without limit; the eval harness and the audit trail both read it.
  readLog: [],
  rawLog: [],
  // Plate string -> entry. Empty by default: a tool with no list still reads
  // plates, it just has nothing to shout about.
  watch: new Map(),
  watchName: "",
  // One alarm per plate per session. A car that stays in view for ten seconds
  // publishes once anyway, but a second pass of the clip must not re-alarm.
  watchHits: new Set(),
  // The board is the big-screen mode. Its list is rebuilt only when a number or
  // the newest plate changes, so the per-second stat refresh costs nothing.
  board: false,
  boardSig: "",
  boardSeen: new Set(),
  // Privacy masks every plate string and blurs every plate picture on screen.
  // It is a display state only: the log, the watchlist and the numbers stay true.
  privacy: false,
  // The last vote shown in the zoom panel, so the privacy switch can re-letter it
  // without waiting for the next read.
  lastVote: null,
  // The last alarm shown, for the same reason.
  lastAlarm: null,
  // Wanted-car photos, newest first. The same list is in IndexedDB, so it is
  // still there after a reload.
  shots: [],
  // The replay loop: where the story video starts and where it jumps back.
  storyStart: 0,
  storyEnd: 0,
};

/* ---------------- status + panels ---------------- */

function setStatus(text, kind = "") {
  els.status.textContent = text;
  els.live.classList.remove("ok", "bad");
  if (kind) els.live.classList.add(kind);
}

/**
 * What a plate looks like when privacy is on: the first two and last two
 * characters stay, the middle becomes dots. The length is kept so the layout does
 * not jump, and the raw string never reaches the screen.
 */
function maskPlate(plate) {
  const text = String(plate ?? "");
  if (!state.privacy || !/[A-Z0-9]/i.test(text)) return text;
  if (text.length <= 4) return "•".repeat(text.length);
  return text.slice(0, 2) + "•".repeat(text.length - 4) + text.slice(-2);
}

function renderStats() {
  els.plates.textContent = String(state.history.length);
  els.noRead.textContent = String(state.counters.reject);
  els.vehicles.textContent = String(state.published.size);
  els.confidence.textContent = state.history.length
    ? `${Math.round(state.confidenceSum / state.history.length)}%`
    : "—";

  if (state.onClip && state.labels.length) {
    els.accuracy.textContent = `${state.labelsMatched.size}/${state.labels.length}`;
    const notes = [];
    if (state.unmatched) notes.push(`${state.unmatched} unmatched`);
    if (state.counters.reject) notes.push(`${state.counters.reject} refused`);
    els.accuracyNote.textContent = notes.length ? notes.join(" · ") : "plates matched";
  } else {
    els.accuracy.textContent = "—";
    els.accuracyNote.textContent = "no labels for upload";
  }

  els.countDetect.textContent = String(state.counters.detect);
  els.countZone.textContent = String(state.counters.zone);
  els.countEnhance.textContent = String(state.counters.enhance);
  els.countOcr.textContent = String(state.counters.ocr);
  els.countVotes.textContent = String(state.counters.votes);
  els.countDropped.textContent = String(state.counters.dropped);

  const ocrMs = state.lastOcrMs == null ? "—" : `${Math.round(state.lastOcrMs)} ms`;
  els.ocrMs.textContent = ocrMs;
  els.latency.textContent = ocrMs;
  els.detMs.textContent = detector.runs ? `${Math.round(detector.lastMs)} ms` : "—";

  renderBoard();
}

/** Crop thumbnails are only captured on publish, so no per-frame cost. */
function thumbFromCanvas(canvas) {
  try {
    return canvas.toDataURL("image/jpeg", 0.72);
  } catch {
    return "";
  }
}

function renderHistory() {
  els.logCount.textContent = String(state.history.length);
  if (!state.history.length) {
    els.history.innerHTML =
      '<li class="recent-empty">waiting for a vehicle to enter the gate…</li>';
    return;
  }
  els.history.innerHTML = state.history
    .slice(-HISTORY_LIMIT)
    .reverse()
    .map((entry, i) => {
      // The row points at its entry by position, so a click can replay it.
      const idx = state.history.length - 1 - i;
      const tier = entry.confidence >= 85 ? "high" : entry.confidence >= 68 ? "mid" : "low";
      const thumb = entry.thumb
        ? `<img src="${entry.thumb}" alt="" />`
        : "";
      // A wanted plate keeps its place in the log, but it is marked by what it is,
      // not by how sure the recogniser was.
      const badge = entry.watch
        ? '<span class="badge wanted">wanted</span>'
        : `<span class="badge ${tier}">${entry.confidence}%</span>`;
      return `<li class="recent-row${entry.watch ? " wanted" : ""}" data-idx="${idx}" tabindex="0" role="button" title="Replay this crossing">
        <span class="recent-thumb">${thumb}</span>
        <span class="recent-main">
          <b>${maskPlate(entry.plate)}</b>
          <small>${entry.time} · ${entry.votes} vote${entry.votes === 1 ? "" : "s"}</small>
        </span>
        ${badge}
      </li>`;
    })
    .join("");
}

/* ---------------- live gate board ---------------- */

// A hall screen shows the newest plates; older ones scroll away rather than
// growing the page for the length of a shift.
const BOARD_MAX = 24;

/**
 * Swap the dashboard rail for the board. The feed itself never moves, so the
 * operator can go back and forth without reloading the clip or the models.
 */
function setBoard(on) {
  state.board = Boolean(on);
  document.body.classList.toggle("board-on", state.board);
  els.boardToggle.textContent = state.board ? "Dashboard" : "Board";
  els.boardToggle.setAttribute("aria-pressed", String(state.board));
  state.boardSig = "";
  renderBoard();
  // The feed column changes width, so the overlay must follow the new box.
  requestAnimationFrame(fitOverlay);
}

/**
 * Paint the board from the same published list the dashboard reads. Nothing new
 * is measured here: the scoreboard counts what the pipeline already did.
 */
function renderBoard() {
  if (!state.board) return;
  const latest = state.history[state.history.length - 1];
  const sig = [
    state.history.length,
    state.watchHits.size,
    state.published.size,
    latest ? `${latest.plate}|${latest.confidence}|${latest.votes}|${latest.watch ? 1 : 0}` : "-",
    els.source.textContent,
  ].join("~");
  if (sig === state.boardSig) return;
  state.boardSig = sig;

  els.boardCamera.textContent = els.source.textContent;
  els.boardCamera.title = els.source.textContent;
  els.boardPlates.textContent = String(state.history.length);
  els.boardHits.textContent = String(state.watchHits.size);
  els.boardVehicles.textContent = String(state.published.size);
  els.boardConfidence.textContent = state.history.length
    ? `${Math.round(state.confidenceSum / state.history.length)}%`
    : "—";
  els.boardCount.textContent = String(state.history.length);

  if (latest) {
    els.boardHeroPlate.textContent = maskPlate(latest.plate);
    els.boardHeroMeta.textContent =
      `${latest.time} · ${latest.confidence}% confidence · ` +
      `${latest.votes} vote${latest.votes === 1 ? "" : "s"}`;
    els.boardHero.classList.toggle("wanted", Boolean(latest.watch));
  } else {
    els.boardHeroPlate.textContent = "——————";
    els.boardHeroMeta.textContent = "awaiting the first read";
    els.boardHero.classList.remove("wanted");
  }

  if (!state.history.length) {
    els.boardList.innerHTML =
      '<li class="board-empty">waiting for a vehicle to enter the gate…</li>';
    return;
  }

  els.boardList.innerHTML = state.history
    .slice(-BOARD_MAX)
    .reverse()
    .map((entry, i) => {
      // The card points at its entry by position, so a click can replay it.
      const idx = state.history.length - 1 - i;
      // A card animates once. The key is the plate plus the moment it published,
      // so a better read of the same car moves the card without replaying it.
      const key = `${entry.plate}~${entry.stamp ?? ""}~${entry.time}`;
      const fresh = state.boardSeen.has(key) ? "" : " in";
      state.boardSeen.add(key);
      const thumb = entry.thumb ? `<img src="${entry.thumb}" alt="" />` : "";
      const tier = entry.confidence >= 85 ? "high" : entry.confidence >= 68 ? "mid" : "low";
      const badge = entry.watch
        ? '<span class="badge wanted">wanted</span>'
        : `<span class="badge ${tier}">${entry.confidence}%</span>`;
      return `<li class="board-card${entry.watch ? " wanted" : ""}${fresh}" data-idx="${idx}" tabindex="0" role="button" title="Replay this crossing">
        <span class="board-card-thumb">${thumb}</span>
        <span class="board-card-main">
          <b>${maskPlate(entry.plate)}</b>
          <small>${entry.time} · ${entry.votes} vote${entry.votes === 1 ? "" : "s"}</small>
        </span>
        ${badge}
      </li>`;
    })
    .join("");
}

function drawPlatePlaceholder() {
  const ctx = els.plateZoom.getContext("2d");
  const w = els.plateZoom.width;
  const h = els.plateZoom.height;
  ctx.fillStyle = "#070d12";
  ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = "rgba(79, 209, 197, 0.14)";
  ctx.setLineDash([7, 7]);
  ctx.strokeRect(10, 10, w - 20, h - 20);
  ctx.setLineDash([]);
  ctx.fillStyle = "rgba(147, 166, 184, 0.5)";
  ctx.font = "12px ui-monospace, Menlo, monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText("plate crop appears here", w / 2, h / 2);
}

function setPlatePanel(vote, cropCanvas) {
  state.lastVote = vote || null;
  if (!vote) {
    els.plateText.textContent = "——————";
    els.plateConf.textContent = "—";
    els.plateBar.style.width = "0%";
    els.plateVotes.textContent = "0 votes";
    els.plateFrames.textContent = "0";
    els.zoomState.textContent = "awaiting";
    els.zoomState.classList.remove("active");
    drawPlatePlaceholder();
    return;
  }
  els.plateText.textContent = maskPlate(vote.plate);
  els.plateConf.textContent = `${vote.confidence}%`;
  els.plateBar.style.width = `${Math.min(100, vote.confidence)}%`;
  els.plateVotes.textContent = `${vote.votes} vote${vote.votes === 1 ? "" : "s"}`;
  els.plateFrames.textContent = String(vote.reads);
  // "Locked" means a second read corroborated the string, not that one frame was
  // confident. A single read stays a candidate and is never green.
  const confirmed = vote.votes >= 2 && vote.evidenceOk !== false;
  els.zoomState.textContent = confirmed ? "locked" : "candidate";
  els.zoomState.classList.toggle("active", confirmed);
  if (!cropCanvas) return;

  const ctx = els.plateZoom.getContext("2d");
  const { width, height } = els.plateZoom;
  ctx.fillStyle = "#070d12";
  ctx.fillRect(0, 0, width, height);
  const scale = Math.min(width / cropCanvas.width, height / cropCanvas.height);
  const dw = cropCanvas.width * scale;
  const dh = cropCanvas.height * scale;
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(cropCanvas, (width - dw) / 2, (height - dh) / 2, dw, dh);
}

function resetSession() {
  if (!els.story.hidden) closeStory();
  tracker.tracks = [];
  // Evidence from the previous clip must not corroborate a read in the next one.
  tracker.recentReads = [];
  state.candidates = [];
  state.tracks = [];
  state.counters = { detect: 0, zone: 0, enhance: 0, ocr: 0, votes: 0, reject: 0, dropped: 0 };
  state.history = [];
  state.published.clear();
  state.confidenceSum = 0;
  state.labelsMatched.clear();
  state.unmatched = 0;
  state.ocrQueue = [];
  state.lastOcrMs = null;
  state.offlineDone = false;
  state.offlinePct = 0;
  state.offlineSteps = 0;
  state.offlineSkipped = 0;
  state.offlineTime = NaN;
  state.readLog = [];
  state.rawLog = [];
  state.watchHits.clear();
  state.boardSeen.clear();
  state.boardSig = "";
  dismissAlarm();
  renderHistory();
  renderStats();
  setPlatePanel(null, null);
}

/* ---------------- watchlist ---------------- */

/** Put a parsed list in place and say so on the control that loaded it. */
function setWatchlist(entries, name = "") {
  state.watch = buildWatchlist(entries);
  state.watchName = name;
  state.watchHits.clear();
  const count = state.watch.size;
  els.watchList.textContent = count ? `Watchlist · ${count}` : "Watchlist";
  els.watchList.title = count
    ? `${count} plate${count === 1 ? "" : "s"} on the list${name ? ` (${name})` : ""}`
    : "Load a list of plate strings";
  els.watchList.classList.toggle("armed", count > 0);
}

/**
 * Mark a published entry and raise the alarm on its first match. The alarm is
 * latched on the plate string, so an upgrade that keeps the same car does not
 * shout twice, and a read that only gets close does not shout at all.
 */
function checkWatch(entry) {
  const hit = matchWatch(state.watch, entry.plate);
  entry.watch = hit ? hit.reason || state.watchName || "on the watchlist" : "";
  if (!hit) return;
  const key = watchKey(entry.plate);
  if (state.watchHits.has(key)) return;
  state.watchHits.add(key);
  saveWantedShot(entry);
  raiseAlarm(entry, hit);
}

function raiseAlarm(entry, hit) {
  // A real hit takes the banner from the alarm test and keeps it.
  clearTimeout(alarmTestTimer);
  state.lastAlarm = entry;
  els.watchBannerPlate.textContent = maskPlate(entry.plate);
  els.watchBannerReason.textContent = hit.reason || state.watchName || "On the watchlist";
  els.watchBannerMeta.textContent =
    `${entry.time} · ${entry.confidence}% confidence · ${entry.votes} vote${entry.votes === 1 ? "" : "s"}`;
  if (entry.photo) {
    els.watchBannerShot.src = entry.photo;
    els.watchBannerShot.hidden = false;
  }
  // Going from hidden to shown restarts the entry animation, so a second car
  // does not look like the first alarm still standing.
  els.watchBanner.hidden = false;
  document.body.classList.add("alarm-on");
  playAlarm();
}

function dismissAlarm() {
  els.watchBanner.hidden = true;
  document.body.classList.remove("alarm-on");
  els.watchBannerShot.hidden = true;
  els.watchBannerShot.removeAttribute("src");
}

/* ---------------- wanted photos ---------------- */

const escapeHtml = (value) =>
  String(value ?? "").replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]),
  );

/** A file name an operator can find again: wanted-<plate>-<time>.jpg. */
function shotName(shot) {
  return `wanted-${shot.plate}-${String(shot.time).replace(/[^0-9]/g, "")}.jpg`;
}

/**
 * The car photo. The plate is small in a wide gate view, so the photo is a crop
 * around the plate with room for the car above it. The red box marks the plate.
 * A camera has no saved video, so this still is the evidence.
 */
function captureCarShot(entry) {
  const box = entry.box;
  if (!box || !box.w || !box.h) return "";
  const cw = Math.round(Math.min(W, Math.max(320, box.w * 6)));
  const ch = Math.round((cw * 9) / 16);
  const cx = box.x + box.w / 2;
  const cy = box.y + box.h / 2;
  // Keep the car in the middle and the plate below the middle.
  const sx = Math.max(0, Math.min(W - cw, cx - cw / 2));
  const sy = Math.max(0, Math.min(H - ch, cy - ch * 0.6));

  const shot = document.createElement("canvas");
  shot.width = cw;
  shot.height = ch;
  const ctx = shot.getContext("2d");
  ctx.drawImage(frame, sx, sy, cw, ch, 0, 0, cw, ch);
  ctx.strokeStyle = "#ff3b3b";
  ctx.lineWidth = 3;
  ctx.strokeRect(box.x - sx - 4, box.y - sy - 4, box.w + 8, box.h + 8);
  try {
    return shot.toDataURL("image/jpeg", 0.85);
  } catch {
    return "";
  }
}

/** Keep the photo in this session and on disk so it can be opened later. */
function saveWantedShot(entry) {
  const image = captureCarShot(entry);
  if (!image) return;
  entry.photo = image;
  const shot = {
    plate: entry.plate,
    reason: entry.watch || "On the watchlist",
    time: entry.time,
    at: Date.now(),
    image,
  };
  state.shots = [shot, ...state.shots].slice(0, 40);
  renderShots();
  saveShot(shot).catch((error) => console.warn("wanted photo not saved", error));
}

function renderShots() {
  els.shotsCount.textContent = String(state.shots.length);
  if (!state.shots.length) {
    els.shots.innerHTML = '<li class="shots-empty">no wanted photo yet</li>';
    return;
  }
  els.shots.innerHTML = state.shots
    .map((shot) => {
      const name = shotName(shot);
      const plate = escapeHtml(maskPlate(shot.plate));
      return `<li class="shot-row">
        <a class="shot-thumb" href="${shot.image}" download="${name}" title="Save this photo">
          <img src="${shot.image}" alt="Car photo for plate ${plate}" />
        </a>
        <span class="shot-main">
          <b>${plate}</b>
          <small>${escapeHtml(shot.time)} · ${escapeHtml(shot.reason)}</small>
        </span>
        <a class="shot-save" href="${shot.image}" download="${name}">Save</a>
      </li>`;
    })
    .join("");
}

/** Read the saved photos back from this machine. A failure leaves the list empty. */
async function loadShots() {
  try {
    state.shots = await listShots();
  } catch {
    state.shots = [];
  }
  renderShots();
}

let audio = null;

/** An AudioContext starts suspended until the page gets a user gesture. */
function audioContext() {
  const Ctor = window.AudioContext || window.webkitAudioContext;
  if (!Ctor) return null;
  if (!audio) audio = new Ctor();
  if (audio.state === "suspended") audio.resume().catch(() => {});
  return audio;
}

window.addEventListener("pointerdown", () => audioContext(), { once: true });
window.addEventListener("keydown", () => audioContext(), { once: true });

/** Two rising square tones, about half a second: an alarm, not a click. */
function playAlarm() {
  const ctx = audioContext();
  if (!ctx) return;
  const start = ctx.currentTime;
  [784, 1046].forEach((hz, index) => {
    const at = start + index * 0.22;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "square";
    osc.frequency.setValueAtTime(hz, at);
    gain.gain.setValueAtTime(0.0001, at);
    gain.gain.exponentialRampToValueAtTime(0.14, at + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.0001, at + 0.18);
    osc.connect(gain).connect(ctx.destination);
    osc.start(at);
    osc.stop(at + 0.2);
  });
}

/* ---------------- demo controls ---------------- */

// The alarm test shows the banner and plays the sound, but it always says it is a
// test. It must never look like a real hit in front of an audience.
let alarmTestTimer = 0;

function testAlarm() {
  playAlarm();
  const plates = [...state.watch.keys()];
  const plate = plates.length ? plates[0] : "TEST000";
  els.watchBannerPlate.textContent = maskPlate(plate);
  els.watchBannerReason.textContent = "Alarm test · this is not a real hit";
  els.watchBannerMeta.textContent =
    `${new Date().toLocaleTimeString([], { hour12: false })} · sound check`;
  els.watchBanner.hidden = false;
  els.watchBannerShot.hidden = true;
  document.body.classList.add("alarm-on");
  clearTimeout(alarmTestTimer);
  alarmTestTimer = setTimeout(dismissAlarm, 6000);
  setStatus("alarm test · check the sound", "ok");
}

/** Mask or unmask every plate on screen without touching the data behind it. */
function setPrivacy(on) {
  state.privacy = Boolean(on);
  document.body.classList.toggle("privacy-on", state.privacy);
  els.privacy.setAttribute("aria-pressed", String(state.privacy));
  els.privacy.textContent = state.privacy ? "Privacy on" : "Privacy";
  // The board rebuilds only when its signature changes. Privacy changes the text
  // without changing the numbers, so clear the signature by hand.
  state.boardSig = "";
  renderHistory();
  renderShots();
  renderBoard();
  if (state.lastVote) setPlatePanel(state.lastVote, null);
  if (state.lastAlarm && !els.watchBanner.hidden) {
    els.watchBannerPlate.textContent = maskPlate(state.lastAlarm.plate);
  }
}

/* ---------------- plate story ---------------- */

/**
 * Show the few seconds around one crossing. The main feed keeps running, so the
 * board goes on counting while the room watches the replay.
 */
function openStory(index) {
  const entry = state.history[index];
  if (!entry) return;
  els.story.hidden = false;
  document.body.classList.add("story-on");
  els.storyPlate.textContent = maskPlate(entry.plate);
  els.storyMeta.textContent = [
    entry.time,
    `${entry.confidence}% confidence`,
    `${entry.votes} vote${entry.votes === 1 ? "" : "s"}`,
    els.source.textContent,
  ].join(" · ");

  if (entry.thumb) {
    els.storyCrop.src = entry.thumb;
    els.storyCrop.hidden = false;
  } else {
    els.storyCrop.hidden = true;
    els.storyCrop.removeAttribute("src");
  }
  els.storyVideo.hidden = true;
  els.storyVideo.pause();
  els.storyNote.hidden = true;

  // A camera keeps no recording; a clip or an upload can replay.
  let src = "";
  if (!els.feed.srcObject) src = state.onClip ? CLIP_URL : state.uploadUrl || "";
  if (!src || !Number.isFinite(entry.videoTime)) {
    els.storyNote.hidden = false;
    els.storyNote.textContent = src
      ? "This plate has no replay time. The crop above is the evidence."
      : "A live camera keeps no recording. The crop above is the evidence.";
    return;
  }

  const video = els.storyVideo;
  const href = new URL(src, location.href).href;
  const playFromStart = () => {
    // Keep the loop inside the clip, so a plate near the end still plays.
    const limit =
      Number.isFinite(video.duration) && video.duration > 0
        ? video.duration - 0.05
        : entry.videoTime + 1.5;
    state.storyEnd = Math.min(entry.videoTime + 1.5, limit);
    state.storyStart = Math.min(
      Math.max(0, entry.videoTime - 1.2),
      Math.max(0, state.storyEnd - 0.4),
    );
    try {
      video.currentTime = state.storyStart;
    } catch {
      // If the seek fails, play() still starts from the current position.
    }
    video.play().catch(() => {});
    els.storyVideo.hidden = false;
  };

  if (video.src !== href) {
    video.src = src;
    video.load();
  }
  if (video.readyState >= 1) playFromStart();
  else video.addEventListener("loadedmetadata", playFromStart, { once: true });
}

function closeStory() {
  els.story.hidden = true;
  document.body.classList.remove("story-on");
  els.storyVideo.pause();
  els.storyVideo.hidden = true;
  els.storyNote.hidden = true;
}

/** A click or Enter on a card opens the story for that plate. */
function openStoryFrom(event) {
  const node = event.target instanceof Element ? event.target.closest("[data-idx]") : null;
  if (!node) return;
  openStory(Number(node.dataset.idx));
}

/* ---------------- live camera ---------------- */

let cameraStream = null;

/** Release the camera and its light. Safe to call when it is already off. */
function stopCamera() {
  if (cameraStream) {
    for (const track of cameraStream.getTracks()) track.stop();
    cameraStream = null;
  }
  if (els.feed.srcObject) {
    els.feed.pause();
    els.feed.srcObject = null;
  }
  els.camera.textContent = "Live camera";
  els.camera.classList.remove("camera-on");
}

async function startCamera() {
  const media = navigator.mediaDevices;
  if (!media || !media.getUserMedia) {
    setStatus("camera not supported", "bad");
    return;
  }
  let stream;
  try {
    stream = await media.getUserMedia({
      video: {
        facingMode: { ideal: "environment" },
        width: { ideal: 1280 },
        height: { ideal: 720 },
      },
      audio: false,
    });
  } catch (error) {
    const name = error && error.name;
    setStatus(
      name === "NotAllowedError" || name === "SecurityError"
        ? "camera blocked · allow access"
        : "no camera found",
      "bad",
    );
    return;
  }
  resetSession();
  revokeUpload();
  cameraStream = stream;
  state.onClip = false;
  els.source.textContent = "Live camera";
  els.clip.hidden = true;
  // srcObject takes the feed; remove src so no old clip can come back.
  els.feed.removeAttribute("src");
  els.feed.srcObject = stream;
  els.camera.textContent = "Stop camera";
  els.camera.classList.add("camera-on");
  await els.feed.play().catch(() => {});
  setRunning(true);
  setStatus("live · camera", "ok");
}

/** One switch for the button and the C key. */
function toggleCamera() {
  if (cameraStream) switchToClip();
  else startCamera();
}

/** The shipped list. A missing or broken file leaves the tool working. */
async function loadDefaultWatchlist() {
  try {
    const response = await fetch(WATCHLIST_URL, { cache: "no-store" });
    if (!response.ok) return;
    const text = await response.text();
    let name = "";
    try {
      const data = JSON.parse(text);
      name = typeof data.name === "string" ? data.name : "";
    } catch {
      name = "";
    }
    setWatchlist(parseWatchlist(text), name);
  } catch {
    setWatchlist([], "");
  }
}

/* ---------------- capture + gate ---------------- */

/**
 * The stage is a flexible box, so the video letterboxes inside it. Draw the ROI
 * canvas over exactly the video's content rectangle: stretching the canvas to the
 * whole stage would offset every box whenever the panel is taller than 16:9.
 */
function fitOverlay() {
  const stage = els.overlay.parentElement;
  const rect = stage.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  const vw = els.feed.videoWidth || W;
  const vh = els.feed.videoHeight || H;
  const scale = Math.min(rect.width / vw, rect.height / vh);
  const cw = Math.round(vw * scale);
  const ch = Math.round(vh * scale);
  Object.assign(els.overlay.style, {
    inset: "auto",
    left: `${Math.round((rect.width - cw) / 2)}px`,
    top: `${Math.round((rect.height - ch) / 2)}px`,
    width: `${cw}px`,
    height: `${ch}px`,
  });
}

// Keep a module-scope reference: an observer with no live reference can be
// collected, which leaves the canvas at its first measured size after a resize.
const stageObserver = new ResizeObserver(fitOverlay);
stageObserver.observe(els.overlay.parentElement);
els.feed.addEventListener("loadedmetadata", fitOverlay);
window.addEventListener("resize", fitOverlay);

/** Letterbox the current video frame into the analysis canvas. */
function captureFrame() {
  const video = els.feed;
  if (video.readyState < 2 || !video.videoWidth) return false;

  frameCtx.fillStyle = "#04070b";
  frameCtx.fillRect(0, 0, W, H);
  const scale = Math.min(W / video.videoWidth, H / video.videoHeight);
  const dw = video.videoWidth * scale;
  const dh = video.videoHeight * scale;
  frameCtx.drawImage(video, (W - dw) / 2, (H - dh) / 2, dw, dh);
  return true;
}

/** Bounding box of the ROI polygon, padded a little, clamped to the frame. */
function gateBox() {
  const xs = zone.points.map((p) => p.x);
  const ys = zone.points.map((p) => p.y);
  const pad = 12;
  const x = Math.max(0, Math.min(...xs) - pad);
  const y = Math.max(0, Math.min(...ys) - pad);
  const x2 = Math.min(W, Math.max(...xs) + pad);
  const y2 = Math.min(H, Math.max(...ys) + pad);
  return { x, y, w: Math.max(32, Math.round(x2 - x)), h: Math.max(32, Math.round(y2 - y)) };
}

/** Cheap sanity filter: plate-shaped boxes only, before the polygon gate. */
function isPlateBox(box) {
  const aspect = box.w / box.h;
  return box.w >= 12 && box.h >= 6 && aspect >= 1.2 && aspect <= 9.5;
}

/* ---------------- pipeline ---------------- */

async function tick() {
  if (!state.running || state.processing) return;
  if (!captureFrame()) return;

  state.processing = true;
  try {
    const gate = gateBox();
    // Detect on the gate crop rather than the whole frame: the same 640x640
    // network then sees plates about twice as large. ?det=full runs the other
    // arm of the ablation.
    let source = frame;
    let offset = { x: 0, y: 0 };
    if (CONFIG.det === "roi") {
      if (gateCanvas.width !== gate.w || gateCanvas.height !== gate.h) {
        gateCanvas.width = gate.w;
        gateCanvas.height = gate.h;
      }
      gateCtx.drawImage(frame, gate.x, gate.y, gate.w, gate.h, 0, 0, gate.w, gate.h);
      source = gateCanvas;
      offset = { x: gate.x, y: gate.y };
    }

    const candidates = (await detector.detect(source))
      .map((d) => ({ ...d, x: d.x + offset.x, y: d.y + offset.y }))
      .filter(isPlateBox);
    state.counters.detect += candidates.length;
    state.candidates = candidates;

    const gated = candidates.filter((c) => zone.contains(c.x + c.w / 2, c.y + c.h / 2));
    state.counters.zone += gated.length;

    const now = pipelineClock();
    const tracks = tracker.update(gated, now);
    state.tracks = tracks;

    // Read the freshest boxes first, fewest reads ahead of everything else. A
    // coasting track has not been seen for up to `coastMs`, so re-reading it
    // spends the OCR budget on a stale crop it already produced. Round-robin
    // order also keeps a static false positive inside the gate from eating every
    // read: the vehicle's track gets a read the moment it appears, and re-reads
    // follow instead of all funding the highest-scoring box.
    const readable = tracks
      .filter((track) => track.lastSeen === now && !track.published)
      .sort(
        (a, b) => a.reads.length - b.reads.length || (b.box.score || 0) - (a.box.score || 0),
      );

    for (const track of readable) {
      if (!zone.contains(track.box.x + track.box.w / 2, track.box.y + track.box.h / 2)) continue;
      if (!ocr.ready || !tracker.wantsRead(track, now)) continue;
      if (state.ocrQueue.length >= OCR_QUEUE_MAX) break;

      // Straight upscaling beats binarisation on real CCTV crops: local
      // thresholding eats JPEG-blurred strokes, plain interpolation keeps them.
      const crop = enhanceCrop(frame, track.box, {
        targetHeight: 120,
        binarize: CONFIG.binarize,
      });
      state.counters.enhance += 1;
      track.lastReadAt = now;
      state.ocrQueue.push({ track, canvas: crop.canvas });
    }
    pumpOcr();
  } catch (error) {
    console.error("pipeline tick failed", error);
  } finally {
    state.processing = false;
  }
}

function logRawRead(track, result, read) {
  state.rawLog.push({
    // Track id and repair cost are what `eval/bench.mjs` replays: without them a
    // crop list cannot be re-voted offline, and a published plate cannot be
    // audited back to the read and the crop that produced it.
    track: track ? track.id : 0,
    raw: result.raw || "",
    plate: read ? read.plate : "",
    cost: read ? read.cost : 0,
    strict: read ? read.strict : false,
    confidence: result.confidence || 0,
    ms: Math.round(result.ms || 0),
    at: Math.round(pipelineClock()),
  });
  if (state.rawLog.length > RAW_LOG_MAX) state.rawLog.shift();
}

/** Drain the read queue one crop at a time; OCR is the slowest stage. */
async function pumpOcr() {
  if (state.ocrBusy || !ocr.ready) return;
  state.ocrBusy = true;
  try {
    while (state.ocrQueue.length) await readCrop(state.ocrQueue.shift());
  } catch (error) {
    console.warn("ocr read failed", error);
  } finally {
    state.ocrBusy = false;
  }
  renderStats();
}

async function readCrop(job) {
  const result = await ocr.recognize(job.canvas);
  state.lastOcrMs = result.ms;
  state.counters.ocr += 1;

  // The analysis says whether the plate was recognised or repaired, which is the
  // difference between evidence and a string the grammar invented.
  const read = analysePlate(result.raw);
  // Every recogniser call is logged, including the ones that yield nothing: that
  // is what makes the eval harness able to report yield as well as accuracy.
  logRawRead(job.track, result, read);
  // A read the grammar cannot turn into a plate is still work the pipeline did.
  // Counting it keeps a locale mismatch distinguishable from a dead pipeline,
  // which otherwise shows the same zeroes everywhere.
  if (!read) {
    state.counters.dropped += 1;
    renderStats();
    return;
  }

  state.readLog.push({
    track: job.track.id,
    plate: read.plate,
    cost: read.cost,
    confidence: result.confidence,
    at: Math.round(pipelineClock()),
  });
  if (state.readLog.length > READ_LOG_MAX) state.readLog.shift();

  const vote = tracker.addRead(
    job.track,
    {
      plate: read.plate,
      cost: read.cost,
      strict: read.strict,
      // Whether the plate was cut out of a longer read; the vote publishes a
      // repaired string only when the read covered the whole string.
      trimmed: read.trimmed,
      confidence: result.confidence,
      ms: result.ms,
    },
    pipelineClock(),
  );
  setPlatePanel(
    vote || {
      plate: read.plate,
      confidence: result.confidence,
      votes: 0,
      reads: job.track.reads.length,
    },
    job.canvas,
  );
  if (vote) handleVote(job.track, vote, job.canvas);
}

function handleVote(track, vote, cropCanvas) {
  const outcome = decide(vote, CONFIG.vote);
  if (!outcome.publish) {
    // A plate that only exists because the grammar substituted characters is
    // refused here unless another read corroborated it. Count the refusal once
    // per track so the number means "vehicles we declined to identify", not
    // "reads that happened to be weak".
    if (outcome.reason === "repair-budget" && !track.refused) {
      track.refused = true;
      state.counters.reject += 1;
      renderStats();
    }
    return;
  }
  if (state.published.has(track.id)) return;

  const now = Date.now();
  const stamp = pipelineClock();
  for (const entry of state.published.values()) {
    // One vehicle is one plate. A later fragment of the same vehicle must not print
    // a second, slightly different string over the same plate box: that is how
    // `NA54KGJ` also came out as `MA54KGJ`. The stronger read keeps the entry, so a
    // late, clean read replaces an early, weak one instead of being dropped —
    // dropping it would keep the wrong plate and lose the correct one.
    if (
      entry.box &&
      Number.isFinite(entry.stamp) &&
      Math.abs(stamp - entry.stamp) < SAME_VEHICLE_MS &&
      samePlateBox(entry.box, track.box) &&
      editDistance(entry.plate, vote.plate) <= POOL_EDITS
    ) {
      if (betterEvidence(vote, entry)) upgradePublished(entry, track, vote, cropCanvas, stamp);
      return;
    }
  }

  const entry = {
    plate: vote.plate,
    confidence: vote.confidence,
    votes: vote.votes,
    // Where the plate was when it was published, so a later fragment of the same
    // vehicle can be recognised and suppressed.
    box: { x: track.box.x, y: track.box.y, w: track.box.w, h: track.box.h },
    stamp,
    // Which track ids backed the string. More than one means the detector split
    // the vehicle and the reads still corroborated each other.
    tracks: vote.tracks || [track.id],
    time: new Date().toLocaleTimeString([], { hour12: false }),
    at: now,
    // Where the feed was when this plate published, so the story panel can replay
    // the crossing. In an offline pass this is the clip time of the step.
    videoTime: Number.isFinite(els.feed.currentTime) ? els.feed.currentTime : NaN,
    thumb: cropCanvas ? thumbFromCanvas(cropCanvas) : "",
  };
  state.published.set(track.id, entry);
  state.history.push(entry);
  state.counters.votes += 1;
  track.published = vote.plate;

  checkWatch(entry);
  recountAccuracy();
  renderHistory();
  renderStats();
}

/**
 * Is this read of one vehicle better evidence than the string already published
 * for it? More agreeing reads win first, then higher confidence; on a tie the
 * string already published stays. Repair cost is deliberately not used: `BC65USJ`
 * is a clean wrong string (cost 0) while `BG65USJ` is the right one with one digit
 * fixed, so preferring the cheaper read would keep the wrong plate.
 */
function betterEvidence(vote, entry) {
  const candidate = [-(vote.votes || 0), -(vote.confidence || 0)];
  const held = [-(entry.votes || 0), -(entry.confidence || 0)];
  for (let i = 0; i < candidate.length; i++) {
    if (candidate[i] !== held[i]) return candidate[i] < held[i];
  }
  return false;
}

/**
 * Move a vehicle's published entry to a better string. The entry is the same
 * object in `state.published` and `state.history`, so both follow, and the plate
 * still prints once.
 */
function upgradePublished(entry, track, vote, cropCanvas, stamp) {
  entry.plate = vote.plate;
  entry.confidence = vote.confidence;
  entry.votes = vote.votes;
  entry.box = { x: track.box.x, y: track.box.y, w: track.box.w, h: track.box.h };
  entry.stamp = stamp;
  entry.time = new Date().toLocaleTimeString([], { hour12: false });
  if (cropCanvas) entry.thumb = thumbFromCanvas(cropCanvas);
  // The fragment that produced the better read belongs to the same vehicle, so it
  // must not be read again either.
  track.published = vote.plate;

  // An upgrade can turn a near-miss into a wanted plate, or the other way round.
  checkWatch(entry);
  recountAccuracy();
  renderHistory();
  renderStats();
}

/** Recompute the label score from the published list, after a publish or an upgrade. */
function recountAccuracy() {
  state.confidenceSum = state.history.reduce((sum, entry) => sum + entry.confidence, 0);
  if (!state.onClip || !state.labels.length) return;
  const matched = new Set();
  let unmatched = 0;
  for (const entry of state.history) {
    if (state.labels.includes(entry.plate)) matched.add(entry.plate);
    else unmatched += 1;
  }
  state.labelsMatched = matched;
  state.unmatched = unmatched;
}

/* ---------------- loops ---------------- */

let frames = 0;
let fpsAt = performance.now();
let lastTick = performance.now();

function renderLoop(now) {
  lastTick = now;
  zone.render({ candidates: state.candidates, tracks: state.tracks, now });

  frames += 1;
  if (now - fpsAt >= 1000) {
    els.fps.textContent = String(Math.round((frames * 1000) / (now - fpsAt)));
    renderStats();
    frames = 0;
    fpsAt = now;
  }
  requestAnimationFrame(renderLoop);
}

async function pipelineLoop() {
  await tick();
  setTimeout(pipelineLoop, 40);
}

/* ---------------- offline pass ---------------- */

// A seek is "landed" when the element reports the target time and has a frame
// decoded for it. 50 ms is wider than any rounding the media element does to the
// requested time, and far narrower than one step at the pass's frame rates.
const SEEK_TOL_S = 0.05;
const SEEK_ATTEMPTS = 3;

/**
 * Resolve once the video has presented a frame at its current time. `seeked`
 * means the seek completed, not that the new frame has been painted, so the
 * capture that follows has to wait for a presentation.
 */
function waitPresentedFrame(video) {
  return new Promise((resolve) => {
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      resolve();
    };
    // `requestVideoFrameCallback` fires for the frame the compositor presents,
    // which is the one drawImage() would copy.
    if (typeof video.requestVideoFrameCallback === "function") {
      video.requestVideoFrameCallback(finish);
    }
    // …but it never fires when no *new* frame is presented (already on that
    // frame, or a decoder that refuses to paint), so settle on the next paint
    // too. Either way this is bounded: a step must not hang the pass.
    requestAnimationFrame(() => requestAnimationFrame(finish));
    setTimeout(finish, 1000);
  });
}

/**
 * Seek to `t` and resolve true only once a decoded frame for that time is on
 * screen. Resolves false if the browser never gets there, so the caller can skip
 * the step loudly instead of analysing a frame it never asked for.
 */
async function seekVideo(video, t, force = false) {
  const target = Math.max(0, t);
  for (let attempt = 0; attempt < SEEK_ATTEMPTS; attempt += 1) {
    if (force || Math.abs(video.currentTime - target) > SEEK_TOL_S || video.readyState < 2) {
      await new Promise((resolve) => {
        let settled = false;
        const finish = () => {
          if (settled) return;
          settled = true;
          video.removeEventListener("seeked", finish);
          video.removeEventListener("error", finish);
          clearTimeout(timer);
          resolve();
        };
        // A seek that never lands must not hang an unattended pass; the check
        // below turns that into a failed step rather than a silent one.
        const timer = setTimeout(finish, 5000);
        video.addEventListener("seeked", finish);
        video.addEventListener("error", finish);
        video.currentTime = target;
      });
      await waitPresentedFrame(video);
    }
    if (video.readyState >= 2 && Math.abs(video.currentTime - target) <= SEEK_TOL_S) {
      return true;
    }
  }
  return false;
}

async function drainOcr() {
  while (state.ocrQueue.length || state.ocrBusy) {
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
}

/**
 * Step the clip frame by frame instead of racing it. The live loop analyses
 * whatever is on screen when the detector frees up, so one pass yields only a few
 * dozen reads and two runs of the same clip publish different plates. Stepping
 * makes every analysed frame a chosen one and drains OCR between frames, so the
 * same pipeline produces many more reads per pass with no timing race. The
 * tracker's windows follow footage time (see `pipelineClock`).
 */
async function offlineLoop() {
  const video = els.feed;
  const step = 1 / CONFIG.stepFps;
  state.offlineDone = false;
  state.offlinePct = 0;
  state.offlineSteps = 0;
  state.offlineSkipped = 0;
  state.offlineTime = NaN;
  const duration = Number.isFinite(video.duration) ? video.duration : 0;
  if (!duration) {
    state.offlineDone = true;
    setStatus("offline pass failed", "bad");
    return;
  }
  setStatus("offline pass", "ok");
  try {
    for (let t = 0; t < duration; t += step) {
      state.offlineSteps += 1;
      state.offlineTime = t;
      // The first step always seeks: the clip was playing while the models loaded,
      // so it sits a few milliseconds in and a tolerance-based "already there"
      // would analyse a frame the pass never chose.
      const landed = await seekVideo(
        video,
        Math.min(t, duration - 0.01),
        state.offlineSteps === 1,
      );
      if (!landed) {
        // Never analyse a frame the pass did not reach: captureFrame() would draw
        // whatever was left on screen (or nothing) and the step would vanish.
        state.offlineSkipped += 1;
        continue;
      }
      await tick();
      await drainOcr();
      const pct = Math.round((t / duration) * 100);
      if (pct >= state.offlinePct + 10) {
        state.offlinePct = pct;
        setStatus(`offline pass ${pct}%`, "ok");
      }
    }
    if (state.offlineSkipped) {
      setStatus(
        `offline pass incomplete · ${state.offlineSkipped}/${state.offlineSteps} steps missed`,
        "bad",
      );
    } else {
      setStatus(`offline pass complete · ${state.offlineSteps} steps`, "ok");
    }
  } catch (error) {
    console.error("offline pass failed", error);
    setStatus("offline pass failed", "bad");
  } finally {
    state.offlineTime = NaN;
    state.offlineDone = true;
  }
}

/* ---------------- controls ---------------- */

function setRunning(on) {
  state.running = on;
  els.play.textContent = on ? "Pause feed" : "Resume feed";
  if (on) els.feed.play().catch(() => {});
  else els.feed.pause();
  setStatus(on ? "live" : "paused", on ? "ok" : "");
}

function revokeUpload() {
  if (state.uploadUrl) URL.revokeObjectURL(state.uploadUrl);
  state.uploadUrl = null;
}

els.play.addEventListener("click", () => setRunning(!state.running));
els.boardToggle.addEventListener("click", () => setBoard(!state.board));
els.boardExit.addEventListener("click", () => setBoard(false));
els.alarmTest.addEventListener("click", testAlarm);
els.privacy.addEventListener("click", () => setPrivacy(!state.privacy));
els.camera.addEventListener("click", toggleCamera);
els.storyClose.addEventListener("click", closeStory);
els.story.addEventListener("click", (event) => {
  if (event.target === els.story) closeStory();
});
els.boardHero.addEventListener("click", () => {
  if (state.history.length) openStory(state.history.length - 1);
});
els.boardList.addEventListener("click", openStoryFrom);
els.history.addEventListener("click", openStoryFrom);
for (const list of [els.boardList, els.history]) {
  list.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" && event.key !== " ") return;
    openStoryFrom(event);
    event.preventDefault();
  });
}
els.storyVideo.addEventListener("timeupdate", () => {
  if (els.story.hidden || els.storyVideo.hidden) return;
  if (els.storyVideo.currentTime >= state.storyEnd) {
    try {
      els.storyVideo.currentTime = state.storyStart;
    } catch {
      // The element will finish its own loop; do not fight it.
    }
  }
});

// B is the board switch, P is the privacy switch and C is the camera switch:
// all three change the screen without hunting for a button during a demo.
window.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !els.story.hidden) {
    closeStory();
    return;
  }
  const key = event.key.toLowerCase();
  if (key !== "b" && key !== "p" && key !== "c") return;
  if (event.metaKey || event.ctrlKey || event.altKey) return;
  const tag = event.target instanceof HTMLElement ? event.target.tagName : "";
  if (/^(INPUT|TEXTAREA|SELECT)$/.test(tag)) return;
  if (key === "b") setBoard(!state.board);
  else if (key === "p") setPrivacy(!state.privacy);
  else toggleCamera();
});
els.reset.addEventListener("click", () => zone.reset());
els.clip.addEventListener("click", () => switchToClip());
els.file.addEventListener("change", async (event) => {
  const file = event.target.files?.[0];
  event.target.value = "";
  if (file) await loadFile(file);
});
els.watchDismiss.addEventListener("click", dismissAlarm);
els.watchFile.addEventListener("change", async (event) => {
  const file = event.target.files?.[0];
  event.target.value = "";
  if (!file) return;
  const entries = parseWatchlist(await file.text());
  if (!entries.length) {
    setStatus("watchlist empty", "bad");
    return;
  }
  setWatchlist(entries, file.name);
  setStatus(`watchlist · ${entries.length}`, "ok");
});

async function loadFile(file) {
  if (!file.type.startsWith("video/")) {
    setStatus("unsupported file", "bad");
    return;
  }
  stopCamera();
  resetSession();
  revokeUpload();
  // Uploads are assumed to be locally filmed footage unless a clip says otherwise.
  setLocale("za");
  state.uploadUrl = URL.createObjectURL(file);
  state.onClip = false;
  els.source.textContent = file.name;
  els.clip.hidden = false;
  els.feed.src = state.uploadUrl;
  els.feed.load();
  await els.feed.play().catch(() => {});
  setRunning(true);
  setStatus("live · upload", "ok");
}

async function switchToClip() {
  stopCamera();
  revokeUpload();
  state.onClip = true;
  els.source.textContent = CLIP_ID;
  els.clip.hidden = true;
  resetSession();
  els.feed.src = CLIP_URL;
  els.feed.load();
  await els.feed.play().catch(() => {});
  setRunning(true);
  await loadLabels();
}

/** Ground truth is read off the clip's own burned-in overlay, not the pipeline. */
async function loadLabels() {
  try {
    const response = await fetch(LABELS_URL, { cache: "no-store" });
    const data = await response.json();
    // A clip declares the plate locale it was shot in, so the grammar follows the
    // footage rather than the other way round.
    setLocale("in" === data.locale || "uk" === data.locale ? data.locale : "za");
    state.labels = data.plates.map((plate) => normalizePlate(plate)).filter(Boolean);
    els.source.textContent = data.camera || CLIP_ID;
  } catch {
    state.labels = [];
    els.source.textContent = CLIP_ID;
  }
  renderStats();
}

/* ---------------- boot ---------------- */

async function boot() {
  drawPlatePlaceholder();
  loadDefaultWatchlist();
  loadShots();
  renderHistory();
  renderStats();
  setStatus("loading detector");
  fitOverlay();
  requestAnimationFrame(renderLoop);

  try {
    await detector.init();
    els.model.textContent = `YOLOv8n · ${CONFIG.det === "roi" ? "gate crop" : "full frame"}`;
    els.model.title = `ONNX Runtime Web · ${self.crossOriginIsolated ? "threaded wasm" : "single-thread wasm"}`;
    setStatus("loading ocr");
    if (CONFIG.ocr === "tess") {
      ocr = new OcrEngine();
    }
    try {
      await ocr.init();
    } catch (error) {
      // The trained model is the default; Tesseract is the fallback when the
      // CRNN weights are missing or the runtime refuses them.
      console.warn("recogniser init failed, falling back to Tesseract", error);
      ocr = new OcrEngine();
      await ocr.init();
    }
    els.model.textContent += ` · ${ocr.engineName}`;
    await switchToClip();
    if (CONFIG.mode === "offline") {
      els.feed.pause();
      offlineLoop();
    } else {
      pipelineLoop();
    }
  } catch (error) {
    console.error("boot failed", error);
    setStatus("startup failed", "bad");
    els.live.title = String((error && error.message) || error);
  }
}

/* Dashboard clock: date, weekday and wall time, refreshed once a second. */
const pad2 = (n) => String(n).padStart(2, "0");
const DAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
function tickClock() {
  const now = new Date();
  els.clock.textContent =
    `${pad2(now.getMonth() + 1)}-${pad2(now.getDate())}-${now.getFullYear()}` +
    ` ${DAYS[now.getDay()]} · ${pad2(now.getHours())}:${pad2(now.getMinutes())}:${pad2(now.getSeconds())}`;
}
tickClock();
setInterval(tickClock, 1000);

// Eval harness hook: only exposed when ?eval=1 is present, so production
// pages keep their clean surface.
if (new URLSearchParams(location.search).has("eval")) {
  window.__pv = {
    state,
    tracker,
    detector,
    CONFIG,
    watch: { set: setWatchlist, alarm: raiseAlarm, test: testAlarm, parse: parseWatchlist },
    board: { set: setBoard },
    privacy: { set: setPrivacy, mask: maskPlate },
    story: { open: openStory, close: closeStory },
    photos: { list: () => state.shots, save: saveWantedShot },
    get ocr() {
      return ocr;
    },
  };
}

// ?board=1 opens the big screen, so a demo shortcut can skip the click.
// ?privacy=1 starts masked, for the moment a camera crew walks in.
if (params.get("privacy") === "1") setPrivacy(true);
if (params.get("board") === "1") setBoard(true);

boot();
