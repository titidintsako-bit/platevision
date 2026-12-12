"""Playwright driver: run one clip through the real app and snapshot its state."""
import json
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
BASE = "http://127.0.0.1:4173"
MANIFEST = json.loads((ROOT / "eval" / "manifest.json").read_text())

LAUNCH_ARGS = [
    "--autoplay-policy=no-user-gesture-required",
    "--disable-background-timer-throttling",
    "--disable-renderer-backgrounding",
    "--disable-backgrounding-occluded-windows",
]

SNAPSHOT = """() => {
  const s = window.__pv.state;
  return {
    published: [...s.published.entries()].map(([id, e]) => ({ id, ...e })),
    history: s.history,
    labels: s.labels,
    labelsMatched: [...s.labelsMatched],
    unmatched: s.unmatched,
    counters: s.counters,
    readLog: s.readLog,
    rawLog: s.rawLog,
    tracks: window.__pv.tracker.tracks.map(t => ({ id: t.id, hits: t.hits, reads: t.reads })),
    detMs: window.__pv.detector.lastMs,
    detRuns: window.__pv.detector.runs,
    steps: s.offlineSteps || 0,
    skipped: s.offlineSkipped || 0,
    ocrMs: s.lastOcrMs,
    accuracy: document.getElementById('statAccuracy').textContent,
  };
}"""


def run_clip(page, entry, extra_query="", label=""):
    # The page derives the video and its labels from `clip`, so the sweep measures
    # whatever was downloaded as footage/<id>.mp4 rather than a hardcoded clip.
    query = f"?eval=1&clip={entry['id']}" + (f"&{extra_query}" if extra_query else "")
    page.goto(f"{BASE}/{query}", wait_until="domcontentloaded")
    page.wait_for_function(
        "() => window.__pv && window.__pv.state && window.__pv.state.running === true",
        timeout=120_000,
    )
    page.click("#btnReset")
    if "mode=offline" in extra_query:
        # The video sits paused at the last step, so `ended` says nothing about
        # whether the pass finished. Wait for the pass's own completion flag.
        page.wait_for_function(
            "() => window.__pv.state.offlineDone === true",
            timeout=900_000,
        )
    else:
        page.wait_for_function(
            "() => { const v = document.getElementById('feed');"
            " return v.ended || (v.duration && v.currentTime >= v.duration - 0.4); }",
            timeout=300_000,
        )
    page.wait_for_function(
        "() => window.__pv.state.ocrQueue.length === 0 && !window.__pv.state.ocrBusy",
        timeout=120_000,
    )
    time.sleep(1)

    snap = page.evaluate(SNAPSHOT)
    snap["clip"] = entry["id"]
    snap["labels_expected"] = entry["labels"]
    snap["config"] = label or extra_query or "default"

    # A missing or stale labels file would silently score every read as wrong, so
    # the run fails loudly unless the page loaded exactly the manifest's plates.
    on_page = {str(plate).upper() for plate in snap["labels"]}
    expected = {str(plate).upper() for plate in entry["labels"]}
    if on_page != expected:
        raise ValueError(
            f"footage/{entry['id']}.labels.json gives {sorted(on_page) or 'no plates'}, "
            f"manifest expects {sorted(expected)}"
        )
    return snap


def new_page(pw):
    browser = pw.chromium.launch(headless=True, args=LAUNCH_ARGS)
    ctx = browser.new_context(viewport={"width": 1440, "height": 900})
    page = ctx.new_page()
    page.on("pageerror", lambda exc: print("  pageerror:", exc, flush=True))
    return browser, page
