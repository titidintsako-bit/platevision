"""Save the gate-a crops that Tesseract returned no text for.

Runs the shipped app in offline step mode with the baseline recogniser, wraps
`OcrEngine.recognize` so every crop is kept as a PNG next to its raw result, and
writes a manifest of the crops whose text was empty.

    python3 eval/save_null_crops.py [--clip gate-a] [--out /tmp/platevision-null-crops]
"""
import argparse
import base64
import json
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

from harness import BASE, ROOT, new_page

# Runs inside the page once the app is up. The queue is the only place that still
# knows which track a crop belongs to, so the job is stamped on the canvas itself.
HOOK = """
() => {
  const pv = window.__pv;
  if (!pv.ocr || !pv.ocr.ready) return false;
  if (window.__nullHook) return true;
  window.__crops = [];
  const queue = pv.state.ocrQueue;
  const origPush = queue.push.bind(queue);
  queue.push = (job) => {
    job.canvas.__job = {
      track: job.track.id,
      box: { x: job.track.box.x, y: job.track.box.y, w: job.track.box.w, h: job.track.box.h },
      score: job.track.box.score || 0,
    };
    return origPush(job);
  };
  const engine = pv.ocr;
  const orig = engine.recognize.bind(engine);
  engine.recognize = async (canvas) => {
    const result = await orig(canvas);
    window.__crops.push({
      job: canvas.__job || null,
      w: canvas.width,
      h: canvas.height,
      raw: (result.raw || "").trim(),
      confidence: result.confidence || 0,
      ms: Math.round(result.ms || 0),
      at: Math.round((performance.now() - (pv.state.t0 || 0))),
      png: canvas.toDataURL("image/png"),
    });
    return result;
  };
  window.__nullHook = true;
  return true;
}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="gate-a")
    ap.add_argument("--fps", default="5")
    ap.add_argument("--out", default="/tmp/platevision-null-crops")
    ap.add_argument("--extra", default="", help="extra query, e.g. binarize=0")
    ap.add_argument("--all", action="store_true", help="save every crop, not only the empty ones")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as pw:
        browser, page = new_page(pw)
        page.goto(
            f"{BASE}/?eval=1&clip={args.clip}&ocr=tess&mode=offline&fps={args.fps}"
            + (f"&{args.extra}" if args.extra else ""),
            wait_until="domcontentloaded",
        )
        page.wait_for_function(
            "() => window.__pv && window.__pv.state && window.__pv.state.running === true",
            timeout=120_000,
        )
        page.wait_for_function(HOOK, timeout=120_000)
        page.click("#btnReset")
        started = time.time()
        page.wait_for_function("() => window.__pv.state.offlineDone === true", timeout=900_000)
        page.wait_for_function(
            "() => window.__pv.state.ocrQueue.length === 0 && !window.__pv.state.ocrBusy",
            timeout=120_000,
        )
        time.sleep(1)
        crops = page.evaluate("() => window.__crops.map(c => ({...c, png: null}))")
        pngs = page.evaluate("() => window.__crops.map(c => c.png)")
        browser.close()

    empty = []
    for meta, png in zip(crops, pngs):
        if meta["raw"] and not args.all:
            continue
        idx = len(empty)
        name = f"{idx:03d}-track{meta['job']['track'] if meta['job'] else 0}.png"
        (out / name).write_bytes(base64.b64decode(png.split(",", 1)[1]))
        meta["file"] = name
        empty.append(meta)

    (out / "manifest.json").write_text(json.dumps(empty, indent=2))
    print(f"crops={len(crops)} empty={len(empty)} wall_s={round(time.time() - started, 1)}")
    print(f"out={out}")


if __name__ == "__main__":
    main()
