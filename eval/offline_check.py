"""Determinism check for the offline frame-stepping pass.

The pass seeks to explicit timestamps, waits for each frame to decode, and drains
OCR before the next step, so two passes over the same clip must hand the
recogniser the same crops and produce the same reads. Anything that differs means
a step analysed a frame it never reached, or reached a stale one.

    python3 eval/offline_check.py           # gate-a, 5 fps
    python3 eval/offline_check.py --clip gate-b --fps 5
"""
import argparse
import json
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

from harness import MANIFEST, ROOT, new_page, run_clip


def signature(snap):
    """What a pass must reproduce, in order: recogniser inputs and outputs."""
    return {
        "steps": snap.get("steps", 0),
        "skipped": snap.get("skipped", 0),
        # track, raw text, grammar plate, repair cost and footage time of every
        # recogniser call. `ms` is excluded on purpose: it is timing, not evidence.
        "reads": [
            [r["track"], r["raw"], r["plate"], r["cost"], r["at"]] for r in snap["rawLog"]
        ],
        "published": [[p["plate"], p.get("tracks")] for p in snap["published"]],
    }


def first_difference(a, b):
    for key in a:
        if a[key] == b[key]:
            continue
        if isinstance(a[key], list):
            for index, (x, y) in enumerate(zip(a[key], b[key])):
                if x != y:
                    return f"{key}[{index}]: {x!r} != {y!r}"
            return f"{key}: lengths {len(a[key])} != {len(b[key])}"
        return f"{key}: {a[key]!r} != {b[key]!r}"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="gate-a")
    ap.add_argument("--fps", type=float, default=5)
    args = ap.parse_args()

    entry = next((e for e in MANIFEST if e["id"] == args.clip), None)
    if entry is None:
        sys.exit(f"unknown clip {args.clip!r}; manifest has {[e['id'] for e in MANIFEST]}")

    query = f"ocr=tess&mode=offline&fps={args.fps:g}"
    passes = []
    with sync_playwright() as pw:
        browser, page = new_page(pw)
        try:
            for rep in (1, 2):
                started = time.time()
                print(f"{args.clip} · stepped pass {rep} ...", flush=True)
                snap = run_clip(page, entry, extra_query=query, label=f"offline rep {rep}")
                snap["wall_s"] = round(time.time() - started, 1)
                passes.append(snap)
                print(
                    f"  ocr={snap['counters']['ocr']} reads={len(snap['readLog'])} "
                    f"published={len(snap['published'])} steps={snap.get('steps')} "
                    f"skipped={snap.get('skipped')} wall={snap['wall_s']}s",
                    flush=True,
                )
        finally:
            browser.close()

    first, second = (signature(snap) for snap in passes)
    difference = first_difference(first, second)
    identical = difference is None
    skipped = first["skipped"] + second["skipped"]

    result = {
        "clip": args.clip,
        "query": query,
        "identical": identical,
        "difference": difference,
        "skipped_steps": skipped,
        "passes": [
            {
                "wall_s": snap["wall_s"],
                "steps": snap.get("steps", 0),
                "skipped": snap.get("skipped", 0),
                "ocr_calls": snap["counters"]["ocr"],
                "reads": len(snap["readLog"]),
                "published": [p["plate"] for p in snap["published"]],
            }
            for snap in passes
        ],
    }
    out = ROOT / "eval" / "results" / "offline-check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))

    if identical:
        print(
            f"identical: {first['steps']} steps, {len(first['reads'])} recogniser calls, "
            f"reads {[r[2] for r in first['reads']] or '—'}",
            flush=True,
        )
    else:
        print(f"DIFFERENT at {difference}", flush=True)
    if skipped:
        print(f"{skipped} step(s) never reached their frame across both passes", flush=True)
    print(f"wrote {out.relative_to(ROOT)}", flush=True)
    sys.exit(0 if identical and not skipped else 1)


if __name__ == "__main__":
    main()
