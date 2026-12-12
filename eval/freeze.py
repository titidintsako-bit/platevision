"""Freeze one recorded pass into the crop list `eval/bench.mjs` replays.

    python3 eval/freeze.py                                  # baseline arm
    python3 eval/freeze.py --query "ocr=tess&binarize=1"     # second arm, own fixture
    python3 eval/freeze.py gate-a --out reads-gate-a-alt.json

One crop is one recogniser call exactly as the shipped pipeline made it: track id,
raw text, confidence and duration. The bench holds that output still and re-runs
the grammar, repair and publish rule over it, so it measures the decision layer
without a browser, a video or the wall clock.

The frozen records are recogniser *output*, not pixels. Re-running Tesseract over
re-cut crops would reintroduce the timing noise and the 0.5 s/crop cost that
`eval/sweep.py` already measures, and would answer a different question. Re-freeze
after changing the detector, the crop preprocessing or the recogniser.
"""
import argparse
import json
import re
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

from harness import MANIFEST, ROOT, new_page, run_clip

FIXTURE_DIR = ROOT / "eval" / "fixtures"


def slug(query):
    """`ocr=tess&binarize=1` → `ocr-tess-binarize-1`, so each arm keeps its own file."""
    parts = [part for part in re.split(r"[^a-z0-9]+", query.lower()) if part]
    return "-".join(parts) or "default"


def freeze(page, entry, query):
    started = time.time()
    snap = run_clip(page, entry, extra_query=query, label="freeze")
    crops = []
    for record in snap["rawLog"]:
        if "track" not in record:
            raise SystemExit(
                "rawLog has no track id; the app under test predates the auditable "
                "read log this fixture replays. Reload the page and re-run."
            )
        crops.append(
            {
                "track": record["track"],
                "raw": record.get("raw", ""),
                "confidence": record.get("confidence", 0),
                "ms": record.get("ms", 0),
                "at": record.get("at", 0),
            }
        )
    return {
        "clip": entry["id"],
        "locale": entry.get("locale", "za"),
        "labels": entry["labels"],
        "captured": {
            "query": query,
            "wall_s": round(time.time() - started, 1),
            "source": entry.get("source", ""),
        },
        "crops": crops,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", default="ocr=tess", help="URL query the pass runs with")
    ap.add_argument("--out", default="", help="fixture file name inside eval/fixtures")
    ap.add_argument("clips", nargs="*")
    args = ap.parse_args()

    entries = [e for e in MANIFEST if not args.clips or e["id"] in args.clips]
    if len(entries) != 1:
        raise SystemExit(
            "eval/bench.mjs replays a single clip; pass one clip id "
            f"(manifest: {', '.join(e['id'] for e in MANIFEST)})"
        )

    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser, page = new_page(pw)
        print(f"freezing {entries[0]['id']} · {args.query} ...", flush=True)
        fixture = freeze(page, entries[0], args.query)
        browser.close()

    # One file per arm: the bench replays them all, and keeping them separate
    # stops the same vehicle's track ids from colliding across arms.
    out = FIXTURE_DIR / (
        args.out or f"reads-{entries[0]['id']}-{slug(args.query)}.json"
    )
    out.write_text(json.dumps(fixture, indent=2))
    print(
        f"wrote {out} — {len(fixture['crops'])} crops, "
        f"{fixture['captured']['wall_s']}s capture"
    )


if __name__ == "__main__":
    main()
