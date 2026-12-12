"""Run every clip in the manifest once and dump the raw state.

    python3 eval/run.py              # all clips
    python3 eval/run.py gate-a       # one clip
"""
import json
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

from harness import MANIFEST, ROOT, new_page, run_clip


def main():
    wanted = set(sys.argv[1:]) if len(sys.argv) > 1 else None
    entries = [e for e in MANIFEST if (wanted is None or e["id"] in wanted)]
    out_dir = ROOT / "eval" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    with sync_playwright() as pw:
        browser, page = new_page(pw)
        for entry in entries:
            print(f"running {entry['id']} ...", flush=True)
            started = time.time()
            snap = run_clip(page, entry)
            snap["wall_s"] = round(time.time() - started, 1)
            results.append(snap)
            print(f"  {snap['wall_s']}s published={[p['plate'] for p in snap['published']]}",
                  flush=True)
        browser.close()

    (out_dir / "raw.json").write_text(json.dumps(results, indent=2))
    print(f"wrote {out_dir / 'raw.json'}")


if __name__ == "__main__":
    main()
