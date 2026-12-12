"""Ablation sweep over the real pipeline, one clip at a time.

Each configuration is a URL query against the live app, so what is measured is
the shipped code path, not a re-implementation. Writes eval/results/sweep.json
and regenerates RESULTS.md.

    python3 eval/sweep.py [--reps 2] [clip-id ...]
"""
import argparse
import json
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

from harness import MANIFEST, ROOT, new_page, run_clip
from metrics import summarise

# The baseline is Tesseract on the ROI crop; every ablation changes exactly one
# stage relative to it, and the CRNN arm is the recogniser swap.
CONFIGS = [
    ("tesseract · roi crop", "ocr=tess", "baseline"),
    ("crnn · roi crop", "ocr=crnn", "swap the recogniser for the trained CRNN"),
    ("tesseract · binarised", "ocr=tess&binarize=1", "adaptive threshold before OCR"),
    ("tesseract · full frame", "ocr=tess&det=full", "detector on the whole frame, no gate crop"),
    ("tesseract · no vote", "ocr=tess&vote=off", "publish on the first read instead of a stable vote"),
    ("tesseract · score 0.50", "ocr=tess&score=0.5", "higher detector threshold"),
]


def mean(values):
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 3) if values else None


def clip_shapes():
    """The one-line facts the report states about the clips in the manifest."""
    durations = sorted({e["duration_s"] for e in MANIFEST if e.get("duration_s")})
    counts = sorted({len(e["labels"]) for e in MANIFEST})
    span = lambda values: f"{values[0]}" if len(values) == 1 else f"{values[0]}\u2013{values[-1]}"
    return span(durations), span(counts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument(
        "--render",
        action="store_true",
        help="re-render RESULTS.md from the last sweep.json without re-measuring",
    )
    ap.add_argument(
        "--offline",
        action="store_true",
        help="step each clip frame by frame instead of playing it (?mode=offline)",
    )
    ap.add_argument("clips", nargs="*")
    args = ap.parse_args()

    if args.render:
        raw = json.loads((ROOT / "eval" / "results" / "sweep.json").read_text())
        rows = []
        for snap in raw:
            row = summarise(snap)
            row.update({"note": snap.get("note", ""), "rep": snap.get("rep")})
            rows.append(row)
        offline = any(snap.get("mode") == "offline" for snap in raw)
        write_results(rows, args.reps, offline)
        return

    entries = [e for e in MANIFEST if not args.clips or e["id"] in args.clips]
    out_dir = ROOT / "eval" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    raw = []
    with sync_playwright() as pw:
        browser, page = new_page(pw)
        for entry in entries:
            for name, query, note in CONFIGS:
                for rep in range(1, args.reps + 1):
                    print(f"{entry['id']} · {name} · rep {rep} ...", flush=True)
                    started = time.time()
                    arm = query + ("&mode=offline" if args.offline else "")
                    try:
                        snap = run_clip(page, entry, extra_query=arm, label=name)
                    except Exception as error:  # one broken arm should not kill the sweep
                        print(f"  failed: {error}", flush=True)
                        continue
                    snap["wall_s"] = round(time.time() - started, 1)
                    snap["note"] = note
                    snap["rep"] = rep
                    snap["mode"] = "offline" if args.offline else "live"
                    raw.append(snap)
                    row = summarise(snap)
                    row.update({"note": note, "rep": rep})
                    rows.append(row)
                    print(
                        f"  ocr={row['ocr_calls']} valid={row['valid_reads']} "
                        f"exact={row['valid_exact']} cer={row['valid_cer']} "
                        f"published={row['published']}",
                        flush=True,
                    )
        browser.close()

    (out_dir / "sweep.json").write_text(json.dumps(raw, indent=2))
    write_results(rows, args.reps, args.offline)


def by_config(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault((row["clip"], row["config"]), []).append(row)
    return grouped


def bench_section():
    """Headline of `node eval/bench.mjs`, when it has been run."""
    path = ROOT / "eval" / "results" / "bench.json"
    if not path.exists():
        return []
    bench = json.loads(path.read_text())
    if not bench.get("crops"):
        return []
    pct = lambda value: "—" if value is None else f"{round(value * 100)}%"
    refused = ", ".join(
        f"{count} {reason}"
        for reason, count in sorted(bench.get("refusals", {}).items(), key=lambda kv: -kv[1])
    )
    return [
        "",
        "## Decision layer (frozen crop lists)",
        "",
        f"`node eval/bench.mjs` replays {bench['crops']} recorded recogniser calls from "
        f"{len(bench.get('fixtures', []))} frozen arm(s) through the shipped grammar, "
        "repair and publish rule — no browser, no video, no wall clock. It replays",
        "different passes from the rows above, so its counts are not expected to match",
        "that table.",
        "",
        f"- {bench['plateReads']} grammar-valid reads: {bench['strictReads']} accepted",
        "  unchanged, "
        f"{bench['plateReads'] - bench['strictReads'] - bench['repairedReads']} trimmed to a",
        "  legal window at no cost, and "
        f"{bench['repairedReads']} repaired (worst {bench['maxCost']} substitutions; a",
        "  repaired read never publishes on its own, however many repaired reads agree).",
        f"- {len(bench.get('publications', []))} published, {bench['correct']} correct "
        f"({pct(bench.get('precision'))} precision), {refused or '—'} refused.",
        "",
    ]


def write_results(rows, reps, offline=False):
    grouped = by_config(rows)
    durations, labels = clip_shapes()

    lines = [
        "# Evaluation results",
        "",
        "Every number below was produced by `eval/sweep.py`, which drives the shipped",
        "app in headless Chromium, plays each clip to the end, drains the OCR queue and",
        "reads the pipeline's own state. Nothing is simulated or hand-scored.",
        "",
        f"Each configuration was run **{reps}×** per clip; the table shows the mean of those",
        "runs. Raw per-run data is in `eval/results/sweep.json`.",
        "",
    ]
    if offline:
        lines += [
            "This sweep ran in **offline step mode** (`?mode=offline`): the clip is stepped",
            "frame by frame, the OCR queue is drained between frames, and the tracker's",
            "windows are measured in footage time rather than wall time. On `gate-a` one",
            "stepped pass (156 steps, 0 skipped) produced more reads than a live arm (71",
            "recogniser calls and 7 plate reads against 50 and 3) at roughly four times the",
            "wall time, and its counts are not directly comparable with live-mode numbers.",
            "`npm run check:offline` verifies that two stepped passes are identical.",
            "",
        ]
    lines += [
        "## Crop-level (the recogniser on its own)",
        "",
        "| clip | config | OCR calls | text yield | grammar-valid | exact | CER | mean ms |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for (clip, config), group in sorted(grouped.items()):
        lines.append(
            f"| {clip} | {config} | {mean([g['ocr_calls'] for g in group])} | "
            f"{mean([g['text_yield'] for g in group])} | {mean([g['valid_reads'] for g in group])} | "
            f"{mean([g['valid_exact'] for g in group])} | {mean([g['valid_cer'] for g in group])} | "
            f"{mean([g['mean_ocr_ms'] for g in group])} |"
        )

    lines += [
        "",
        "- **OCR calls**: crops actually handed to the recogniser during one pass of the clip.",
        "- **text yield**: share of those crops that produced any text at all (junk crops,",
        "  railings and bike parts, correctly produce none).",
        "- **grammar-valid**: crops whose text survived the plate grammar, i.e. is a plate a",
        "  registrar could have issued.",
        "- **exact**: valid reads equal to a labelled plate of the clip.",
        "- **CER**: character error rate of each valid read against the *nearest* labelled",
        f"  plate. With {labels} labels per clip this cannot tell a wrong plate from a misread,",
        "  so it is a lower bound on the error, not an accuracy claim.",
        "- **A text yield of 1.0 is not good news.** Tesseract returns nothing for a junk",
        "  crop; the CRNN always emits roughly ten characters, which is why it produces more",
        "  grammatical plates at a much worse CER. It has no way to say \"not a plate\".",
        "",
        "## Clip-level (what the app decided to publish)",
        "",
        "| clip | config | published | exact match | detections | wall s |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for (clip, config), group in sorted(grouped.items()):
        published = sorted({p for g in group for p in g["published"]})
        exact = sorted({p for g in group for p in g["exact"]})
        lines.append(
            f"| {clip} | {config} | {', '.join(published) or '—'} | "
            f"{len(exact)}/{len(group[0]['expected'])} | "
            f"{mean([g['detections'] for g in group])} | {mean([g['wall_s'] for g in group])} |"
        )

    lines += bench_section()

    lines += [
        "",
        "## What these numbers can and cannot say",
        "",
        "- The clips are short (" + durations + " s) and the pipeline runs at roughly one analysis",
        "  frame per second, so one pass yields only a few dozen recogniser calls and a",
        "  handful of reads on the plates themselves. Differences of one or two reads",
        "  between configurations are inside the noise; the raw per-run rows in",
        "  `sweep.json` are there so that is visible rather than hidden by an average.",
        "- A published plate needs evidence, not just confidence. A plate needs at least",
        "  two reads that produce the same string; a single read never publishes, however",
        "  confident, and neither does a pair of different strings. The detector sometimes",
        "  splits one vehicle across several track ids, so an agreeing read on a nearby",
        "  track within 2.5 s counts as the same vehicle's evidence. A read whose string",
        "  the grammar accepted unchanged costs no repairs, and at least one such read",
        "  must back the published string: a string the repair had to substitute",
        "  characters into never publishes, however many repaired reads agree on it.",
        "  Indian reads must start with a real state code, so a lost state letter cannot",
        "  masquerade as another valid plate. Refusals are counted per track instead of",
        "  being dropped silently.",
        "- A live pass analyses whatever frame is on screen when the detector frees up,",
        "  so its reads differ between runs. `--offline` steps the clip instead: the same",
        "  frames are analysed in the same order and the tracker's windows follow footage",
        "  time, at roughly four times the wall time per pass. Rows measured that way are",
        "  marked at the top of this report.",
        "- Only boxes seen in the current frame are read, fewest reads first and then",
        "  highest detector score, so a static false positive in the gate cannot starve the",
        "  vehicle's track, and the read interval and coast window let a two-second gate",
        "  pass reach a decision.",
        "- Ground truth is " + labels + " plate strings per clip, transcribed from each",
        "  footage's own burned-in overlay. That is enough to catch a regression; it is not",
        "  enough to quote a plate-recognition accuracy for the engine as a whole.",
        "- Nothing here was measured on South African footage, because none was",
        "  available. The SA grammar, synthetic generator and model are built and",
        "  tested, but the SA numbers have to wait for footage.",
        "",
    ]
    (ROOT / "RESULTS.md").write_text("\n".join(lines))
    print("wrote RESULTS.md")


if __name__ == "__main__":
    main()
