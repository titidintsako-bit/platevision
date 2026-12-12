"""Metric helpers shared by the eval scripts."""


def levenshtein(a, b):
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(pred, truth):
    if not truth:
        return 0.0 if not pred else 1.0
    return levenshtein(pred, truth) / max(len(pred), len(truth))


def nearest_label(pred, labels):
    """Closest ground-truth plate to a read, and its CER.

    With a handful of labelled plates per clip this is the only per-read score
    available; it is reported as "CER vs nearest label" and never as exact match.
    """
    if not labels:
        return None, 1.0
    scored = [(cer(pred, label), label) for label in labels]
    scored.sort()
    return scored[0][1], scored[0][0]


def summarise(snap):
    expected = [p.upper() for p in snap.get("labels_expected", [])]
    published = [p["plate"] for p in snap.get("published", [])]
    exact = [p for p in published if p in expected]
    reads = snap.get("readLog", [])

    read_cers = []
    for read in reads:
        _, distance = nearest_label(read["plate"], expected)
        read_cers.append(distance)

    raws = snap.get("rawLog", [])
    with_text = [r for r in raws if r["raw"]]
    valid = [r for r in raws if r["plate"]]
    valid_cers = [nearest_label(r["plate"], expected)[1] for r in valid]
    times = [r["ms"] for r in raws if r["ms"]]

    return {
        "clip": snap["clip"],
        "ocr_calls": len(raws),
        "text_yield": round(len(with_text) / len(raws), 3) if raws else None,
        "valid_reads": len(valid),
        "valid_exact": sum(1 for r in valid if r["plate"] in expected),
        "valid_cer": round(sum(valid_cers) / len(valid_cers), 4) if valid_cers else None,
        "mean_ocr_ms": round(sum(times) / len(times)) if times else None,
        "config": snap.get("config", "default"),
        "wall_s": snap.get("wall_s"),
        "expected": expected,
        "published": published,
        "exact": exact,
        "exact_rate": f"{len(exact)}/{len(expected)}",
        "unmatched": [p for p in published if p not in expected],
        "reads": len(reads),
        "read_cer": round(sum(read_cers) / len(read_cers), 4) if read_cers else None,
        "read_exact": sum(1 for r in reads if r["plate"] in expected),
        "detections": snap.get("counters", {}).get("detect"),
        "det_ms": round(snap["detMs"], 1) if snap.get("detMs") else None,
        "ocr_ms": round(snap["ocrMs"], 1) if snap.get("ocrMs") else None,
        "counters": snap.get("counters"),
        "on_page_accuracy": snap.get("accuracy"),
    }
