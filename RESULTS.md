# Evaluation results

Every number below was produced by `eval/sweep.py`, which drives the shipped
app in headless Chromium, plays each clip to the end, drains the OCR queue and
reads the pipeline's own state. Nothing is simulated or hand-scored.

Each configuration was run **2×** per clip; the table shows the mean of those
runs. Raw per-run data is in `eval/results/sweep.json`.

## Crop-level (the recogniser on its own)

| clip | config | OCR calls | text yield | grammar-valid | exact | CER | mean ms |
| --- | --- | --- | --- | --- | --- | --- | --- |

- **OCR calls**: crops actually handed to the recogniser during one pass of the clip.
- **text yield**: share of those crops that produced any text at all (junk crops,
  railings and bike parts, correctly produce none).
- **grammar-valid**: crops whose text survived the plate grammar, i.e. is a plate a
  registrar could have issued.
- **exact**: valid reads equal to a labelled plate of the clip.
- **CER**: character error rate of each valid read against the *nearest* labelled
  plate. With 3–10 labels per clip this cannot tell a wrong plate from a misread,
  so it is a lower bound on the error, not an accuracy claim.
- **A text yield of 1.0 is not good news.** Tesseract returns nothing for a junk
  crop; the CRNN always emits roughly ten characters, which is why it produces more
  grammatical plates at a much worse CER. It has no way to say "not a plate".

## Clip-level (what the app decided to publish)

| clip | config | published | exact match | detections | wall s |
| --- | --- | --- | --- | --- | --- |

## Decision layer (frozen crop lists)

`node eval/bench.mjs` replays 80 recorded recogniser calls from 2 frozen arm(s) through the shipped grammar, repair and publish rule — no browser, no video, no wall clock. It replays
different passes from the rows above, so its counts are not expected to match
that table.

- 6 grammar-valid reads: 1 accepted
  unchanged, 2 trimmed to a
  legal window at no cost, and 3 repaired (worst 1 substitutions; a
  repaired read never publishes on its own, however many repaired reads agree).
- 1 published, 0 correct (0% precision), 3 repair-budget, 2 unconfirmed refused.


## What these numbers can and cannot say

- The clips are short (24–39 s) and the pipeline runs at roughly one analysis
  frame per second, so one pass yields only a few dozen recogniser calls and a
  handful of reads on the plates themselves. Differences of one or two reads
  between configurations are inside the noise; the raw per-run rows in
  `sweep.json` are there so that is visible rather than hidden by an average.
- A published plate needs evidence, not just confidence. A plate needs at least
  two reads that produce the same string; a single read never publishes, however
  confident, and neither does a pair of different strings. The detector sometimes
  splits one vehicle across several track ids, so an agreeing read on a nearby
  track within 2.5 s counts as the same vehicle's evidence. A read whose string
  the grammar accepted unchanged costs no repairs, and at least one such read
  must back the published string: a string the repair had to substitute
  characters into never publishes, however many repaired reads agree on it.
  Indian reads must start with a real state code, so a lost state letter cannot
  masquerade as another valid plate. Refusals are counted per track instead of
  being dropped silently.
- A live pass analyses whatever frame is on screen when the detector frees up,
  so its reads differ between runs. `--offline` steps the clip instead: the same
  frames are analysed in the same order and the tracker's windows follow footage
  time, at roughly four times the wall time per pass. Rows measured that way are
  marked at the top of this report.
- Only boxes seen in the current frame are read, fewest reads first and then
  highest detector score, so a static false positive in the gate cannot starve the
  vehicle's track, and the read interval and coast window let a two-second gate
  pass reach a decision.
- Ground truth is 3–10 plate strings per clip, transcribed from each
  footage's own burned-in overlay. That is enough to catch a regression; it is not
  enough to quote a plate-recognition accuracy for the engine as a whole.
- Nothing here was measured on South African footage, because none was
  available. The SA grammar, synthetic generator and model are built and
  tested, but the SA numbers have to wait for footage.
