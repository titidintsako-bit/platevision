# PlateVision

Number-plate recognition on real CCTV footage, running entirely in the browser tab.
A trained YOLOv8n detector locates plates, a four-point road gate filters them, crops
are enhanced, a recogniser reads the characters, and per-track character voting
decides when a plate is published. Plate grammar is locale-aware — South Africa
first, with the Indian clip kept as a second locale pack — and the validators, the
repair step and the synthetic training data all read from the same definition.
No server-side inference, no API keys, no CDN: the models and runtimes are vendored,
so the page works offline.

## Run it

```bash
npm start          # http://127.0.0.1:4173
npm test           # plate-grammar unit tests
python3 eval/sweep.py   # replay the clip through every configuration, rewrite RESULTS.md
```

That runs `node server.js` (Node 18+, no build step, no dependencies to install) and
serves the project on **http://127.0.0.1:4173**.

`server.js` exists for one reason: it sends `Cross-Origin-Opener-Policy` and
`Cross-Origin-Embedder-Policy`, which makes the page cross-origin isolated. That is
what unlocks `SharedArrayBuffer`, and therefore multi-threaded WebAssembly inference.
A plain static file server cannot send those headers, so the page would silently fall
back to single-threaded inference (~2× slower) — hence `npm start` rather than
`python3 -m http.server`. It also answers byte-range requests, so the video can be
seeked; the offline pass below depends on that.

You need a browser with WebAssembly SIMD (Chrome/Edge 91+, Firefox 89+, Safari 16.4+).

### Offline pass

`?mode=offline` steps the clip frame by frame instead of playing it: the video is
paused, each analysis frame is sought to explicitly, and the OCR queue is drained
before the next step. A step only runs once the element reports the target time
with a frame decoded for it, so a slow decoder cannot leave the pipeline analysing
the previous frame or skipping the step; a step that never lands is counted in
`state.offlineSkipped` and marks the pass incomplete rather than disappearing
silently. Capture timing then stops being a variable — the same pass always
analyses the same frames — and the tracker's coast, read and clustering windows are
measured in **footage time** rather than wall time, so a slow machine cannot
silently change the pipeline's behaviour. `?fps=` sets the step rate (default 5);
`python3 eval/sweep.py --offline` measures the same arms this way.

Measured on `gate-a`, one stepped pass (156 steps) took 115–140 s against ~33 s live
and produced 71 recogniser calls and 7 plate reads against 50 and 3, because OCR is
still the bottleneck: it buys determinism and footage-time windows, not a large
increase in evidence. Two stepped passes were byte-for-byte identical — same track
ids, raw recogniser text, grammar plates, repair costs and footage timestamps, 0
skipped steps — where live passes differ between runs. `npm run check:offline` runs
those two passes and compares them (add `--clip gate-b --fps 5` for another arm).

## Pipeline

| Stage | What happens | Code |
| --- | --- | --- |
| 1. Capture | Video frame is letterboxed into a fixed 1280×720 analysis canvas, so the ROI, the overlay and the model share one coordinate space. | `js/app.js` |
| 2. Detect | YOLOv8n (`vendor/models/plates.onnx`) runs on the **gate crop**, not the full frame, so the fixed 640×640 input sees plates roughly twice as large. | `js/detector.js` |
| 3. Gate | Only boxes whose centre falls inside the draggable four-point road polygon survive; the parked bikes and side traffic drop out here. | `js/zone.js` |
| 4. Track | Boxes are associated across frames by IoU, so one vehicle keeps one identity while it crosses the gate. When the detector splits a plate across track ids, reads on nearby tracks within 2.5 s of footage whose strings are within two characters are pooled as one vehicle's evidence, and the weighted vote picks between their strings (the box alone is not enough: two cars in a queue sit 2.4 plate widths apart) — one plate read ten times can come out as `NA54KGJ` five times and `WA54KGJ` five times. | `js/tracker.js` |
| 5. Enhance | Each plate crop is padded tightly (2%, not 8% — a wide pad makes a small plate mostly bumper), upscaled to a readable glyph height, contrast-stretched and Otsu-thresholded. Otsu is the default because a tight crop's histogram is dominated by plate face and glyphs; `?binarize=0` turns it off for crops that are already clean. | `js/vision.js` |
| 6. Read | Only boxes detected in the current frame are read, fewest reads first and then highest detector score, so a static false positive in the gate cannot starve the vehicle's track and the OCR budget is not spent re-reading coasting boxes. A recogniser reads the crop with an alphanumeric whitelist; the string is checked against the locale's plate grammar and one- or two-character misreads are repaired (`?ocr=crnn` swaps in the trained CRNN). The parser reports *how many substitutions* it made, so a plate the recogniser produced is never confused with one the grammar invented. | `js/ocr.js`, `js/crnn.js`, `js/plate.js`, `js/app.js` |
| 7. Vote | Reads of one track are voted character by character with symbol-confidence weights. **A plate needs at least two reads that produce the same string; a single read never publishes, however confident.** A read the grammar accepted unchanged costs no repairs. A read that needed up to two *class-forced glyph* fixes also counts as evidence: `EFIODZT` for `EF10DZT` is not the grammar guessing, because a digit slot cannot hold an `I` and UK plates draw `1` and `I` with one stroke. Anything beyond that — a trimmed window, a slid one, three or more substitutions — never publishes on its own, however many reads agree, because that agreement is the grammar's guess rather than the recogniser's. One vehicle is one plate: a fragment track whose box overlaps a plate published in the last 2.5 s of footage, differing by one character, is the same car and is suppressed. Refusals are counted per track instead of being dropped. | `js/tracker.js`, `js/plate.js`, `js/app.js` |

The demo clip is a public ANPR sample (`footage/gate-a.mp4`) whose true plate strings
are burned into the video. Those strings, transcribed into
`footage/gate-a.labels.json`, are the labels the page scores itself against — a source
of truth the pipeline never sees.

### Resolution, measured twice on the same footage

`gate-c` and `gate-d` are the same 24 s of a UK motorway at dusk. `gate-c` is the
720p frame, so a plate is about 80×23 px. `gate-d` is the lane cropped out of the
1080p source at native pixels, so the same plate is about 120×35 px and the page's
720p analysis canvas no longer resizes it away. Every other setting is identical.

| | gate-c (720p) | gate-d (native px) |
| --- | --- | --- |
| crops that produced any text | 71% | 77% |
| plates published | 4 | 6 |
| plates exactly right | 1 | 3 |
| one vehicle, two plates | yes | no |
| reads needed a glyph fix (`BG6SUSJ` for `BG65USJ`) | yes | yes |

The step from 1 to 3 is not the extra pixels alone: the publish rule above was too
strict for a plate whose typeface prints `0` and `O` as the same glyph. Both changes
are in this tree, so the before/after for the rule was measured on `gate-d` itself:
same clip, same crops, 4 plates published and 1 correct before the rule, 6 published
and 3 correct after, with no vehicle printing two plates.

The clip is a URL parameter, not a constant. `?clip=<id>` plays
`footage/<id>.mp4` and scores it against `footage/<id>.labels.json`, so a second clip
takes three things: the video, a labels file for it, and an entry in
`eval/manifest.json`. Then `python3 eval/sweep.py <id>` measures it through exactly
the same configurations as the first, and the sweep aborts if the labels file and the
manifest disagree rather than quietly scoring every read as wrong.

## What this repository carries

The public tree holds one clip, `footage/gate-a.mp4`. `eval/manifest.json` still
names `gate-b`, `gate-c` and `gate-d`, and `RESULTS.md` quotes numbers from them.
Those clips are not in the repository: we have no right to republish them, so their
`footage/*.labels.json` files are left out of the tree as well. A sweep over those
ids needs the video file and will fail or skip there. Only the `gate-a` rows
reproduce from a clean checkout.

## Measured numbers

All figures below were measured on this project's machine (8-core laptop, Chromium,
WASM backend), not taken from a paper.

| Measurement | Value | Notes |
| --- | --- | --- |
| Detector inference, 4 WASM threads | **~0.32 s / frame** | with `server.js` (COOP/COEP ⇒ `crossOriginIsolated`) |
| Detector inference, single thread | **~0.63 s / frame** | plain static server, no `SharedArrayBuffer` |
| Detector input | fixed `1×3×640×640`, output `[1, 5, 8400]` | four box channels + one plate score |
| OCR per crop, Tesseract | **~0.68 s** mean, 0.51 s median over 357 crops | LSTM on the enhanced 3× upscale; the mean moves with machine load |
| OCR per crop, CRNN | **~0.019 s** mean, 0.016 s median over 102 crops | 0.6 M-parameter model, `?ocr=crnn` |
| End-to-end analysis rate | **~1–2 frames / s** | detector and OCR share one queue; this is not 30 fps analytics |
| Detector confidence on real plates in the clip | **0.35 – 0.87** | lower scores on plates further from the camera |
| Model quality (author's figures) | P 0.973, R 0.957, mAP@50 0.981, mAP@50-95 0.863 | reported on the model's own validation split |

**Accuracy is measured, not asserted, and it is currently the weak part.** The full
ablation table, with the exact commands that produced it, is in
[RESULTS.md](RESULTS.md). The summary of what a real run of this clip shows:

- Across twelve passes Tesseract was handed 357 real crops and returned any text for
  **21%** of them (15–29% per arm; the CRNN's 100% is excluded from that figure, since
  it emits characters for a railing). Of those, 1.5–5.0 per pass were grammatical
  plates, at a **character error rate of 0.23–0.27** against the nearest labelled
  plate — two or three characters wrong out of ten.
- The trained CRNN (`?ocr=crnn`) is **~36× faster** (19 ms vs 680 ms per crop) and
  returns text for every crop, but its CER on the same footage is **0.75–0.78**:
  trained only on synthetic renders, it has not crossed the domain gap to real CCTV
  glyphs. That is why the page still defaults to Tesseract, and why the CRNN is
  behind a query flag rather than shipped as the default.
- **The pipeline publishes, but it does not yet read.** Every arm now publishes zero
  to two plates per pass. Across twelve passes it published **14** plates, of which
  **one** — `KA02MM9091`, in one binarised pass — was correct. That is about 7%
  precision, and it is the honest headline: a plate in the log is not a plate that was
  recognised.
- The grammar repair step was the largest single source of the rest. It turns a mangled
  read such as `4024N1826` into a legal, confident and entirely wrong `QZ4N1826`. Every
  read now records how many substitutions the repair needed: a repaired string
  publishes only when a read that produced the same string unmodified backs it, so
  repeated agreement on a repair is never enough. Re-running the same
  twelve passes published 14 plates instead of 43, refusing 28 tracks on that budget,
  and the same single plate was still the only correct one. What is left is genuine
  misreading rather than invention: `AO2MN1826` printed for `KA02MN1826`.
- Exact-match accuracy for the pipeline as a whole is **0 of 3 plates** on every arm
  except that one binarised pass, which got 1 of 3. Do not quote anything else.

Two tools back those numbers, and they answer different questions.
`python3 eval/sweep.py [--reps N]` drives the shipped app in headless Chromium
(~34 s per pass) and regenerates `RESULTS.md`; `--render` rewrites it from the last
`eval/results/sweep.json` without measuring again. `node eval/bench.mjs` replays
frozen crop lists from `eval/fixtures/` through the grammar, repair and publish rule
in under a second — no browser, no video, no wall clock — and fails if two replays
disagree. The bench is what makes a decision-layer change measurable; re-freeze with
`python3 eval/freeze.py` (and `--query "ocr=tess&binarize=0"` for a second arm) after
touching the detector, the crop preprocessing or the recogniser.

## Watchlist

`watchlist.json` holds plate strings that must raise an alarm. When a published
plate matches one, the page shows a red banner with the plate and the reason, and
plays two short rising tones. The recent-plates log marks the row `wanted`. The
alarm latches on the plate string, so one car shouts once, and a read that is one
character out does not shout at all.

Load another list with the **Watchlist** button: a `.json` file (an array of
strings, or `{"name": "…", "plates": [{"plate": "…", "reason": "…"}]}`) or a
plain `.txt` file with one plate per line, optionally followed by a comma and a
reason. `#` starts a comment. The loaded list replaces the shipped one for that
session; the file on disk is not changed.

The shipped list holds three strings from the sample clips, so the demo has a hit
to show: `KA02MM9091` on `gate-a`, and `BG65USJ` and `EF10DZT` on `gate-d`. These
are demo entries with made-up reasons, not real reports. Nothing leaves the page:
the list is read from disk, the match runs in the tab, and no read is sent
anywhere.

## Wanted photos

When a published plate matches the watchlist, the page saves a photo of the frame
that produced the read. The car is in the photo, and a red box marks its plate.
The photo shows in the alarm banner and in the **Wanted photos** panel.

Photos stay in the browser's own storage (IndexedDB) on this computer, up to 40,
newest first. They are still there after a reload or a restart. Nothing is
uploaded. Click a photo, or its **Save** link, to write a JPEG named
`wanted-<plate>-<time>.jpg` to disk. With privacy on, the list keeps the plate
masked and the picture blurred.

## Live Gate Board

Press **Board** in the top bar (or the **B** key) for the big-screen view. The feed
stays on the left. The right side becomes a board with a large latest plate, a
public scoreboard (plates read, wanted hits, vehicles, average read) and a list of
plate cards that slide in as cars pass. A wanted plate marks its card red and keeps
the banner and alarm from the watchlist.

The board reads the same published list as the dashboard, so the numbers are counts
of what the pipeline already did. It adds no new measurement. Open
`?board=1` to start on the board, which is the demo shortcut.

## Demo controls

Four controls make the demo safe to run in front of an audience.

- **Live camera** reads plates from a webcam or phone camera. Click it again to go
  back to the sample clip. The page must be opened on `http://127.0.0.1` or
  `https`, because the browser only gives the camera to a secure page. Press **C**
  to start or stop it from any screen, including the board.
- **Test alarm** plays the two-tone alarm and shows the banner marked
  "Alarm test · this is not a real hit". It does not add a hit or change a count.
  Use it once before the room fills, to check the sound.
- **Plate story**: click a plate card on the board, or a row in Recent plates, to
  replay the few seconds around that crossing with the plate crop. **Esc** closes
  it. A live camera keeps no recording, so the panel shows the crop and says so.
- **Privacy** (or the **P** key) keeps the first two and last two characters of
  each plate and masks the middle with dots. It also blurs every plate picture.
  The log, the watchlist and the counts do not change. Open `?privacy=1` to start
  with it on, for the moment a camera crew walks in.

## South Africa

The project's target locale is South Africa; the Indian clip is kept as a second
locale pack so the pipeline can be measured on footage that actually exists.

`js/locales.js` holds both grammars. The South African pack covers the shapes a
registrar can issue:

| Shape | Meaning | Example |
| --- | --- | --- |
| `LLLDDDXX` | three letters, three digits, two-letter province suffix (MP, EC, NC, FS, NW) | `BCD123MP` |
| `LLLDDDL` | Limpopo: one-letter suffix, seven characters total | `KSM068L` |
| `LLDDLLGP` | Gauteng since Dec 2023 | `GR00VYGP` |
| `LLDDLLZN` | KwaZulu-Natal since Dec 2023 | `BL00MYZN` |
| `LLLDDDGP` | legacy Gauteng | `SJF067GP` |
| `C...` | Western Cape town prefixes (`CA`, `CAA`, …) | `CA123456` |

Two rules are encoded as hard constraints rather than heuristics, because they are
facts about issuance: **vowels are not issued on private plates** (so an `A` read in
a letter slot is a misread, while an `0` in a letter slot is a `O`→`0`/`D` misread),
and province suffixes are a closed set, so a plate whose suffix is not one of them is
not a plate. Repairs only ever move a character to its visual twin (`0`↔`O`, `1`↔`I`,
`5`↔`S`, `8`↔`B`, `2`↔`Z`) inside the slot the shape allows.

Status, stated plainly: the SA grammar, the SA synthetic renderer and an SA CRNN
are built and tested (`npm test`, 8/8), and the SA model reaches 96% exact match on
held-out synthetic renders. **It has not been measured on real South African
footage, because none was available.** South African plates also legally use the
proprietary SANS 1116 "GE" typeface, which is not bundled; the renderer substitutes
a bold sans, so SA synthetic data is easier than the real thing. Filming 30 seconds
of a gate with legible plates is the single highest-value next step.

## Known limitations

- Plates smaller than roughly 20 px tall in the frame are beyond the recogniser;
  motion blur and H.264 compression dominate what is left.
- The detector is a generic international plate model, not fine-tuned on Indian
  plates; two-wheeler plates and heavily stylised fonts are out of distribution.
- The ROI gate assumes a fixed camera. The sample clip pans, so a gate drawn for one
  moment is only approximate for the next. The default gate is the one drawn for
  `gate-a`; footage from another camera needs its own gate before its numbers mean
  anything.
- Tesseract is the accuracy bottleneck at this plate size. A CRNN was trained for
  this project to fix that, and it is faster but *less* accurate on real footage —
  the next step is fine-tuning it on real labelled crops, which needs footage.
- Every number here is Indian footage. No South African clip was available, so the
  SA grammar, synthetic data and SA model are built and tested but not benchmarked.
- `server.js` answers byte ranges, so playback, scrubbing and the offline pass all
  rely on it; a plain static server would still work for playback but not for
  stepping.
- Single-threaded inference is ~2× slower, which is the fallback whenever the page is
  not cross-origin isolated.

## Layout

```
index.html            page markup
styles.css            styling
js/app.js             orchestrator: capture, queue, voting, UI
js/detector.js        ONNX YOLOv8 inference, letterbox, decode, NMS
js/vision.js          crop enhancement (upscale, contrast stretch, optional threshold)
js/ocr.js             Tesseract wrapper (default recogniser)
js/crnn.js            trained CRNN recogniser (ONNX, ?ocr=crnn)
js/plate.js           locale plate grammars: parse, validate, repair
js/locales.js         South African and Indian plate definitions
js/tracker.js         IoU tracking and character-wise voting
js/zone.js            draggable four-point ROI gate
js/watchlist.js       watchlist parsing and exact matching
watchlist.json        the shipped watchlist of plate strings
server.js             static server with COOP/COEP
footage/              demo clip + its ground-truth labels
eval/                 Playwright harness, ablation sweep, frozen-crop benchmark, RESULTS.md generator
training/             synthetic plate generator, CRNN trainer, ONNX export
tests/                plate-grammar unit tests (node --test)
vendor/               model, ONNX Runtime Web, Tesseract (all vendored, offline)
```

## Licences

- Detection model: **CC BY 4.0** (YOLOv8n plate model by Murd0ck)
- Demo footage: **Apache-2.0** (Kaggle `car-number-plate-video`, transcoded)
- Tesseract.js, tesseract.js-core, `eng.traineddata`: **Apache-2.0**
- CRNN weights in `vendor/models/crnn*.onnx`: trained here from synthetic renders;
  renders use Liberation Sans Bold (**SIL OFL 1.1**) as a stand-in for the
  proprietary SANS 1116 plate typeface
- onnxruntime-web: **MIT**

Full attribution, source links and the exact files vendored are in
[ATTRIBUTIONS.md](ATTRIBUTIONS.md). This project's own code is **MIT** (see
[LICENSE](LICENSE)); the bundled third-party files above keep their own terms.
