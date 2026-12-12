# Training a plate recogniser

Tesseract was the accuracy bottleneck: on real CCTV crops it read seven of eight
characters and got the eighth wrong. This directory trains a small CRNN on
synthetic plate crops and exports it as ONNX for the browser.

```bash
# 1. render synthetic crops (no footage needed)
python3 training/gen_synth.py --n 12000 --locale za --out training/data/za
python3 training/gen_synth.py --n 12000 --locale in --out training/data/in

# 2. train + export (CPU is enough; ~0.6 M parameters)
python3 training/train_crnn.py --data training/data/za --epochs 10 \
        --out training/out/crnn_za.pt --onnx vendor/models/crnn.onnx
```

The app loads `vendor/models/crnn.onnx` by default and falls back to Tesseract if
the weights are missing. `?ocr=tess` forces Tesseract, `?ocr=crnn` forces the
trained model, and `eval/sweep.py` runs both through the same harness.

## What the generator does

`gen_synth.py` renders a plate string on a plate-shaped background with a
provincial band, then corrupts it the way a CCTV camera would: perspective jitter,
rotation, illumination gradient, defocus and motion blur, sensor noise, JPEG
compression at 30–92 quality, and a downscale-then-upscale pass that destroys
detail the way a low-resolution camera does.

Formats are drawn from the locale pack (`js/locales.js`), so the synthetic data and
the runtime grammar cannot drift apart:

- **South Africa** — suffix 3-letter/3-digit provinces, Gauteng and KZN modern
  `AA 00 AA` plates, legacy Gauteng, Western Cape town prefixes, personalised
  plates. Letter groups are drawn from the consonant alphabet, because SA does not
  issue vowels on private plates.
- **India** — state code, RTO digits, series letters, four digits.

## Known limits — read before quoting a number

- **The typeface is a substitute.** South African plates are legally required to
  use the proprietary "GE" font (SANS 1116). These renders use a bold sans
  (Liberation Sans Bold here) that is *metrically similar, not identical*. The
  generated data also omits the provincial coat of arms and the SABS certification
  mark, and keeps the plate border simple. Character shapes are therefore easier
  than on a real plate.
- **Synthetic-only training.** The model never sees a real photo. Whatever
  domain gap exists between a render and a CCTV frame is *measured* by the eval
  harness, not assumed away.
- **Validation is synthetic too.** The exact-match and CER figures printed during
  training are on a held-out slice of the same synthetic distribution. They say the
  model learned the task; they say nothing about real footage. The real number
  lives in `RESULTS.md`.
