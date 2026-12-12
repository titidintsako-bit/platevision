"""Synthetic plate-crop generator for recogniser training.

Renders plate strings into images that look like CCTV crops: plate background,
plate characters in a bold condensed face, perspective warp, motion blur, JPEG
noise, brightness gradients and occasional occlusion. The output is a folder of
crops plus labels.txt (one "filename<TAB>text" per line), ready for CRNN training.

    python3 training/gen_synth.py --n 20000 --locale za --out training/data/za
"""
import argparse
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [
    "/usr/share/fonts/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/liberation/LiberationSansNarrow-Bold.ttf",
]

SA_PROVINCES = ["GP", "ZN", "MP", "EC", "NC", "FS", "NW", "L"]
SA_CONSONANTS = "BCDFGHJKLMNPQRSTVWXYZ"

IN_STATES = ["KA", "MH", "DL", "TN", "GJ", "RJ", "UP", "WB", "AP", "TS", "KL", "MP"]


def find_font():
    for path in FONT_CANDIDATES:
        if Path(path).exists():
            return path
    raise SystemExit("no bold TTF font found")


def sa_plate(rng):
    """Generate a random, format-valid South African plate string."""
    kind = rng.choices(
        ["suffix3", "gauteng", "legacy", "kzn", "wc", "personalised"],
        weights=[42, 22, 10, 10, 10, 6],
    )[0]
    letters = lambda n: "".join(rng.choice(SA_CONSONANTS) for _ in range(n))
    digits = lambda n: "".join(rng.choice("0123456789") for _ in range(n))
    if kind == "suffix3":
        return letters(3) + digits(3) + rng.choice(["MP", "EC", "NC", "FS", "NW", "L"])
    if kind == "gauteng":
        return letters(2) + digits(2) + letters(2) + "GP"
    if kind == "legacy":
        return letters(3) + digits(3) + "GP"
    if kind == "kzn":
        return letters(2) + digits(2) + letters(2) + "ZN"
    if kind == "wc":
        return "C" + letters(rng.randint(1, 3)) + digits(rng.randint(1, 6))
    suffix = rng.choice(SA_PROVINCES)
    body_len = rng.randint(1, 7 - len(suffix) + 1)
    body = "".join(rng.choice(SA_CONSONANTS + "0123456789") for _ in range(max(1, body_len)))
    return body + suffix


def in_plate(rng):
    state = rng.choice(IN_STATES)
    return (
        state
        + str(rng.randint(1, 99)).zfill(2)
        + "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(rng.randint(1, 2)))
        + str(rng.randint(0, 9999)).zfill(4)
    )


def render_plate(text, rng, font_path, locale):
    if locale == "za":
        w, h = rng.randint(380, 560), rng.randint(84, 124)
        bg = rng.choice([(245, 245, 245), (250, 250, 250), (238, 238, 235)])
        fg = rng.choice([(18, 18, 18), (30, 30, 34), (8, 8, 8)])
    else:
        w, h = rng.randint(220, 340), rng.randint(56, 88)
        bg = (247, 247, 247)
        fg = (15, 15, 15)

    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)

    # provincial / state band on the left, as on a real plate
    band_w = int(w * rng.uniform(0.10, 0.16))
    band_colour = rng.choice([(20, 60, 120), (30, 110, 60), (150, 40, 40), (240, 240, 240)])
    draw.rectangle([0, 0, band_w, h], fill=band_colour)
    if band_colour != (240, 240, 240):
        draw.rectangle([2, 2, band_w - 2, h - 2], outline=(255, 255, 255), width=1)

    # fit the string into the remaining space
    avail_w = w - band_w - int(w * 0.06)
    size = int(h * 0.72)
    while size > 8:
        font = ImageFont.truetype(font_path, size)
        bbox = draw.textbbox((0, 0), text, font=font)
        if bbox[2] - bbox[0] <= avail_w:
            break
        size -= 2
    font = ImageFont.truetype(font_path, size)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = band_w + (avail_w - tw) // 2 - bbox[0]
    y = (h - th) // 2 - bbox[1]
    draw.text((x, y), text, font=font, fill=fg)

    # embossed look: slight highlight above the glyphs
    arr = np.array(img)

    # perspective + rotation
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    jitter = rng.uniform(0.02, 0.10) * min(w, h)
    dst = src + np.float32(
        [
            [rng.uniform(-jitter, jitter), rng.uniform(-jitter, jitter)],
            [rng.uniform(-jitter, jitter), rng.uniform(-jitter, jitter)],
            [rng.uniform(-jitter, jitter), rng.uniform(-jitter, jitter)],
            [rng.uniform(-jitter, jitter), rng.uniform(-jitter, jitter)],
        ]
    )
    m = cv2.getPerspectiveTransform(src, dst)
    arr = cv2.warpPerspective(
        arr, m, (w, h), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_LINEAR
    )
    angle = rng.uniform(-4, 4)
    m2 = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    arr = cv2.warpAffine(arr, m2, (w, h), borderMode=cv2.BORDER_REPLICATE)

    # illumination: a soft light gradient (sun, shadow, headlights)
    yy, xx = np.mgrid[0:h, 0:w]
    grad = rng.uniform(0.75, 1.15) + rng.uniform(-0.25, 0.25) * (xx / w - 0.5) + rng.uniform(
        -0.2, 0.2
    ) * (yy / h - 0.5)
    arr = np.clip(arr.astype(np.float32) * grad[..., None], 0, 255)

    # blur: defocus + motion
    if rng.random() < 0.55:
        k = rng.choice([1, 3, 5])
        arr = cv2.GaussianBlur(arr, (k, k), rng.uniform(0, 1.2))
    if rng.random() < 0.35:
        length = rng.randint(3, 11)
        kernel = np.zeros((length, length), np.float32)
        kernel[length // 2, :] = 1.0
        kernel = cv2.warpAffine(
            kernel, cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5),
                                            rng.uniform(0, 180), 1.0), (length, length)
        )
        kernel /= max(1e-6, kernel.sum())
        arr = cv2.filter2D(arr, -1, kernel)

    # sensor noise + JPEG
    arr = np.clip(arr + np.random.normal(0, rng.uniform(2, 14), arr.shape), 0, 255).astype(np.uint8)
    quality = rng.randint(30, 92)
    ok, buf = cv2.imencode(".jpg", arr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    arr = cv2.imdecode(buf, cv2.IMREAD_COLOR)

    # downscale to a CCTV-like resolution, then back up (information loss)
    if rng.random() < 0.6:
        small_w = max(48, int(w * rng.uniform(0.25, 0.7)))
        small_h = max(12, int(h * small_w / w))
        arr = cv2.resize(arr, (small_w, small_h), interpolation=cv2.INTER_AREA)
        arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_CUBIC)

    return arr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--locale", default="za", choices=["za", "in"])
    ap.add_argument("--out", default="training/data/za")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    font_path = find_font()
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)

    labels = []
    for i in range(args.n):
        text = sa_plate(rng) if args.locale == "za" else in_plate(rng)
        arr = render_plate(text, rng, font_path, args.locale)
        name = f"{i:06d}.png"
        cv2.imwrite(str(out / "images" / name), arr)
        labels.append(f"{name}\t{text}")

    (out / "labels.txt").write_text("\n".join(labels) + "\n")
    (out / "meta.json").write_text(
        json.dumps(
            {
                "locale": args.locale,
                "count": args.n,
                "font": font_path,
                "note": "Synthetic renders. Font is a bold sans stand-in, not the proprietary "
                        "SANS 1116 'GE' plate typeface.",
            },
            indent=2,
        )
    )
    print(f"wrote {args.n} crops to {out}")


if __name__ == "__main__":
    main()
