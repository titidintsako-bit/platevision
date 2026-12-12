/**
 * Crop preparation for the recogniser. The detector decides *where* a plate is;
 * this module turns that box into the cleanest possible glyph image.
 */

const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

export function grayFromImageData(imageData) {
  const { data, width, height } = imageData;
  const gray = new Uint8ClampedArray(width * height);
  for (let i = 0, p = 0; i < gray.length; i++, p += 4) {
    gray[i] = (data[p] * 77 + data[p + 1] * 150 + data[p + 2] * 29) >> 8;
  }
  return gray;
}

/** Percentile contrast stretch: ignore the darkest/brightest 2% of pixels. */
function stretch(img, gray) {
  const hist = new Uint32Array(256);
  for (const v of gray) hist[v]++;
  const total = gray.length;
  let lo = 0;
  let hi = 255;
  let acc = 0;
  for (let i = 0; i < 256; i++) {
    acc += hist[i];
    if (acc > total * 0.02) {
      lo = i;
      break;
    }
  }
  acc = 0;
  for (let i = 255; i >= 0; i--) {
    acc += hist[i];
    if (acc > total * 0.02) {
      hi = i;
      break;
    }
  }
  const span = Math.max(1, hi - lo);
  for (let i = 0, p = 0; i < gray.length; i++, p += 4) {
    const v = clamp(((gray[i] - lo) / span) * 255, 0, 255);
    img.data[p] = v;
    img.data[p + 1] = v;
    img.data[p + 2] = v;
  }
  return { lo, hi };
}

/**
 * Otsu threshold: the split that minimises within-class variance over this crop's
 * own histogram.
 *
 * A tight crop is dominated by two populations — plate face and glyph strokes —
 * so Otsu lands between them. The box-blurred adaptive threshold this replaced
 * needed a large window and turned plate faces into speckle on the same crops:
 * measured on small UK plates it returned one or two glyphs where Otsu returns
 * the whole string.
 */
function otsuBinarize(img, region = null) {
  const { data, width } = img;
  const x0 = region ? region.x : 0;
  const y0 = region ? region.y : 0;
  const rw = region ? region.w : img.width;
  const rh = region ? region.h : img.height;

  const hist = new Uint32Array(256);
  const total = rw * rh;
  for (let y = y0; y < y0 + rh; y++) {
    for (let x = x0; x < x0 + rw; x++) {
      const p = (y * width + x) * 4;
      hist[(data[p] * 77 + data[p + 1] * 150 + data[p + 2] * 29) >> 8]++;
    }
  }

  let sum = 0;
  for (let i = 0; i < 256; i++) sum += i * hist[i];

  let sumB = 0;
  let weightB = 0;
  let best = -1;
  let threshold = 127;
  for (let i = 0; i < 256; i++) {
    weightB += hist[i];
    if (!weightB) continue;
    const weightF = total - weightB;
    if (!weightF) break;
    sumB += i * hist[i];
    const meanB = sumB / weightB;
    const meanF = (sum - sumB) / weightF;
    const between = weightB * weightF * (meanB - meanF) * (meanB - meanF);
    if (between > best) {
      best = between;
      threshold = i;
    }
  }

  for (let y = y0; y < y0 + rh; y++) {
    for (let x = x0; x < x0 + rw; x++) {
      const p = (y * width + x) * 4;
      const gray = (data[p] * 77 + data[p + 1] * 150 + data[p + 2] * 29) >> 8;
      const v = gray > threshold ? 255 : 0;
      data[p] = v;
      data[p + 1] = v;
      data[p + 2] = v;
    }
  }
  return threshold;
}

/**
 * Crop the plate, upscale until glyphs are big enough for the recogniser, then
 * stretch contrast and (optionally) binarise. Binarising is what makes small,
 * low-resolution plates readable; on already clean crops it is skipped.
 *
 * The pad is deliberately tight: at 8% a small plate crop was mostly bumper and
 * headlight, and the recogniser returned one or two glyphs from the whole string.
 */
export function enhanceCrop(source, rect, options = {}) {
  const {
    pad = 0.02,
    targetHeight = 96,
    maxScale = 8,
    border = 12,
    binarize = true,
    minHeightForBinarize = 0,
  } = options;
  const sw = source.width || source.videoWidth || source.naturalWidth;
  const sh = source.height || source.videoHeight || source.naturalHeight;

  const padX = rect.w * pad;
  const padY = rect.h * pad;
  const sx = clamp(Math.floor(rect.x - padX), 0, sw - 2);
  const sy = clamp(Math.floor(rect.y - padY), 0, sh - 2);
  const ex = clamp(Math.ceil(rect.x + rect.w + padX), sx + 2, sw);
  const ey = clamp(Math.ceil(rect.y + rect.h + padY), sy + 2, sh);
  const cw = ex - sx;
  const ch = ey - sy;

  const scale = clamp(targetHeight / ch, 1, maxScale);
  const outW = Math.max(8, Math.round(cw * scale));
  const outH = Math.max(8, Math.round(ch * scale));

  const canvas = document.createElement("canvas");
  canvas.width = outW + border * 2;
  canvas.height = outH + border * 2;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });

  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(source, sx, sy, cw, ch, border, border, outW, outH);

  let img = ctx.getImageData(0, 0, canvas.width, canvas.height);
  const gray = grayFromImageData(img);
  stretch(img, gray);

  if (binarize && ch >= minHeightForBinarize) {
    // Threshold the plate area only. The white border is padding for the
    // recogniser, not part of the plate: counting it pushes Otsu's split towards
    // the plate face, which turned whole strings into blobs.
    otsuBinarize(img, { x: border, y: border, w: outW, h: outH });
  }

  ctx.putImageData(img, 0, 0);
  return { canvas, scale, source: { x: sx, y: sy, w: cw, h: ch } };
}
