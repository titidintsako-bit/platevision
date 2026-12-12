/**
 * CRNN plate recogniser: a small CNN + BiLSTM + CTC model trained on synthetic
 * plate crops and run through ONNX Runtime Web. Same interface as OcrEngine, so
 * the pipeline can swap recognisers without knowing which one it has.
 */

import * as ort from "../vendor/ort/ort.wasm.min.mjs";
import { getLocaleId } from "./plate.js";

const IMG_W = 128;
const IMG_H = 32;
const ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";

// One model per locale, because the two grammars put letters and digits in
// different places; a single model would have to average the two.
const MODEL_URLS = {
  za: new URL("../vendor/models/crnn.onnx", import.meta.url).href,
  in: new URL("../vendor/models/crnn-in.onnx", import.meta.url).href,
};

export class CrnnRecognizer {
  constructor({ modelUrl } = {}) {
    this.engineName = "crnn";
    this.modelUrl = modelUrl || null;
    this.sessions = new Map();
    this.session = null;
    this.loadedLocale = null;
    this.ready = false;
    this.lastMs = 0;
    this.canvas = document.createElement("canvas");
    this.canvas.width = IMG_W;
    this.canvas.height = IMG_H;
    this.ctx = this.canvas.getContext("2d", { willReadFrequently: true });
  }

  async init() {
    ort.env.wasm.wasmPaths = new URL("../vendor/ort/", import.meta.url).href;
    ort.env.wasm.numThreads = self.crossOriginIsolated
      ? Math.max(1, Math.min(4, navigator.hardwareConcurrency || 2))
      : 1;
    await this.load(getLocaleId());
    this.ready = true;
    return this;
  }

  /** Load (and cache) the model for a locale; the clip's locale decides which. */
  async load(localeId) {
    const id = MODEL_URLS[localeId] ? localeId : "za";
    if (this.loadedLocale === id) return;
    let session = this.sessions.get(id);
    if (!session) {
      session = await ort.InferenceSession.create(this.modelUrl || MODEL_URLS[id], {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
      this.sessions.set(id, session);
    }
    this.session = session;
    this.loadedLocale = id;
    this.ready = true;
  }

  /** Resize the crop to the model input, run it, greedy-decode the CTC output. */
  async recognize(source) {
    if (!this.ready) throw new Error("recogniser not ready");
    // An uploaded clip or a locale switch can change the grammar mid-session.
    await this.load(getLocaleId());
    // Keep the plate's aspect ratio: stretching a 2.8:1 CCTV crop into the model's
    // 4:1 input squeezes every glyph and the model reads narrow letters as digits.
    this.ctx.imageSmoothingEnabled = true;
    this.ctx.imageSmoothingQuality = "high";
    this.ctx.fillStyle = "#808080";
    this.ctx.fillRect(0, 0, IMG_W, IMG_H);
    const sw = source.width || IMG_W;
    const sh = source.height || IMG_H;
    const scale = Math.min(IMG_W / sw, IMG_H / sh);
    const dw = Math.min(IMG_W, Math.round(sw * scale));
    const dh = Math.min(IMG_H, Math.round(sh * scale));
    this.ctx.drawImage(source, 0, 0, sw, sh, (IMG_W - dw) >> 1, (IMG_H - dh) >> 1, dw, dh);

    const { data } = this.ctx.getImageData(0, 0, IMG_W, IMG_H);
    const input = new Float32Array(IMG_W * IMG_H);
    for (let i = 0, p = 0; i < input.length; i++, p += 4) {
      const gray = (data[p] * 77 + data[p + 1] * 150 + data[p + 2] * 29) >> 8;
      input[i] = (gray / 255 - 0.5) / 0.5;
    }

    const tensor = new ort.Tensor("float32", input, [1, 1, IMG_H, IMG_W]);
    const started = performance.now();
    const out = await this.session.run({ [this.session.inputNames[0]]: tensor });
    this.lastMs = performance.now() - started;

    const logits = out[this.session.outputNames[0]]; // [1, T, C] log-softmax
    const [, steps, classes] = logits.dims;
    const probs = logits.data;

    let text = "";
    let prev = 0;
    let confidenceSum = 0;
    let confidenceCount = 0;
    for (let t = 0; t < steps; t++) {
      let best = 0;
      let bestP = -Infinity;
      for (let c = 0; c < classes; c++) {
        const value = probs[t * classes + c];
        if (value > bestP) {
          bestP = value;
          best = c;
        }
      }
      if (best !== 0 && best !== prev) {
        text += ALPHABET[best - 1];
        confidenceSum += Math.exp(bestP);
        confidenceCount += 1;
      }
      prev = best;
    }

    return {
      raw: text,
      confidence: Math.round(
        confidenceCount ? (confidenceSum / confidenceCount) * 100 : 0,
      ),
      symbols: [],
      ms: this.lastMs,
    };
  }

  async dispose() {
    this.session = null;
    this.ready = false;
  }
}
