/** Tesseract LSTM wrapper plus plate-format repair. */

import {
  analysePlate as analysePlateImpl,
  normalizePlate as normalizePlateImpl,
  getLocaleId,
  setLocale,
} from "./plate.js";
export const OCR_WHITELIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";

export { setLocale, getLocaleId };


/**
 * Clean raw recogniser output and snap it to the active locale's plate grammar.
 * Delegated to plate.js so the locale pack (SA or IN) owns the rules.
 */
export function normalizePlate(raw) {
  return normalizePlateImpl(raw);
}

/**
 * Analyse a read without flattening it to a string: the caller needs to know
 * whether the plate was recognised or repaired before it can publish it.
 */
export function analysePlate(raw) {
  return analysePlateImpl(raw);
}

export class OcrEngine {
  constructor() {
    this.engineName = "tesseract";
    this.worker = null;
    this.ready = false;
    this.error = null;
    this.lastMs = 0;
  }

  async init() {
    if (!window.Tesseract) throw new Error("Tesseract runtime missing");
    const asset = (path) => new URL(path, import.meta.url).href;
    this.worker = await window.Tesseract.createWorker("eng", 1, {
      workerPath: asset("../vendor/tesseract/worker.min.js"),
      corePath: asset("../vendor/tesseract/"),
      langPath: asset("../vendor/lang"),
      gzip: true,
      cacheMethod: "none",
      logger: () => {},
    });
    await this.worker.setParameters({
      tessedit_char_whitelist: OCR_WHITELIST,
      tessedit_pageseg_mode: "7",
      preserve_interword_spaces: "0",
      user_defined_dpi: "300",
    });
    this.ready = true;
    return this;
  }

  async recognize(canvas) {
    if (!this.ready) throw new Error("OCR engine not ready");
    const started = performance.now();
    const { data } = await this.worker.recognize(canvas, {}, { text: true });
    this.lastMs = performance.now() - started;

    // Tesseract's aggregate word/line confidence is unreliable for single-line
    // whitelisted plates (it reports 0 even when every glyph is confident), so
    // the symbol confidences are averaged instead.
    const symbols = (data.symbols || []).filter(
      (symbol) => symbol.text && /[A-Z0-9]/i.test(symbol.text),
    );
    const symbolConfidence = symbols.length
      ? symbols.reduce((sum, symbol) => sum + symbol.confidence, 0) / symbols.length
      : 0;

    return {
      raw: (data.text || "").trim(),
      confidence: Math.round(Math.max(data.confidence || 0, symbolConfidence)),
      symbols,
      ms: this.lastMs,
    };
  }

  async dispose() {
    if (this.worker) await this.worker.terminate();
    this.worker = null;
    this.ready = false;
  }
}
