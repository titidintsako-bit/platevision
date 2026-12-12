/**
 * Plate detector: a YOLOv8n network trained on annotated plates, exported to ONNX
 * and run in the page by ONNX Runtime Web (WebAssembly backend).
 *
 * Standard YOLO plumbing only: letterbox the frame into the network input, run the
 * graph, undo the letterbox on the raw cx/cy/w/h rows, then a greedy NMS pass.
 * No detection heuristics — the boxes come from the model.
 */

import * as ort from "../vendor/ort/ort.wasm.min.mjs";

// The exported graph is fixed: a 1x3x640x640 input and one [1, 5, 8400] output
// (four box channels plus a single plate score, one column per anchor).
const INPUT_SIZE = 640;
const OUTPUT_CHANNELS = 5;
const PAD_VALUE = 114;

export class PlateDetector {
  constructor({
    scoreThreshold = 0.3,
    iouThreshold = 0.45,
    maxDetections = 8,
  } = {}) {
    this.scoreThreshold = scoreThreshold;
    this.iouThreshold = iouThreshold;
    this.maxDetections = maxDetections;
    this.session = null;
    this.ready = false;
    this.inputName = null;
    this.lastMs = 0;
    this.runs = 0;

    // One canvas reused for every frame: the letterboxed RGB input.
    this.canvas = document.createElement("canvas");
    this.canvas.width = INPUT_SIZE;
    this.canvas.height = INPUT_SIZE;
    this.ctx = this.canvas.getContext("2d", { willReadFrequently: true });
  }

  async init() {
    ort.env.wasm.wasmPaths = new URL("../vendor/ort/", import.meta.url).href;
    // Threads need SharedArrayBuffer, which needs COOP/COEP from the server.
    // Without those headers the threaded build will not start, so stay on one
    // thread instead of failing outright (server.js sends the headers).
    ort.env.wasm.numThreads = self.crossOriginIsolated
      ? Math.max(1, Math.min(4, navigator.hardwareConcurrency || 2))
      : 1;

    this.session = await ort.InferenceSession.create(
      new URL("../vendor/models/plates.onnx", import.meta.url).href,
      { executionProviders: ["wasm"], graphOptimizationLevel: "all" },
    );
    this.inputName = this.session.inputNames[0];
    this.ready = true;
    return this;
  }

  /** Run the network on a canvas; returns plate boxes in that canvas's pixels. */
  async detect(source) {
    if (!this.ready) throw new Error("detector not ready");
    const sw = source.width;
    const sh = source.height;
    if (!sw || !sh) return [];

    const scale = Math.min(INPUT_SIZE / sw, INPUT_SIZE / sh);
    const dw = Math.round(sw * scale);
    const dh = Math.round(sh * scale);
    const dx = Math.floor((INPUT_SIZE - dw) / 2);
    const dy = Math.floor((INPUT_SIZE - dh) / 2);

    this.ctx.fillStyle = `rgb(${PAD_VALUE},${PAD_VALUE},${PAD_VALUE})`;
    this.ctx.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE);
    this.ctx.imageSmoothingEnabled = true;
    this.ctx.imageSmoothingQuality = "high";
    this.ctx.drawImage(source, dx, dy, dw, dh);

    const { data } = this.ctx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE);
    const pixels = INPUT_SIZE * INPUT_SIZE;
    const input = new Float32Array(pixels * 3);
    for (let i = 0, p = 0; i < pixels; i++, p += 4) {
      input[i] = data[p] / 255;
      input[i + pixels] = data[p + 1] / 255;
      input[i + pixels * 2] = data[p + 2] / 255;
    }

    const tensor = new ort.Tensor("float32", input, [1, 3, INPUT_SIZE, INPUT_SIZE]);
    const started = performance.now();
    const results = await this.session.run({ [this.inputName]: tensor });
    this.lastMs = performance.now() - started;
    this.runs += 1;

    const detections = [];
    for (const box of this.decode(results[this.session.outputNames[0]])) {
      if (box.score < this.scoreThreshold) continue;
      detections.push({
        x: (box.cx - box.w / 2 - dx) / scale,
        y: (box.cy - box.h / 2 - dy) / scale,
        w: box.w / scale,
        h: box.h / scale,
        score: box.score,
      });
    }
    return nms(detections, this.iouThreshold).slice(0, this.maxDetections);
  }

  /**
   * Channels-first [1, 5, N]: rows 0-3 hold cx/cy/w/h in network pixels and row 4
   * the plate score, with anchors along the fast axis.
   */
  decode(output) {
    const [, channels, anchors] = output.dims;
    if (channels !== OUTPUT_CHANNELS) {
      throw new Error(`unexpected detector output ${output.dims.join("x")}`);
    }
    const data = output.data;
    const boxes = new Array(anchors);
    for (let a = 0; a < anchors; a++) {
      boxes[a] = {
        cx: data[a],
        cy: data[anchors + a],
        w: data[anchors * 2 + a],
        h: data[anchors * 3 + a],
        score: data[anchors * 4 + a],
      };
    }
    return boxes;
  }
}

function iou(a, b) {
  const x0 = Math.max(a.x, b.x);
  const y0 = Math.max(a.y, b.y);
  const x1 = Math.min(a.x + a.w, b.x + b.w);
  const y1 = Math.min(a.y + a.h, b.y + b.h);
  if (x1 <= x0 || y1 <= y0) return 0;
  const inter = (x1 - x0) * (y1 - y0);
  return inter / (a.w * a.h + b.w * b.h - inter);
}

function nms(items, threshold) {
  const sorted = [...items].sort((a, b) => b.score - a.score);
  const kept = [];
  for (const item of sorted) {
    if (kept.some((k) => iou(k, item) > threshold)) continue;
    kept.push(item);
  }
  return kept;
}
