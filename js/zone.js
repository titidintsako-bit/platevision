/** Four-point ROI gate: editable polygon plus live detection overlay. */

const DEFAULT_POINTS = [
  { x: 170, y: 300 },
  { x: 1120, y: 300 },
  { x: 1276, y: 714 },
  { x: 6, y: 714 },
];

const HANDLE_R = 9;
const HIT_R = 26;

export class ZoneEditor {
  constructor(overlayCanvas) {
    this.canvas = overlayCanvas;
    this.ctx = overlayCanvas.getContext("2d");
    this.points = DEFAULT_POINTS.map((p) => ({ ...p }));
    this.dragIndex = -1;
    this.hoverIndex = -1;
    this.bind();
  }

  bind() {
    const local = (event) => {
      const rect = this.canvas.getBoundingClientRect();
      return {
        x: ((event.clientX - rect.left) / rect.width) * this.canvas.width,
        y: ((event.clientY - rect.top) / rect.height) * this.canvas.height,
      };
    };

    const nearest = (point) => {
      let best = -1;
      let bestDist = HIT_R;
      this.points.forEach((p, i) => {
        const d = Math.hypot(p.x - point.x, p.y - point.y);
        if (d < bestDist) {
          bestDist = d;
          best = i;
        }
      });
      return best;
    };

    this.canvas.addEventListener("pointerdown", (event) => {
      const p = local(event);
      const idx = nearest(p);
      if (idx < 0) return;
      this.dragIndex = idx;
      this.canvas.setPointerCapture(event.pointerId);
      this.canvas.style.cursor = "grabbing";
      event.preventDefault();
    });

    this.canvas.addEventListener("pointermove", (event) => {
      const p = local(event);
      if (this.dragIndex >= 0) {
        this.points[this.dragIndex] = {
          x: Math.max(0, Math.min(this.canvas.width, p.x)),
          y: Math.max(0, Math.min(this.canvas.height, p.y)),
        };
        return;
      }
      this.hoverIndex = nearest(p);
      this.canvas.style.cursor = this.hoverIndex >= 0 ? "grab" : "crosshair";
    });

    const release = (event) => {
      if (this.dragIndex >= 0) {
        this.dragIndex = -1;
        this.canvas.style.cursor = "crosshair";
      }
      if (event && this.canvas.hasPointerCapture?.(event.pointerId)) {
        this.canvas.releasePointerCapture(event.pointerId);
      }
    };
    this.canvas.addEventListener("pointerup", release);
    this.canvas.addEventListener("pointercancel", release);
  }

  reset() {
    this.points = DEFAULT_POINTS.map((p) => ({ ...p }));
  }

  contains(x, y) {
    let inside = false;
    const pts = this.points;
    for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
      const xi = pts[i].x;
      const yi = pts[i].y;
      const xj = pts[j].x;
      const yj = pts[j].y;
      const intersects = yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi;
      if (intersects) inside = !inside;
    }
    return inside;
  }

  pointsAttr() {
    return this.points.map((p) => `${p.x},${p.y}`).join(" ");
  }

  render(state = {}) {
    const ctx = this.ctx;
    const { candidates = [], tracks = [], now = 0 } = state;
    const { width, height } = this.canvas;
    ctx.clearRect(0, 0, width, height);

    // gate fill
    ctx.beginPath();
    this.points.forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
    ctx.closePath();
    ctx.fillStyle = "rgba(79, 209, 197, 0.09)";
    ctx.fill();
    ctx.setLineDash([11, 9]);
    ctx.lineWidth = 2;
    ctx.strokeStyle = "rgba(120, 238, 228, 0.8)";
    ctx.stroke();
    ctx.setLineDash([]);

    // gate label
    const topA = this.points[0];
    const topB = this.points[1];
    // Neutral: the gate belongs to whichever camera is loaded, not to gate-a.
    const label = "GATE ROI · 4 POINTS";
    ctx.font = "600 13px ui-monospace, Menlo, monospace";
    const tw = ctx.measureText(label).width;
    const lx = (topA.x + topB.x) / 2 - tw / 2 - 10;
    const ly = (topA.y + topB.y) / 2 - 30;
    ctx.fillStyle = "rgba(6, 12, 18, 0.78)";
    ctx.fillRect(lx, ly, tw + 20, 22);
    ctx.strokeStyle = "rgba(79, 209, 197, 0.5)";
    ctx.lineWidth = 1;
    ctx.strokeRect(lx, ly, tw + 20, 22);
    ctx.fillStyle = "#7ee7dc";
    ctx.textBaseline = "middle";
    ctx.textAlign = "left";
    ctx.fillText(label, lx + 10, ly + 12);

    // candidates
    for (const c of candidates) {
      ctx.strokeStyle = "rgba(240, 181, 82, 0.55)";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 4]);
      ctx.strokeRect(c.x, c.y, c.w, c.h);
      ctx.setLineDash([]);
    }

    // tracks
    for (const t of tracks) {
      const fresh = now - t.lastSeen < 200;
      if (!fresh) continue;
      const published = t.published;
      ctx.strokeStyle = published ? "rgba(79, 209, 197, 0.95)" : "rgba(82, 168, 255, 0.75)";
      ctx.lineWidth = 2;
      ctx.strokeRect(t.box.x, t.box.y, t.box.w, t.box.h);

      if (published) {
        ctx.font = "600 14px ui-monospace, Menlo, monospace";
        const text = published;
        const tw2 = ctx.measureText(text).width;
        const bx = t.box.x;
        const by = Math.max(0, t.box.y - 26);
        ctx.fillStyle = "rgba(79, 209, 197, 0.92)";
        ctx.fillRect(bx, by, tw2 + 14, 22);
        ctx.fillStyle = "#04211f";
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(text, bx + 7, by + 12);
      }
    }

    // handles
    this.points.forEach((p, i) => {
      const active = i === this.dragIndex || i === this.hoverIndex;
      ctx.beginPath();
      ctx.arc(p.x, p.y, active ? HANDLE_R + 2 : HANDLE_R, 0, Math.PI * 2);
      ctx.fillStyle = active ? "#7ee7dc" : "rgba(8, 20, 26, 0.9)";
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#4fd1c5";
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(p.x, p.y, 2.5, 0, Math.PI * 2);
      ctx.fillStyle = active ? "#04211f" : "#4fd1c5";
      ctx.fill();
    });
  }
}
