/** IoU tracking across frames plus character-level voting per track. */

function iou(a, b) {
  const x0 = Math.max(a.x, b.x);
  const y0 = Math.max(a.y, b.y);
  const x1 = Math.min(a.x + a.w, b.x + b.w);
  const y1 = Math.min(a.y + a.h, b.y + b.h);
  if (x1 <= x0 || y1 <= y0) return 0;
  const inter = (x1 - x0) * (y1 - y0);
  return inter / (a.w * a.h + b.w * b.h - inter);
}

/**
 * How long two reads of the same string may be apart and still describe the same
 * vehicle. Longer than a read interval and shorter than a gate pass, so a plate
 * that loops back through the clip is not counted twice but a split track is.
 */
export const CLUSTER_MS = 2500;

/**
 * How many characters apart two reads may be and still describe one vehicle's
 * plate. The box test alone cannot do this job: measured on gate-d, two cars in
 * neighbouring lanes sit 2.4 plate widths apart, inside the 3-width box window, so
 * a queue would pool its neighbours. Two plates that differ by more than this are
 * different cars, whatever their boxes say.
 */
export const POOL_EDITS = 2;

/**
 * How many class-forced glyph substitutions a read may need and still count as
 * evidence. `0` read as `O`, `1` as `I`, `5` as `S`: the typeface draws both
 * members of the pair the same way, so the slot decides the class and the
 * substitution is not a guess. More than two starts to be a different plate.
 *
 * This is a publish decision, so it lives here with `decide()` rather than in the
 * parser: plate.js reports what it did to the read (`cost`, `trimmed`) and this
 * file decides what that is worth.
 */
export const TWIN_BUDGET = 2;

/** Levenshtein distance, used to tell one plate read twice from two plates. */
export function editDistance(a, b) {
  if (a === b) return 0;
  let prev = Array.from({ length: b.length + 1 }, (_, i) => i);
  for (let i = 1; i <= a.length; i++) {
    const cur = [i];
    for (let j = 1; j <= b.length; j++) {
      cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
    }
    prev = cur;
  }
  return prev[b.length];
}

export class PlateTracker {
  constructor({ coastMs = 850, maxReads = 9, readIntervalMs = 600, clusterMs = CLUSTER_MS } = {}) {
    this.coastMs = coastMs;
    this.maxReads = maxReads;
    this.readIntervalMs = readIntervalMs;
    this.clusterMs = clusterMs;
    this.tracks = [];
    this.nextId = 1;
    this.vehiclesSeen = new Set();
    // Every read within the cluster window, including reads whose track has
    // already coasted out. OCR takes about a second, so by the time a crop comes
    // back the track that produced it is often gone; a live-track-only lookup
    // then loses exactly the second read that would corroborate the first.
    this.recentReads = [];
  }

  update(detections, now) {
    const pending = detections.map((d) => ({ box: d, used: false }));

    for (const track of this.tracks) {
      let best = null;
      let bestIou = 0;
      for (const item of pending) {
        if (item.used) continue;
        const score = iou(track.box, item.box);
        if (score > bestIou) {
          bestIou = score;
          best = item;
        }
      }
      if (best && bestIou >= 0.15) {
        best.used = true;
        track.box = best.box;
        track.lastSeen = now;
        track.hits += 1;
      }
    }

    for (const item of pending) {
      if (item.used) continue;
      this.tracks.push({
        id: this.nextId++,
        box: item.box,
        firstSeen: now,
        lastSeen: now,
        hits: 1,
        reads: [],
        // No previous read, so the first frame of a track is always eligible. In
        // offline mode the clock starts at 0, where a `0` would delay the read.
        lastReadAt: -Infinity,
        published: null,
      });
    }

    this.tracks = this.tracks.filter((t) => now - t.lastSeen <= this.coastMs);
    return this.tracks;
  }

  active() {
    return this.tracks;
  }

  wantsRead(track, now) {
    return (
      track.reads.length < this.maxReads && now - track.lastReadAt >= this.readIntervalMs
    );
  }

  addRead(track, read, now) {
    track.lastReadAt = now;
    if (!read.plate) return null;
    const entry = { ...read, at: now, trackId: track.id, box: { ...track.box } };
    track.reads.push(entry);
    this.vehiclesSeen.add(track.id);
    this.recentReads = this.recentReads.filter((r) => now - r.at <= this.clusterMs);
    this.recentReads.push(entry);

    const own = voteReads(track.reads);
    if (!own) return null;
    if (own.votes >= 2) return { ...own, tracks: [track.id] };

    // The detector splits one vehicle into several track ids when its box jumps
    // or the plate drops out of the gate for a frame, so a plate can produce one
    // read per track id and never satisfy the two-read floor. Pool the reads of a
    // nearby track as the same vehicle's evidence and let the vote decide between
    // their strings.
    const shared = this.corroboratingReads(entry);
    if (!shared) return { ...own, tracks: [track.id] };

    const vote = voteReads(track.reads.concat(shared.reads));
    return vote ? { ...vote, tracks: [track.id, ...shared.tracks] } : { ...own, tracks: [track.id] };
  }

  /**
   * Reads from another track that are recent enough and close enough in the frame
   * to be the same vehicle.
   *
   * One plate read ten times can come out as `NA54KGJ` five times and `WA54KGJ`
   * five times, because the leftmost glyph touches the plate frame. Refusing to
   * pool those leaves two fragments with one read each, and the vehicle prints
   * whichever fragment got there first. Pooled, the weighted vote picks the string
   * the recogniser was most sure of.
   *
   * The guard against pooling two different cars is the string, not the box: reads
   * more than `POOL_EDITS` apart are different plates however close their boxes
   * are, and neighbouring lanes are closer than the box window.
   */
  corroboratingReads(entry, now = entry.at) {
    const reads = [];
    const tracks = [];
    for (const other of this.recentReads) {
      if (other === entry) continue;
      if (other.trackId === entry.trackId) continue;
      if (now - other.at > this.clusterMs) continue;
      if (other.box && entry.box && !samePlateBox(other.box, entry.box)) continue;
      if (editDistance(other.plate, entry.plate) > POOL_EDITS) continue;
      reads.push(other);
      if (!tracks.includes(other.trackId)) tracks.push(other.trackId);
    }
    return reads.length ? { reads, tracks } : null;
  }
}

/** Two boxes close enough, and similar enough in size, to be one plate. */
export function samePlateBox(a, b) {
  const dim = Math.max(a.w, b.w, a.h, b.h);
  if (!dim) return false;
  const dx = a.x + a.w / 2 - (b.x + b.w / 2);
  const dy = a.y + a.h / 2 - (b.y + b.h / 2);
  if (Math.hypot(dx, dy) > 3 * dim) return false;
  const ratio = Math.max(a.w / b.w, b.w / a.w, a.h / b.h, b.h / a.h);
  return ratio <= 2.5;
}

/**
 * Align one read against the reference string, edit-distance style. The result has
 * one entry per reference position: the read's character there, or `""` where the
 * read dropped that position. Extra characters in the read are insertions and have
 * no position to vote in.
 *
 * Filtering reads by length, as the vote used to, throws away a read that lost one
 * character — which is exactly what a small, blurred plate does to the leading
 * state letter. Such a read is evidence about the eight or nine positions it did
 * produce, so a deletion costs it one position rather than its whole vote.
 */
export function alignToReference(read, reference) {
  const n = reference.length;
  const m = read.length;
  const dp = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
  for (let i = 1; i <= n; i++) dp[i][0] = i;
  for (let j = 1; j <= m; j++) dp[0][j] = j;
  for (let i = 1; i <= n; i++) {
    for (let j = 1; j <= m; j++) {
      const diag = dp[i - 1][j - 1] + (reference[i - 1] === read[j - 1] ? 0 : 1);
      dp[i][j] = Math.min(diag, dp[i - 1][j] + 1, dp[i][j - 1] + 1);
    }
  }

  const chars = new Array(n).fill("");
  let i = n;
  let j = m;
  while (i > 0 || j > 0) {
    if (
      i > 0 &&
      j > 0 &&
      dp[i][j] === dp[i - 1][j - 1] + (reference[i - 1] === read[j - 1] ? 0 : 1)
    ) {
      chars[i - 1] = read[j - 1];
      i -= 1;
      j -= 1;
    } else if (i > 0 && dp[i][j] === dp[i - 1][j] + 1) {
      i -= 1; // this read dropped the reference character
    } else {
      j -= 1; // an extra character in the read, with no reference position
    }
  }
  return chars;
}

/**
 * Character-wise weighted vote. Reads are aligned to the heaviest reference read;
 * each position takes the highest total confidence, gaps included in the
 * denominator so a read that dropped a character lowers agreement instead of
 * disappearing from the vote.
 */
export function voteReads(reads) {
  // No length filter: Limpopo plates are seven characters. No grammar check
  // either — every plate on a track came from `analysePlate`, which validated it
  // against the locale in force at the time; re-checking against the module's
  // current default would silently drop reads taken under another locale.
  const usable = reads.filter((r) => r.plate);
  if (!usable.length) return null;

  const totals = new Map();
  for (const r of usable) {
    totals.set(r.plate, (totals.get(r.plate) || 0) + Math.max(1, r.confidence));
  }
  const [reference] = [...totals.entries()].sort((a, b) => b[1] - a[1]);
  // Every read votes at the positions it actually produced. A read of a different
  // length used to be dropped entirely, which is how a dropped state letter cost
  // the read its whole vote rather than one position.
  const aligned = usable.map((r) => ({
    weight: Math.max(1, r.confidence),
    chars: alignToReference(r.plate, reference[0]),
  }));
  // Gaps stay in the denominator: a position no read produced is not agreement.
  const totalWeight = aligned.reduce((sum, a) => sum + a.weight, 0);

  let plate = "";
  let agreementSum = 0;
  for (let i = 0; i < reference[0].length; i++) {
    const weights = new Map();
    for (const { weight, chars } of aligned) {
      const ch = chars[i];
      if (!ch) continue;
      weights.set(ch, (weights.get(ch) || 0) + weight);
    }
    // Ties keep the reference character, so an even split never invents a third
    // symbol and the vote stays deterministic.
    const ranked = [...weights.entries()].sort((a, b) => {
      if (b[1] !== a[1]) return b[1] - a[1];
      if (a[0] === reference[0][i]) return -1;
      if (b[0] === reference[0][i]) return 1;
      return a[0] < b[0] ? -1 : 1;
    });
    plate += ranked[0][0];
    agreementSum += ranked[0][1] / totalWeight;
  }

  const agreement = agreementSum / reference[0].length;
  // Support is still exact string equality: a read that dropped a character votes
  // on the characters it kept, but it is not a second read of the same string, and
  // the two-read floor is not negotiable.
  const support = usable.filter((r) => r.plate === plate);
  const meanConfidence =
    support.reduce((sum, r) => sum + r.confidence, 0) / Math.max(1, support.length);

  // The cheapest substitution count among the reads backing this string is what
  // guards the output, not the recogniser's confidence: zero means a read produced
  // the string unmodified, anything higher is a guess the grammar made for it.
  // `Infinity` when no read backs the mixed string at all.
  const cost = support.reduce((min, r) => Math.min(min, r.cost ?? 0), Infinity);
  const corroborated = support.length >= 2;
  // A repaired string does not become evidence by being repaired twice. Two reads
  // that only agree after the grammar substituted the same character are agreeing
  // on the grammar's guess, which is how a habitual misread such as `KA02HN1826`
  // (repaired from `KAO2HN1826` and `KA024N 1826`) used to reach the gate. One
  // clean read of the string is enough to back a repair, and a clean pair needs
  // nothing else.
  //
  // The exception is a class-forced glyph fix: `EFIODZT` for `EF10DZT` is not the
  // grammar guessing, because a digit slot cannot hold an `I` and UK plates draw
  // `1` and `I` with one stroke. A read that never left the whole string and
  // needed at most `TWIN_BUDGET` of those fixes is evidence; anything trimmed, or
  // substituted more than that, is still the grammar's invention.
  const evidenceOk = support.some(
    (r) => (r.cost ?? 0) === 0 || (!r.trimmed && (r.cost ?? 0) <= TWIN_BUDGET),
  );

  return {
    plate,
    confidence: Math.round(0.62 * meanConfidence + 0.38 * agreement * 100),
    votes: support.length,
    reads: usable.length,
    agreement,
    cost,
    evidenceOk,
    // One frame is never a plate. No recognition, however confident, leaves the
    // gate until a second read of the same string corroborates it.
    stable: corroborated && agreement >= 0.6,
  };
}

/**
 * The publish decision, in one place so the pipeline and the offline benchmark
 * (`eval/bench.mjs`) cannot disagree about when a plate is allowed out. `voted`
 * is off only for the `?vote=off` ablation, which drops the agreement requirement
 * but never the evidence requirement.
 */
export function decide(vote, voted = true) {
  if (!vote) return { publish: false, reason: "no-read" };
  // A string no read produced unmodified is the grammar's output, not the
  // recogniser's: substituting characters until a repair agrees with itself is
  // not corroboration.
  if (!vote.evidenceOk) return { publish: false, reason: "repair-budget" };
  // Single-read publications are the failure mode that put a confidence badge on
  // a plate missing its state letter. Two exact supporters are the floor, even
  // for the `?vote=off` ablation.
  if (vote.votes < 2) return { publish: false, reason: "unconfirmed" };
  if (voted && !vote.stable) return { publish: false, reason: "weak-evidence" };
  return { publish: true, reason: "stable" };
}
