import assert from "node:assert/strict";
import test from "node:test";

import { analysePlate } from "../js/plate.js";
import { PlateTracker, alignToReference, decide, voteReads } from "../js/tracker.js";

/** A recognised read: the plate string plus what the repair cost to reach it. */
const read = (plate, confidence, cost, trimmed = false) => ({
  plate,
  confidence,
  cost,
  trimmed,
});

test("a two-substitution repair never publishes, however confident", () => {
  // Two O-for-0 misreads on an otherwise real plate: recoverable, but only by
  // substituting two characters, so it is evidence of nothing on its own.
  const repaired = analysePlate("KAO2MN182O", "in");
  assert.equal(repaired.plate, "KA02MN1820");
  assert.equal(repaired.cost, 2);

  // `4024N1826` used to repair into `QZ4N1826`. QZ is not an Indian state code,
  // so that string is not a plate at all and never reaches the vote.
  assert.equal(analysePlate("4024N1826", "in"), null);

  // Nine reads agreeing perfectly at 96% still cannot get it out: the gate is on
  // what the recogniser produced, not on how sure it claims to be.
  const vote = voteReads(
    Array.from({ length: 9 }, () => read(repaired.plate, 96, repaired.cost, repaired.trimmed)),
  );
  assert.equal(vote.votes, 9);
  assert.deepEqual(decide(vote), { publish: false, reason: "repair-budget" });

  // `?vote=off` drops the agreement requirement, not the evidence requirement.
  assert.deepEqual(decide(vote, false), { publish: false, reason: "repair-budget" });
});

test("two reads that both needed the same repair never publish", () => {
  // The recogniser's habitual misread of `KA02MN1826`: both frames dropped the
  // M to H, and the grammar substituted O/4 for 0. Agreeing after the same repair
  // is agreeing on the grammar's guess, not on two observations.
  const repaired = analysePlate("KAO2HN1826", "in");
  assert.equal(repaired.plate, "KA02HN1826");
  assert.equal(repaired.cost, 1);

  assert.equal(repaired.trimmed, true);

  const alone = voteReads([read(repaired.plate, 96, 1, repaired.trimmed)]);
  assert.deepEqual(decide(alone), { publish: false, reason: "repair-budget" });

  const pair = voteReads([
    read(repaired.plate, 96, 1, repaired.trimmed),
    read(repaired.plate, 88, 1, repaired.trimmed),
  ]);
  assert.equal(pair.votes, 2);
  assert.deepEqual(decide(pair), { publish: false, reason: "repair-budget" });
});

test("a clean read backs the same string a repair produced", () => {
  const repaired = analysePlate("BCD1O3MP", "za");
  assert.equal(repaired.plate, "BCD103MP");
  assert.equal(repaired.cost, 1);

  // One read produced the string unmodified, so the repair is corroborated by
  // recognition rather than by another substitution.
  const pair = voteReads([
    read(repaired.plate, 96, 1, repaired.trimmed),
    read(repaired.plate, 70, 0, repaired.trimmed),
  ]);
  assert.equal(pair.votes, 2);
  assert.deepEqual(decide(pair), { publish: true, reason: "stable" });
});

test("a read that lost a character still votes on the positions it kept", () => {
  // The leading K is gone, as a blurred plate does to the state prefix. The old
  // vote dropped every read of a different length, so this read was not evidence
  // at all; now it aligns with one gap and votes on the other nine positions.
  assert.deepEqual(alignToReference("A02MN1826", "KA02MN1826"), [
    "",
    "A",
    "0",
    "2",
    "M",
    "N",
    "1",
    "8",
    "2",
    "6",
  ]);
});

test("a shortened read is evidence about positions, not a second supporter", () => {
  // Two frames of the same plate, one missing the leading K. It strengthens the
  // characters it kept and lowers agreement, but it is not a second read of the
  // same string, so the two-read floor still refuses the plate.
  const vote = voteReads([read("KA02MN1826", 96, 0), read("A02MN1826", 96, 0)]);
  assert.equal(vote.plate, "KA02MN1826");
  assert.equal(vote.votes, 1);
  assert.ok(vote.agreement < 1);
  assert.deepEqual(decide(vote), { publish: false, reason: "unconfirmed" });
});

test("an even split at a position keeps the reference character", () => {
  const vote = voteReads([read("KA02MN1826", 90, 0), read("KA02MM1826", 90, 0)]);
  assert.equal(vote.plate, "KA02MN1826");
  assert.equal(vote.votes, 1);
});

test("a single read never publishes, however confident", () => {
  const recognised = analysePlate("KA02MN1826", "in");
  assert.equal(recognised.cost, 0);

  // A perfect, uncorrected string on one frame is still only a candidate. The
  // `?vote=off` ablation drops the agreement rule, not the second read.
  const alone = voteReads([read(recognised.plate, 99, 0)]);
  assert.deepEqual(decide(alone), { publish: false, reason: "unconfirmed" });
  assert.deepEqual(decide(alone, false), { publish: false, reason: "unconfirmed" });

  const pair = voteReads([
    read(recognised.plate, 96, 0),
    read(recognised.plate, 70, 0),
  ]);
  assert.deepEqual(decide(pair), { publish: true, reason: "stable" });
});

/** A live track as the app's tracker holds it, with a plate-sized box. */
function makeTrack(id, x, y) {
  return { id, box: { x, y, w: 80, h: 24, score: 0.8 }, reads: [], lastReadAt: 0 };
}

test("an agreeing read on a fragment track corroborates the plate", () => {
  // The detector splits one vehicle across track ids when its box jumps, which
  // used to leave every fragment holding a single read and nothing publishable.
  const tracker = new PlateTracker({ clusterMs: 2500 });
  const a = makeTrack(1, 500, 300);
  const b = makeTrack(2, 530, 305);
  tracker.tracks = [a, b];

  const first = tracker.addRead(a, read("KA02MN1826", 88, 0), 1000);
  assert.equal(first.votes, 1);
  assert.deepEqual(decide(first), { publish: false, reason: "unconfirmed" });

  const second = tracker.addRead(b, read("KA02MN1826", 84, 0), 1900);
  assert.equal(second.votes, 2);
  assert.deepEqual(decide(second), { publish: true, reason: "stable" });
  assert.deepEqual(second.tracks, [2, 1]);
});

test("a corroborating read survives its track coasting out", () => {
  // OCR takes about a second, so a crop can come back after its track was dropped
  // from the active list. The read still has to count as evidence.
  const tracker = new PlateTracker({ clusterMs: 2500 });
  const a = makeTrack(1, 500, 300);
  tracker.tracks = [a];
  tracker.addRead(a, read("KA02MN1826", 88, 0), 1000);

  tracker.tracks = [];
  const b = makeTrack(2, 540, 305);
  tracker.tracks = [b];
  const vote = tracker.addRead(b, read("KA02MN1826", 84, 0), 1600);
  assert.equal(vote.votes, 2);
  assert.deepEqual(vote.tracks, [2, 1]);
  assert.deepEqual(decide(vote), { publish: true, reason: "stable" });
});

test("the same string far apart in the frame is not the same vehicle", () => {
  const tracker = new PlateTracker({ clusterMs: 2500 });
  const near = makeTrack(1, 500, 300);
  const far = makeTrack(2, 900, 300);
  tracker.tracks = [near, far];

  tracker.addRead(near, read("KA02MN1826", 88, 0), 1000);
  // 800 px away with a plate-sized box: a second plate in the scene, not evidence.
  assert.equal(tracker.addRead(far, read("KA02MN1826", 88, 0), 1400).votes, 1);
});

test("a stale agreeing read on another track does not corroborate", () => {
  const tracker = new PlateTracker({ clusterMs: 2500 });
  const a = makeTrack(1, 500, 300);
  const b = makeTrack(2, 520, 305);
  tracker.tracks = [a, b];

  tracker.addRead(a, read("KA02MN1826", 88, 0), 1000);
  // 2.6 s apart is beyond the cluster window: a different pass of the gate.
  const vote = tracker.addRead(b, read("KA02MN1826", 88, 0), 3600);
  assert.equal(vote.votes, 1);
  assert.deepEqual(decide(vote), { publish: false, reason: "unconfirmed" });
});

test("nearby fragments reading different plates never corroborate", () => {
  const tracker = new PlateTracker({ clusterMs: 2500 });
  const a = makeTrack(1, 500, 300);
  const b = makeTrack(2, 520, 305);
  tracker.tracks = [a, b];

  tracker.addRead(a, read("KA02MN1826", 88, 0), 1000);
  const vote = tracker.addRead(b, read("KA02MM9094", 88, 0), 1500);
  assert.equal(vote.votes, 1);
  assert.deepEqual(decide(vote), { publish: false, reason: "unconfirmed" });
});

test("two reads of different plates never corroborate a mix", () => {
  const vote = voteReads([
    read("KA02MN1826", 96, 0),
    read("KA02MM9094", 96, 0),
  ]);
  assert.equal(vote.votes, 1);
  assert.deepEqual(decide(vote), { publish: false, reason: "unconfirmed" });
});

test("a lost state letter cannot become a grammar-valid plate", () => {
  // `KAO2KN1826` with O for 0 used to be trimmed to `AO2KN1826`: a zero-cost,
  // grammar-shaped string that is not a real plate and published on one read.
  // `AO` is not an Indian state code, so the window is no longer eligible and the
  // full string is repaired instead, keeping the leading K.
  const read1 = analysePlate("KAO2KN1826", "in");
  assert.equal(read1.plate, "KA02KN1826");
  assert.equal(read1.cost, 1);

  assert.equal(analysePlate("AO2KN1826", "in"), null);
  assert.equal(analysePlate("A02MN1826", "in"), null);

  // A trimmed plate still needs a second, agreeing read before it can publish.
  const windowed = analysePlate("SXKA02MN1826", "in");
  assert.equal(windowed.plate, "KA02MN1826");
  assert.deepEqual(
    decide(voteReads([read(windowed.plate, 92, windowed.cost)])),
    { publish: false, reason: "unconfirmed" },
  );
  assert.deepEqual(
    decide(
      voteReads([
        read(windowed.plate, 92, windowed.cost),
        read(windowed.plate, 84, windowed.cost),
      ]),
    ),
    { publish: true, reason: "stable" },
  );
});

test("two cars in neighbouring lanes never pool their reads", () => {
  // Measured on gate-d: in a queue the next car's plate box sits 2.4 plate widths
  // away, which is inside the 3-width box window. Only the string keeps two cars
  // apart, so a different plate must not pool however close the boxes are.
  const tracker = new PlateTracker({ clusterMs: 2500 });
  const a = makeTrack(1, 500, 300);
  const b = makeTrack(2, 500 + 80 * 2.4, 300);
  tracker.tracks = [a, b];

  tracker.addRead(a, read("KA02MN1826", 90, 0), 1000);
  const vote = tracker.addRead(b, read("KA02MM9094", 90, 0), 1400);
  assert.deepEqual(vote.tracks, [2]);
  assert.deepEqual(decide(vote), { publish: false, reason: "unconfirmed" });
});

test("one car read two ways still pools into one vote", () => {
  // The same plate twice: the leftmost glyph touches the plate frame, so one read
  // starts with N and the other with W. Pooled, the vote keeps the one the
  // recogniser was more sure of; without pooling the car prints whichever
  // fragment published first.
  const tracker = new PlateTracker({ clusterMs: 2500 });
  const a = makeTrack(1, 500, 300);
  const b = makeTrack(2, 516, 303);
  tracker.tracks = [a, b];

  tracker.addRead(a, read("NA54KGJ", 96, 1), 1000);
  const vote = tracker.addRead(b, read("WA54KGJ", 79, 1), 1600);
  assert.deepEqual(vote.tracks, [2, 1]);
  assert.equal(vote.plate, "NA54KGJ");
  // Pooling is not corroboration: one read of the winning string is still one read.
  assert.deepEqual(decide(vote), { publish: false, reason: "unconfirmed" });
});
