/**
 * Deterministic benchmark of the decision layer.
 *
 * `eval/sweep.py` drives the shipped app in a browser: ~34 s per pass, and its
 * arms differ by one or two reads, which is inside the timing noise. This bench
 * replays frozen crop lists instead — the recogniser output of recorded passes
 * (`eval/fixtures/reads-*.json`) through the shipped grammar, repair and publish
 * rule, with no browser, no video and no wall clock. A grammar or vote change
 * therefore shows up as a delta in well under a second.
 *
 * The frozen records are recogniser *output*, not pixels: re-running the
 * recogniser over re-cut crops would reintroduce the stage this bench
 * deliberately holds constant, and would answer a different question. Re-freeze
 * with `python3 eval/freeze.py` after changing the detector, the crop
 * preprocessing or the recogniser.
 *
 *   node eval/bench.mjs           # table + eval/results/bench.json
 *   node eval/bench.mjs --quiet   # one line
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.dirname(HERE);
const FIXTURE_DIR = path.join(HERE, "fixtures");
const OUT = path.join(HERE, "results", "bench.json");
const QUIET = process.argv.includes("--quiet");

/**
 * The app's modules are ES modules, but the package has no `"type": "module"`, so
 * Node treats a bare .js import as CommonJS. Stage .mjs copies of the modules
 * under test and import those. Only the three modules the bench exercises are
 * copied, and they are copied at run time, so the bench always runs the current
 * shipped source rather than a drifting duplicate of its logic.
 */
function stage() {
  const dir = path.join(HERE, ".bench");
  fs.mkdirSync(dir, { recursive: true });
  for (const name of ["locales", "plate", "tracker"]) {
    const source = fs
      .readFileSync(path.join(ROOT, "js", `${name}.js`), "utf8")
      .replace(/from "\.\/([a-z-]+)\.js"/g, 'from "./$1.mjs"');
    fs.writeFileSync(path.join(dir, `${name}.mjs`), source);
  }
  return dir;
}

const stageDir = stage();
const { analysePlate, setLocale } = await import(
  pathToFileURL(path.join(stageDir, "plate.mjs")).href
);
const { CLUSTER_MS, POOL_EDITS, decide, editDistance, samePlateBox, voteReads } = await import(
  pathToFileURL(path.join(stageDir, "tracker.mjs")).href
);

const files = fs.existsSync(FIXTURE_DIR)
  ? fs
      .readdirSync(FIXTURE_DIR)
      .filter((name) => /^reads-.*\.json$/.test(name))
      .sort()
  : [];
if (!files.length) {
  console.error(
    `no fixtures in ${path.relative(ROOT, FIXTURE_DIR)} — record one with: python3 eval/freeze.py`,
  );
  process.exit(2);
}

/** Replay one frozen crop list in capture order, one track at a time. */
function replay(fixture) {
  // The app calls setLocale() from the clip's own labels before it reads
  // anything; replay has to do the same or it would validate Indian reads
  // against the South African grammar and silently drop every one of them.
  setLocale(fixture.locale);

  const expected = new Set(fixture.labels.map((plate) => plate.toUpperCase()));
  const tracks = new Map();
  const stats = {
    crops: 0,
    withText: 0,
    plateReads: 0,
    strictReads: 0,
    repairedReads: 0,
    costHistogram: {},
    refusals: {},
    publications: [],
  };

  for (const crop of fixture.crops) {
    stats.crops += 1;
    if (crop.raw) stats.withText += 1;

    const read = analysePlate(crop.raw, fixture.locale);
    if (!read) continue;
    stats.plateReads += 1;
    if (read.strict) stats.strictReads += 1;
    if (read.cost > 0) stats.repairedReads += 1;
    stats.costHistogram[read.cost] = (stats.costHistogram[read.cost] || 0) + 1;

    // The app keys publications by track; the clip id keeps two frozen arms of
    // the same clip from sharing a track id.
    const key = `${fixture.clip}#${crop.track}`;
    let track = tracks.get(key);
    if (!track) {
      track = { key, reads: [], published: null };
      tracks.set(key, track);
    }
    track.reads.push({
      plate: read.plate,
      cost: read.cost,
      // The app ships whether the plate was cut from a longer read; replay needs
      // it too, or a trimmed read would look like evidence here and not there.
      trimmed: read.trimmed,
      confidence: crop.confidence,
      at: crop.at,
      box: crop.box,
    });

    // The detector splits one vehicle across track ids, so the app counts an
    // agreeing read on a nearby track as the same vehicle's evidence. Replay has
    // to do the same or it would report a stricter rule than the one shipped.
    // Fixtures recorded before crops carried a box fall back to the time window.
    const shared = [];
    for (const other of tracks.values()) {
      if (other === track) continue;
      for (const r of other.reads) {
        if (crop.at - r.at > CLUSTER_MS) continue;
        if (editDistance(r.plate, read.plate) > POOL_EDITS) continue;
        if (crop.box && r.box && !samePlateBox(crop.box, r.box)) continue;
        shared.push(r);
      }
    }

    const vote = voteReads(track.reads.concat(shared));
    if (!vote) continue;
    const outcome = decide(vote);
    if (outcome.publish && !track.published) {
      track.published = vote;
      stats.publications.push({
        track: crop.track,
        plate: vote.plate,
        cost: vote.cost,
        votes: vote.votes,
        confidence: vote.confidence,
        correct: expected.has(vote.plate),
      });
    } else if (!outcome.publish) {
      stats.refusals[outcome.reason] = (stats.refusals[outcome.reason] || 0) + 1;
    }
  }

  const correct = stats.publications.filter((entry) => entry.correct).length;
  const costs = Object.keys(stats.costHistogram).map(Number);
  return {
    clip: fixture.clip,
    query: fixture.captured?.query || "",
    ...stats,
    correct,
    wrong: stats.publications.length - correct,
    precision: stats.publications.length
      ? Number((correct / stats.publications.length).toFixed(3))
      : null,
    textYield: stats.crops ? Number((stats.withText / stats.crops).toFixed(3)) : null,
    // Grammar-valid reads split three ways: the raw string was legal, it was
    // trimmed to a legal window at no cost, or characters were substituted.
    windowReads: stats.plateReads - stats.strictReads - stats.repairedReads,
    maxCost: costs.length ? Math.max(...costs) : 0,
  };
}

function runAll() {
  return files.map((name) => {
    const fixture = JSON.parse(fs.readFileSync(path.join(FIXTURE_DIR, name), "utf8"));
    return { file: name, ...replay(fixture) };
  });
}

/** Sum the per-arm rows; precision is recomputed, never averaged. */
function aggregate(rows) {
  const sum = (key) => rows.reduce((total, row) => total + row[key], 0);
  const merge = (key) =>
    rows.reduce((out, row) => {
      for (const [name, count] of Object.entries(row[key])) {
        out[name] = (out[name] || 0) + count;
      }
      return out;
    }, {});
  const publications = rows.flatMap((row) =>
    row.publications.map((entry) => ({ clip: row.clip, query: row.query, ...entry })),
  );
  const correct = publications.filter((entry) => entry.correct).length;
  const crops = sum("crops");
  const withText = sum("withText");
  return {
    fixtures: rows,
    crops,
    withText,
    textYield: crops ? Number((withText / crops).toFixed(3)) : null,
    plateReads: sum("plateReads"),
    strictReads: sum("strictReads"),
    repairedReads: sum("repairedReads"),
    maxCost: rows.reduce((max, row) => Math.max(max, row.maxCost), 0),
    costHistogram: merge("costHistogram"),
    refusals: merge("refusals"),
    publications,
    correct,
    wrong: publications.length - correct,
    precision: publications.length ? Number((correct / publications.length).toFixed(3)) : null,
  };
}

const first = aggregate(runAll());
// Determinism is the whole point of the bench, so prove it rather than assume it.
const second = aggregate(runAll());
const deterministic = JSON.stringify(first) === JSON.stringify(second);

const result = { ...first, deterministic };
fs.mkdirSync(path.dirname(OUT), { recursive: true });
fs.writeFileSync(OUT, JSON.stringify(result, null, 2));

const pct = (value) => (value == null ? "—" : `${Math.round(value * 100)}%`);
const refusals = Object.entries(result.refusals)
  .sort((a, b) => b[1] - a[1])
  .map(([reason, count]) => `${count} ${reason}`)
  .join(" · ");

if (QUIET) {
  console.log(
    `${result.fixtures.length} arm(s) · ${result.crops} crops · ${result.plateReads} plate ` +
      `reads · ${result.publications.length} published · ${result.correct} correct · ` +
      `deterministic=${deterministic}`,
  );
} else {
  console.log("frozen arms");
  for (const row of result.fixtures) {
    console.log(
      `  ${row.clip} [${row.query}]  ${row.crops} crops · ${row.plateReads} plate reads · ` +
        `${row.publications.length} published · ${row.correct} correct`,
    );
  }
  const rows = [
    ["frozen arms", result.fixtures.length],
    ["crops (recogniser calls)", result.crops],
    ["text yield", pct(result.textYield)],
    [
      "grammar reads",
      `${result.plateReads} (${result.strictReads} strict, ` +
        `${result.plateReads - result.strictReads - result.repairedReads} windowed, ` +
        `${result.repairedReads} repaired)`,
    ],
    ["repair cost", `max ${result.maxCost} substitutions`],
    ["published", result.publications.length],
    ["correct", `${result.correct} (precision ${pct(result.precision)})`],
    ["wrong", result.wrong],
    ["refused", refusals || "—"],
    ["deterministic", deterministic ? "yes" : "NO"],
  ];
  const width = Math.max(...rows.map(([label]) => label.length));
  console.log("");
  for (const [label, value] of rows) console.log(`${label.padEnd(width)}  ${value}`);
  if (result.publications.length) {
    console.log("\npublished plates");
    for (const entry of result.publications) {
      const mark = entry.correct ? "ok   " : "WRONG";
      console.log(
        `  ${mark} ${entry.plate}  track ${entry.track}  cost ${entry.cost}  ` +
          `${entry.votes} vote(s)  ${entry.confidence}%  [${entry.clip}]`,
      );
    }
  }
  console.log(`\nwrote ${path.relative(ROOT, OUT)}`);
}

if (!deterministic) process.exitCode = 1;
