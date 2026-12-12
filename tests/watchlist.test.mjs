import assert from "node:assert/strict";
import test from "node:test";

import { buildWatchlist, matchWatch, parseWatchlist, watchKey } from "../js/watchlist.js";

test("a plate compares as letters and digits in upper case", () => {
  assert.equal(watchKey("bg65 usj"), "BG65USJ");
  assert.equal(watchKey(" BG-65-USJ "), "BG65USJ");
  assert.equal(watchKey(""), "");
  assert.equal(watchKey(null), "");
});

test("a JSON list may hold strings or plate-and-reason objects", () => {
  const list = parseWatchlist(
    JSON.stringify({
      name: "Stolen vehicles",
      plates: ["bg65 usj", { plate: "EF10DZT", reason: "Outstanding fines" }],
    }),
  );
  assert.equal(list.length, 2);
  assert.deepEqual(list[0], { plate: "BG65USJ", reason: "Stolen vehicles", list: "Stolen vehicles" });
  assert.deepEqual(list[1], { plate: "EF10DZT", reason: "Outstanding fines", list: "Stolen vehicles" });
});

test("a plain line list takes the plate before the comma", () => {
  const list = parseWatchlist("# patrol list\nNB54KGJ, wanted\n\n  ef10dzt \n");
  assert.deepEqual(
    list.map((item) => item.plate),
    ["NB54KGJ", "EF10DZT"],
  );
  assert.equal(list[0].reason, "wanted");
  assert.equal(list[1].reason, "");
});

test("a header or a blank entry never becomes an alarm", () => {
  assert.deepEqual(parseWatchlist(""), []);
  assert.deepEqual(parseWatchlist("plate, reason"), []);
  assert.deepEqual(parseWatchlist("{not json"), []);
  assert.deepEqual(parseWatchlist(JSON.stringify({ plates: [42, null, ""] })), []);
});

test("a match is exact after normalisation, never a near miss", () => {
  const list = buildWatchlist(parseWatchlist("BG65USJ, stolen\nNA54KGJ"));
  assert.equal(matchWatch(list, "bg 65 usj").reason, "stolen");
  assert.equal(matchWatch(list, "NA54KGJ").plate, "NA54KGJ");
  // One character out is a different car, so it must not raise an alarm.
  assert.equal(matchWatch(list, "BG65USK"), null);
  assert.equal(matchWatch(list, ""), null);
  assert.equal(matchWatch(buildWatchlist([]), "BG65USJ"), null);
});

test("a plate listed twice keeps the first entry", () => {
  const list = buildWatchlist(parseWatchlist("BG65USJ, first\nBG65USJ, second"));
  assert.equal(list.size, 1);
  assert.equal(list.get("BG65USJ").reason, "first");
});
