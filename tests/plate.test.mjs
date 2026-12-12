import assert from "node:assert/strict";
import test from "node:test";

import { normalizePlate, validatePlate, setLocale } from "../js/plate.js";

test("accepts the ordinary SA suffix formats", () => {
  for (const plate of ["BCD123MP", "BBC123NC", "KSM068L", "PDJ555FS", "NXM123NW"]) {
    assert.equal(normalizePlate(plate, "za"), plate, plate);
    assert.ok(validatePlate(plate, "za"), plate);
  }
});

test("accepts Gauteng, KZN and Western Cape formats", () => {
  for (const plate of ["GR00VYGP", "BL00MYZN", "SJF067GP", "CA123456", "CAA12345"]) {
    assert.equal(normalizePlate(plate, "za"), plate, plate);
  }
});

test("repairs a digit read in a letter slot", () => {
  // 0 in a letter slot cannot be a letter (vowels are not issued), so it is a misread.
  assert.equal(normalizePlate("BCD1O3MP", "za"), "BCD103MP");
  // O and I in digit slots are the classic OCR confusions.
  assert.equal(normalizePlate("GR0OVYGP", "za"), "GR00VYGP");
});

test("rejects vowels in SA letter slots", () => {
  // A genuine vowel in a letter slot is not a legal SA private plate.
  assert.equal(validatePlate("ABC123MP", "za"), false);
});

test("rejects strings that are too short to be plates", () => {
  assert.equal(normalizePlate("AB12", "za"), "");
  assert.equal(normalizePlate("", "za"), "");
});

test("keeps the Indian grammar alive for the legacy clip", () => {
  for (const plate of ["KA02MN1826", "MH12AB1234", "TN09C1234"]) {
    assert.equal(normalizePlate(plate, "in"), plate, plate);
  }
  // A South African plate is not an Indian plate.
  assert.equal(validatePlate("BCD123MP", "in"), false);
});

test("recovers an Indian plate from a noisy, offset read", () => {
  // Recognisers drop or invent the leading glyph and read O for 0 often enough
  // that the India path has to search a window instead of demanding a clean read.
  assert.equal(normalizePlate("KA 02 MN 1826", "in"), "KA02MN1826");
  assert.equal(normalizePlate("KA02MN1826-", "in"), "KA02MN1826");
  // A read that already contains the plate must resolve to it, not to a repaired
  // longer window that merely also fits a legal shape.
  assert.equal(normalizePlate("SXKA02MN1826", "in"), "KA02MN1826");
  // Vowels are legal in Indian series letters, so a state code like KA or MH is
  // never repaired away — unlike the SA path, where vowels signal a misread.
  assert.equal(normalizePlate("MH12AB1234", "in"), "MH12AB1234");
  assert.ok(validatePlate(normalizePlate("KAO2KN1826", "in"), "in"));
});

test("accepts the UK current format", () => {
  // Two area letters, two age digits, three random letters — vowels legal.
  for (const plate of ["GX15OGJ", "BG65USJ", "NA54KGJ", "AF65JKV", "AB12XYZ"]) {
    assert.equal(normalizePlate(plate, "uk"), plate, plate);
    assert.ok(validatePlate(plate, "uk"), plate);
  }
  // Wrong shape: the UK format is fixed-length and digit positions are fixed.
  assert.equal(validatePlate("GX150GJ", "uk"), false);
  assert.equal(validatePlate("GX156GJ", "uk"), false);
});

test("repairs a UK read's digit/letter confusions", () => {
  // 6 read as G, 5 read as S and 1 read as I are the confusions measured on the
  // UK wide-shot clip; the repair records them as cost rather than accepting them.
  assert.equal(normalizePlate("BG6SUSJ", "uk"), "BG65USJ");
  assert.equal(normalizePlate("NAS4KGJ", "uk"), "NA54KGJ");
  assert.equal(normalizePlate("AFGSJKV", "uk"), "AF65JKV");
  // A clean read stays cost-free, which is what the publish gate requires.
  assert.equal(normalizePlate("BG65USJ", "uk"), "BG65USJ");
  // Nothing plate-shaped survives: no window search to invent a string from junk.
  assert.equal(normalizePlate("IIII", "uk"), "");
});

test("keeps the UK and SA grammars apart", () => {
  assert.equal(validatePlate("BCD123MP", "uk"), false);
  assert.equal(validatePlate("GX15OGJ", "za"), false);
});

test("setLocale switches the default grammar", () => {
  setLocale("in");
  assert.equal(normalizePlate("KA02MN1826"), "KA02MN1826");
  assert.equal(normalizePlate("BCD123MP"), "");
  setLocale("za");
  assert.equal(normalizePlate("BCD123MP"), "BCD123MP");
});
