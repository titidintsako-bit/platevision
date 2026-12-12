/**
 * Locale-aware plate parsing.
 *
 * A plate format is described as a shape string: one character per plate
 * position, `L` for an allowed letter, `D` for a digit, `C` for the province
 * code. Validation, OCR repair and the synthetic data generator all read the
 * same shape, so the grammar cannot drift between them.
 *
 * South Africa is the primary locale. Vowels are not issued in the letter groups
 * of private plates, which turns a large share of OCR confusions (O/0, I/1) into
 * hard constraints instead of guesses.
 */

import {
  LOCALES,
  DEFAULT_LOCALE,
  SA_CONSONANTS,
  IN_STATE_CODES,
  DIGIT_TO_LETTER,
  LETTER_TO_DIGIT,
} from "./locales.js";

let currentLocale = DEFAULT_LOCALE;

export const setLocale = (id) => {
  if (LOCALES[id]) currentLocale = id;
};
export const getLocaleId = () => currentLocale;
export const getLocale = () => LOCALES[currentLocale];

// Shapes are checked in order; the first that fits defines the format.
const ZA_SHAPES = [
  { format: "suffix", shape: "LLLDDDCC", codes: ["MP", "EC", "NC", "FS", "NW"] },
  { format: "suffix-limpopo", shape: "LLLDDDC", codes: ["L"] },
  { format: "gauteng", shape: "LLDDLLCC", codes: ["GP"] },
  { format: "gauteng-legacy", shape: "LLLDDDCC", codes: ["GP"] },
  { format: "kzn", shape: "LLDDLLCC", codes: ["ZN"] },
  { format: "western-cape", shape: "CLLDDDDDD" }, // variable length, handled below
];

// United Kingdom: two area letters, two age digits, three random letters. Unlike
// India there are no state codes to gate against, and unlike South Africa there
// is no province suffix and vowels are legal.
const UK_SHAPES = [{ format: "current", shape: "LLDDLLL" }];

// India: 2 state letters, 1-2 RTO digits, 1-3 series letters, 4 digits.
const IN_SHAPES = (() => {
  const shapes = [];
  for (const rto of [1, 2]) {
    for (const series of [1, 2, 3]) {
      shapes.push({ format: "standard", shape: "LL" + "D".repeat(rto) + "L".repeat(series) + "DDDD" });
    }
  }
  return shapes;
})();

// The twin tables live in the locale pack so the renderer, the repair step and
// the tests cannot disagree about which glyphs stand in for which. Only true
// visual twins are listed there: an earlier local table mapped 0 to Q, 4 to H
// and 9 to G, which is how a garbage read became a confident, invented plate.
const isDigit = (c) => c >= "0" && c <= "9";
const isLetter = (c) => c >= "A" && c <= "Z";
const isConsonant = (c) => SA_CONSONANTS.includes(c);

/** Western Cape uses a town prefix of 1-3 letters followed by 1-6 digits. */
function matchWesternCape(text) {
  const m = /^(C[A-Z]{1,3})(\d{1,6})$/.exec(text);
  if (!m) return null;
  if (![...m[1]].every((c) => c === "C" || isConsonant(c))) return null;
  return { text, format: "western-cape" };
}

/** India: a real state code, one or two RTO digits, series letters, four digits. */
function matchIndia(text) {
  const m = /^([A-Z]{2})([0-9]{1,2})([A-Z]{1,3})([0-9]{4})$/.exec(text);
  if (!m || !IN_STATE_CODES.has(m[1])) return null;
  return { text, format: "standard" };
}

function matchShapes(text, shapes, locale) {
  for (const { format, shape, codes } of shapes) {
    if (shape.length !== text.length) continue;
    let ok = true;
    for (let i = 0; i < shape.length && ok; i++) {
      const c = text[i];
      if (shape[i] === "L") ok = locale.vowelsIllegal ? isConsonant(c) : isLetter(c);
      else if (shape[i] === "D") ok = isDigit(c);
      else if (shape[i] === "C") ok = isLetter(c);
    }
    if (!ok) continue;
    if (codes) {
      const code = shape.endsWith("C") && codes.length && codes[0].length === 1
        ? text.slice(-1)
        : text.slice(-2);
      if (!codes.includes(code)) continue;
    }
    return { text, format };
  }
  return null;
}

/**
 * Strict parse: returns { text, format } when the string is a legal plate for the
 * locale, or null. Never guesses — repair is a separate, explicit step.
 */
export function parsePlate(raw, localeId = currentLocale) {
  const text = String(raw || "").toUpperCase().replace(/[^A-Z0-9]/g, "");
  if (!text) return null;
  const locale = LOCALES[localeId] || LOCALES[currentLocale];
  if (locale.id === "uk") return matchShapes(text, UK_SHAPES, locale);
  if (localeId === "za" || locale.id === "za") {
    if (text.length <= 9) {
      const wc = matchWesternCape(text);
      if (wc) return wc;
    }
    return matchShapes(text, ZA_SHAPES, locale);
  }
  const in_ = matchIndia(text);
  if (in_) return in_;
  // The shape fallback covers RTO/series permutations, but it must still obey
  // the state-code gate; otherwise trimming could admit a made-up state.
  const shaped = matchShapes(text, IN_SHAPES, locale);
  return shaped && IN_STATE_CODES.has(shaped.text.slice(0, 2)) ? shaped : null;
}

export const validatePlate = (raw, localeId) => parsePlate(raw, localeId) !== null;
export const isValidPlate = validatePlate;

/** Coerce one character towards the class the shape expects at this position. */
function coerce(char, want, vowelsIllegal) {
  if (want === "D") return isDigit(char) ? char : LETTER_TO_DIGIT[char] ?? null;
  if (want === "L") {
    if (isLetter(char)) {
      // In SA a vowel in a letter slot is a misread; in India vowels are legal.
      return vowelsIllegal && !isConsonant(char) ? null : char;
    }
    return DIGIT_TO_LETTER[char] ?? null;
  }
  if (want === "C") return isLetter(char) ? char : DIGIT_TO_LETTER[char] ?? null;
  return null;
}

/**
 * Repair raw OCR output into the cheapest shape it can satisfy. Trying every
 * shape and keeping the lowest substitution count matters on Indian plates,
 * where several shapes share a length: first-fit can report two substitutions
 * for a string that needs one, mislabeling a recoverable read as invention.
 */
function repair(text, shapes, locale) {
  let best = null;
  for (const { shape, codes } of shapes) {
    if (shape.length !== text.length) continue;
    let out = "";
    let ok = true;
    let cost = 0;
    for (let i = 0; i < shape.length && ok; i++) {
      const c = coerce(text[i], shape[i], locale.vowelsIllegal);
      if (!c) ok = false;
      else {
        if (c !== text[i]) cost += 1;
        out += c;
      }
    }
    if (!ok) continue;
    if (codes && !codes.includes(out.slice(-2))) continue;
    if (locale.vowelsIllegal && ![...out].every((c, i) => shape[i] !== "L" || isConsonant(c))) continue;
    if (!best || cost < best.cost) best = { text: out, format: "repaired", cost };
  }
  return best;
}

/**
 * Analyse raw recogniser output against the grammar.
 *
 * Returns null when the read yields nothing a registrar could have issued,
 * otherwise `{ plate, cost, strict, window, trimmed }`:
 *
 *   cost    how many characters the repair had to substitute. Zero means the
 *           recogniser's own string already was a legal plate.
 *   strict  true only when the raw string, unmodified, parses.
 *   window  `[start, end)` of the raw string the plate was taken from.
 *   trimmed true when the plate was cut out of a longer read rather than read
 *           from the whole string.
 *
 * These are facts about the read, not a publish decision: whether a repaired read
 * is evidence strong enough to publish belongs to `voteReads` in tracker.js, next
 * to the two-read floor it is one half of. `normalizePlate` returns just the
 * string for callers that only want one.
 */
export function analysePlate(raw, localeId = currentLocale) {
  const text = String(raw || "").toUpperCase().replace(/[^A-Z0-9]/g, "");
  if (!text) return null;
  const locale = LOCALES[localeId] || LOCALES[currentLocale];
  const strict = parsePlate(text, localeId);
  if (strict) {
    return { plate: strict.text, cost: 0, strict: true, trimmed: false, window: [0, text.length] };
  }

  if (locale.id === "uk") {
    // One shape and no window search: a UK read is either the whole plate or it
    // is not evidence. Sliding a seven-character window would let a repair fit a
    // plate inside a longer garbage read with no state code to prove it right.
    const fixed = repair(text, UK_SHAPES, locale);
    if (fixed) {
      return {
        plate: fixed.text,
        cost: fixed.cost,
        strict: false,
        trimmed: false,
        window: [0, text.length],
      };
    }
  } else if ((localeId || locale.id) === "za") {
    const wc = /^C([A-Z]{1,5})(\d{1,6})$/.exec(text);
    // Already consonant-clean by construction of the regex, but only the strict
    // Western Cape shapes (`C[A-Z]{1,3}\d{1,6}`) are formally valid.
    if (wc) return { plate: text, cost: 0, strict: false, trimmed: false, window: [0, text.length] };
    const fixed = repair(text, ZA_SHAPES, locale);
    if (fixed) {
      return {
        plate: fixed.text,
        cost: fixed.cost,
        strict: false,
        trimmed: false,
        window: [0, text.length],
      };
    }
  } else {
    // Recognisers routinely prepend or drop a glyph on Indian plates, so slide a
    // window across the read. A clean window always wins over a repaired one, and
    // among repaired windows the one needing the fewest substitutions wins: a
    // 12-character read that merely contains the real plate should return it.
    // Trimming is not manufacturing — a clean window keeps cost 0 — but it is
    // still an inference, so it is recorded as non-strict.
    const lengths = [...new Set(IN_SHAPES.map((s) => s.shape.length))].sort((a, b) => b - a);
    for (const len of lengths) {
      for (let start = 0; start + len <= text.length; start++) {
        const clean = parsePlate(text.slice(start, start + len), locale.id);
        if (clean) {
          return {
            plate: clean.text,
            cost: 0,
            strict: false,
            trimmed: true,
            window: [start, start + len],
          };
        }
      }
    }

    let best = null;
    for (const len of lengths) {
      for (let start = 0; start + len <= text.length; start++) {
        const fixed = repair(text.slice(start, start + len), IN_SHAPES, locale);
        // A repaired Indian plate is only evidence if it starts with a real
        // state code; otherwise the repair has invented a state to fit a lost
        // glyph and must not become a publishable read.
        if (!fixed || !IN_STATE_CODES.has(fixed.text.slice(0, 2))) continue;
        if (!best || fixed.cost < best.cost) {
          best = { ...fixed, window: [start, start + len] };
        }
      }
    }
    if (best) {
      return {
        plate: best.text,
        cost: best.cost,
        strict: false,
        // A repaired Indian read slid a window across the string, so it is an
        // inference about where the plate starts as well as about the glyphs.
        trimmed: true,
        window: best.window,
      };
    }
  }
  return null;
}

/**
 * Clean raw recogniser output and return a plate the locale accepts, or "".
 * Convenience wrapper over `analysePlate`; the pipeline uses the full analysis so
 * it can tell a recognised plate from a repaired one.
 */
export function normalizePlate(raw, localeId = currentLocale) {
  return analysePlate(raw, localeId)?.plate ?? "";
}

