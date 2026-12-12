/**
 * Locale packs. A pack owns the plate grammar, the allowed character alphabet, the
 * position-aware confusion maps and the synthetic-template metadata for one region.
 * The detector, tracker and voting logic are locale-agnostic; only the recogniser's
 * post-processing (normalizePlate) and the synthetic data generator read these.
 */

// Shared confusion maps. In a letter slot a digit is misread; in a digit slot a
// letter is misread. Vowels are illegal in SA letter slots, so an O/I read there
// is always a misread and is repaired against the consonant set.
export const DIGIT_TO_LETTER = { 0: "O", 1: "I", 2: "Z", 4: "A", 5: "S", 6: "G", 8: "B" };
export const LETTER_TO_DIGIT = {
  O: "0", Q: "0", D: "0",
  I: "1", L: "1", T: "7",
  Z: "2", S: "5", B: "8", G: "6", A: "4",
};

// Consonants allowed in SA letter slots (vowels are not issued on private plates).
export const SA_CONSONANTS = "BCDFGHJKLMNPQRSTVWXYZ";

// Indian plates begin with a state/union-territory code. Without this check a
// recogniser that loses the leading state letter can still trim/correct its way
// into a grammar-shaped string (`AO2KN1826`), which is how a wrong plate gets
// published with high confidence. Old (OR) and current (OD) Odisha codes and the
// BH Bharat series are both listed.
export const IN_STATE_CODES = new Set([
  "AN", "AP", "AR", "AS", "BH", "BR", "CG", "CH", "DD", "DL", "DN", "GA",
  "GJ", "HP", "HR", "JH", "JK", "KA", "KL", "LA", "LD", "MH", "ML", "MN",
  "MP", "MZ", "NL", "OD", "OR", "PB", "PY", "RJ", "SK", "TN", "TR", "TS",
  "UK", "UP", "WB",
]);

export const SA = {
  id: "za",
  name: "South Africa",
  // Province codes that may appear as a suffix on ordinary plates.
  provinceCodes: ["GP", "ZN", "MP", "EC", "NC", "FS", "NW", "L", "WP"],
  // Broad accept regex used as a gate in the pipeline (4-9 alphanumerics).
  broadRe: /^[A-Z0-9]{4,9}$/,
  // Strict validators per format family.
  formats: [
    { name: "suffix-3L3D", re: /^[A-Z]{3}\d{3}(MP|EC|NC|FS|NW|L)$/ },
    { name: "gauteng-modern", re: /^[A-Z]{2}\d{2}[A-Z]{2}GP$/ },
    { name: "gauteng-legacy", re: /^[A-Z]{3}\d{3}GP$/ },
    { name: "kzn-modern", re: /^[A-Z]{2}\d{2}[A-Z]{2}ZN$/ },
    { name: "kzn-legacy", re: /^N[A-Z]{0,2}\d{3,6}(ZN)?$/ },
    { name: "western-cape", re: /^C[A-Z]{1,3}\d{1,6}$/ },
    { name: "personalised", re: /^[A-Z0-9]{1,7}(GP|ZN|WP|MP|EC|NC|FS|NW|L)$/ },
  ],
  // Synthetic-template metadata for the data generator.
  template: {
    width: 520, height: 113, charHeight: 75,
    font: "GE (SANS 1116, proprietary; substitute documented)",
    bg: "white", fg: "black", provinceLogo: true,
  },
  // Vowels are illegal in letter slots on private plates.
  vowelsIllegal: true,
};

export const IN = {
  id: "in",
  name: "India",
  provinceCodes: [],
  broadRe: /^[A-Z0-9]{4,10}$/,
  formats: [
    { name: "standard", re: /^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{4}$/ },
  ],
  template: { width: 280, height: 70, charHeight: 46, font: "standard", bg: "white", fg: "black" },
  vowelsIllegal: false,
};

export const UK = {
  id: "uk",
  name: "United Kingdom",
  // No province suffix: the area code is part of the prefix.
  provinceCodes: [],
  broadRe: /^[A-Z0-9]{5,8}$/,
  // Current format (2001 onwards): two area letters, two age digits, three random letters.
  formats: [{ name: "current", re: /^[A-Z]{2}\d{2}[A-Z]{3}$/ }],
  template: {
    width: 520, height: 111, charHeight: 79,
    font: "Charles Wright (proprietary; substitute documented)",
    bg: "white", fg: "black",
  },
  // Vowels are issued in UK letter groups, so an O or I is not automatically a
  // misread here — unlike South Africa, where that assumption is what makes the
  // repair safe.
  vowelsIllegal: false,
};

export const LOCALES = { za: SA, in: IN, uk: UK };
export const DEFAULT_LOCALE = "za";
