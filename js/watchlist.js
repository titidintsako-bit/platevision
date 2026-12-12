/**
 * A local watchlist: plate strings the gate must shout about.
 *
 * It holds strings, not reports. The page never fetches a list from anywhere and
 * never sends a read anywhere, so the list and the alarms stay on this machine.
 * Two shapes are accepted:
 *
 *   JSON    {"name": "Stolen vehicles", "plates": ["AB12CD", {"plate": "CD34EF", "reason": "…"}]}
 *   lines   AB12CD, stolen vehicle
 *           # a comment
 *           CD34EF
 */

/** The form the list compares: letters and digits, upper case. */
export function watchKey(value) {
  return String(value ?? "")
    .toUpperCase()
    .replace(/[^A-Z0-9]/g, "");
}

// A spreadsheet export starts with a header row. These words are never a plate,
// so they must not become an entry the log would count.
const HEADERS = new Set(["PLATE", "PLATES", "PLATENUMBER", "NUMBERPLATE", "REG", "REGO", "REGISTRATION"]);

/** One list entry from a plate and an optional reason. */
function entry(plate, reason, list) {
  const key = watchKey(plate);
  if (!key || HEADERS.has(key)) return null;
  // A bare string in a named list inherits the list's name as its reason: the
  // banner has to say something more useful than "on the watchlist".
  return {
    plate: key,
    reason: String(reason || list || "").trim(),
    list: String(list || ""),
  };
}

/**
 * Read a list out of text. A line is `<plate>` or `<plate>, <reason>`. A JSON
 * array may hold strings or `{plate, reason}` objects; an object may also carry
 * a `name` for the whole list. Anything without a letter or digit is skipped, so
 * a header row or a blank line cannot become an alarm.
 */
export function parseWatchlist(text) {
  const body = String(text ?? "").trim();
  if (!body) return [];

  if (body.startsWith("{") || body.startsWith("[")) {
    let data;
    try {
      data = JSON.parse(body);
    } catch {
      return [];
    }
    const list = Array.isArray(data) ? "" : typeof data.name === "string" ? data.name : "";
    const plates = Array.isArray(data) ? data : Array.isArray(data.plates) ? data.plates : [];
    return plates
      .map((item) => {
        if (typeof item === "string") return entry(item, "", list);
        if (!item || typeof item !== "object") return null;
        return entry(item.plate, item.reason || item.note || list, list);
      })
      .filter(Boolean);
  }

  return body
    .split(/\r?\n/)
    .map((line) => line.replace(/#.*$/, "").trim())
    .filter(Boolean)
    .map((line) => {
      // A comma, semicolon or tab ends the plate field; the rest is the reason.
      const [plate, ...rest] = line.split(/[,;\t]/);
      return entry(plate, rest.join(" "), "");
    })
    .filter(Boolean);
}

/** A map from normalised plate to entry, so a match is one lookup. */
export function buildWatchlist(entries) {
  const map = new Map();
  for (const item of entries || []) {
    const key = watchKey(item && item.plate);
    if (key && !map.has(key)) map.set(key, { ...item, plate: key });
  }
  return map;
}

/**
 * The entry for a plate, or null. Exact after normalisation: a one-character
 * near-miss is a different car, so the list never matches on a guess.
 */
export function matchWatch(list, plate) {
  const key = watchKey(plate);
  return key && list && list.has(key) ? list.get(key) : null;
}
