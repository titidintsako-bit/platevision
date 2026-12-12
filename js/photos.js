/**
 * Wanted photos on this machine.
 *
 * A hit photo is written to IndexedDB, so it is still there after a reload or a
 * restart. Nothing is uploaded: the database belongs to this page on this
 * computer, and a photo leaves it only when the operator saves it to disk.
 */

const DB_NAME = "platevision";
const STORE = "wanted";
// A long shift must not fill the disk. The oldest photo goes first.
const LIMIT = 40;

function openDb() {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === "undefined") {
      reject(new Error("no indexeddb"));
      return;
    }
    const request = indexedDB.open(DB_NAME, 1);
    request.onupgradeneeded = () => {
      if (!request.result.objectStoreNames.contains(STORE)) {
        request.result.createObjectStore(STORE);
      }
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

/** Run one request in its own transaction and resolve with its result. */
function run(db, mode, task) {
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE, mode);
    const request = task(tx.objectStore(STORE));
    let result;
    if (request) request.onsuccess = () => { result = request.result; };
    tx.oncomplete = () => resolve(result);
    tx.onerror = () => reject(tx.error);
    tx.onabort = () => reject(tx.error);
  });
}

/** The key sorts by time: a 13-digit stamp first, then the plate. */
function shotKey(shot) {
  return `${String(shot.at).padStart(13, "0")}-${shot.plate}`;
}

/** Add one photo and drop the oldest beyond LIMIT. */
export async function saveShot(shot) {
  const db = await openDb();
  try {
    await run(db, "readwrite", (store) => store.put(shot, shotKey(shot)));
    const keys = await run(db, "readonly", (store) => store.getAllKeys());
    const extra = keys.length - LIMIT;
    if (extra > 0) {
      await run(db, "readwrite", (store) => {
        for (const key of keys.slice(0, extra)) store.delete(key);
      });
    }
  } finally {
    db.close();
  }
}

/** Every saved photo, newest first. */
export async function listShots() {
  const db = await openDb();
  try {
    const shots = await run(db, "readonly", (store) => store.getAll());
    return (shots || []).sort((a, b) => b.at - a.at);
  } finally {
    db.close();
  }
}
