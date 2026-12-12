// Copyright (c) 2026 Archetype contributors.
//
// The sound of a twin (`twin:sound`, sound_api 0, docs/SPEC.md 9a) in JavaScript: each source's freq (Hz),
// level_db (dB SPL at 1 m) and on (> 0.5 = sounding), evaluated once per frame over the twin's states with the port
// expression language and Python's semantics (tools/twin_compat.mjs evalExpr = tools/twin_mcp.py expr_eval).
// No Node API in the core: it runs the same in a browser or QuickJS.
//
//   soundFrame(decl, states)   -> {sources: {id: {freq, level_db, on}}, errors: {id.key: message}}
//
// Under Node, a filter for tools/twin_sound.py's gate:
//   stdin  {decl, frames: [{state: number}]}
//   stdout {frames: [{sources, errors}]}

import { evalExpr } from "./twin_compat.mjs";

const fin = (v) => (Number.isFinite(v) ? v : null);

/** One frame of every source. A failing expression gives null and an error entry (never throws). */
export function soundFrame(decl, states) {
  const sources = {}, errors = {};
  for (const s of decl.sources) {
    const r = {};
    for (const k of ["freq", "level_db", "on"]) {
      try {
        const v = evalExpr(s[k], states);
        r[k] = k === "on" ? v > 0.5 : fin(v);
      } catch (e) {
        r[k] = null;
        errors[`${s.id}.${k}`] = `${e.name}: ${e.message}`;
      }
    }
    sources[s.id] = r;
  }
  return { sources, errors };
}

// ---------------------------------------------------------------- Node filter
const isMain = typeof process !== "undefined" && process.argv && process.argv[1] && import.meta.url.endsWith(process.argv[1].split("/").pop());
if (isMain) {
  let buf = "";
  process.stdin.setEncoding("utf8");
  process.stdin.on("data", (d) => { buf += d; });
  process.stdin.on("end", () => {
    const NONFINITE = { nan: NaN, inf: Infinity, "-inf": -Infinity };
    const req = JSON.parse(buf, (k, v) => (typeof v === "string" && v in NONFINITE ? NONFINITE[v] : v));
    process.stdout.write(JSON.stringify({ frames: (req.frames || []).map((f) => soundFrame(req.decl, f)) }));
  });
}
