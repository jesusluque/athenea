// Copyright (c) 2026 Archetype contributors.
//
// Twin runtime, JavaScript side: runs the `twin:script:js` a digital twin carries inside its USD.
//
// The contract is the one of twin_runtime.py (twin:api 1):
//     init() -> state      step(state, controls, t, dt) -> state      effects(state, controls, t) -> values
// The core (validate, load, run) uses no Node API: it runs the same in QuickJS or a browser.
// Under Node this file is a filter: a request as JSON on stdin
//     {js, controls: [{id, kind, default}], states: [id], effects: [name], keys: {id: [[t, v]]}, frames, fps, substeps}
// and the timeline {T, C, X, E} as JSON on stdout; twin_runtime.py writes the USD from it.
//     node twin_runtime.mjs < request.json > timeline.json
//     node twin_runtime.mjs --usda twin.usda        (prints the script found in a .usda, checked)

// ---------------------------------------------------------------- the twin API (v1)
const fin = (v) => (Number.isFinite(v) ? v : 0);
export const API = Object.freeze({
  min: Math.min, max: Math.max, abs: Math.abs,
  pow: (a, b) => { const r = Math.pow(+a, +b); return Number.isFinite(r) ? r : NaN; },
  exp: (x) => Math.exp(Math.min(x, 700)), log: (x) => Math.log(Math.max(x, 1e-300)),
  sqrt: (x) => Math.sqrt(Math.max(x, 0)), sin: Math.sin, cos: Math.cos, tanh: Math.tanh,
  asin: (x) => Math.asin(Math.min(Math.max(x, -1), 1)), acos: (x) => Math.acos(Math.min(Math.max(x, -1), 1)),
  atan: Math.atan, floor: Math.floor,
  clamp: (x, a, b) => Math.min(Math.max(x, a), b), lerp: (a, b, u) => a + (b - a) * u,
  smoothstep: (a, b, x) => {
    if (b === a) { return x >= a ? 1 : 0; }
    const u = Math.min(Math.max((x - a) / (b - a), 0), 1);
    return u * u * (3 - 2 * u);
  },
  hstep: (x) => (x > 0 ? 1 : 0), num: (v) => fin(Number(v)),
  pi: Math.PI, nan: NaN, inf: Infinity,
});

// ---------------------------------------------------------------- the whitelist
const WORDS = new Set(["function", "return", "const", "let", "if", "else", "for", "while", "break", "continue",
  "true", "false", "null"]);
const BAD_STRINGS = ["constructor", "prototype", "__"];
const TOKEN = /\s+|\/\/[^\n]*|\/\*[\s\S]*?\*\/|(\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)|("(?:[^"\\\n]|\\["\\])*"|'(?:[^'\\\n]|\\['\\])*')|([A-Za-z_$][A-Za-z0-9_$]*)|(===|!==|==|!=|<=|>=|&&|\|\||\+=|-=|\*=|\/=|[-+*\/%<>=!?:;,(){}\[\]])/y;

/** Throws unless `src` uses only numbers, plain strings, the allowed words, the API and its own names. */
export function validate(src) {
  const tokens = [];
  TOKEN.lastIndex = 0;
  let at = 0;
  while (at < src.length) {
    TOKEN.lastIndex = at;
    const m = TOKEN.exec(src);
    if (m === null) {
      const line = src.slice(0, at).split("\n").length;
      throw new Error(`character ${JSON.stringify(src[at])} is not allowed (line ${line})`);
    }
    at = TOKEN.lastIndex;
    if (m[1] !== undefined) { tokens.push(["n", m[1]]); }
    else if (m[2] !== undefined) { tokens.push(["s", m[2]]); }
    else if (m[3] !== undefined) { tokens.push(["i", m[3]]); }
    else if (m[4] !== undefined) { tokens.push(["p", m[4]]); }
  }
  // the names the script declares itself: functions, their parameters, const/let
  const own = new Set();
  for (let k = 0; k < tokens.length; k++) {
    const [kind, text] = tokens[k];
    if (kind !== "i") { continue; }
    if ((text === "const" || text === "let") && tokens[k + 1] && tokens[k + 1][0] === "i") { own.add(tokens[k + 1][1]); }
    if (text === "function" && tokens[k + 1] && tokens[k + 1][0] === "i") {
      own.add(tokens[k + 1][1]);
      for (let j = k + 3; j < tokens.length && tokens[j][1] !== ")"; j++) {
        if (tokens[j][0] === "i") { own.add(tokens[j][1]); }
      }
    }
  }
  for (let k = 0; k < tokens.length; k++) {
    const [kind, text] = tokens[k];
    if (kind === "i") {
      if (text.includes("__") || text.includes("$")) { throw new Error(`name ${text} is not allowed`); }
      if (WORDS.has(text)) { continue; }
      if (own.has(text) && !(text in API) && !WORDS.has(text)) { continue; }
      if (text in API && !own.has(text)) { continue; }
      throw new Error(`name ${text} is not allowed (not declared by the script, not in the twin API)`);
    }
    if (kind === "s") {
      for (const bad of BAD_STRINGS) {
        if (text.includes(bad)) { throw new Error(`string ${text} is not allowed`); }
      }
      const before = tokens[k - 1] ? tokens[k - 1][1] : "";
      const after = tokens[k + 1] ? tokens[k + 1][1] : "";
      if (before === "+" || after === "+" || before === "+=" ) { throw new Error("strings cannot be joined"); }
    }
  }
  for (const need of ["init", "step", "effects"]) {
    if (!own.has(need)) { throw new Error(`missing function ${need}`); }
  }
  return true;
}

/** The script's three functions, with nothing in scope but the twin API. */
export function load(src) {
  validate(src);
  const names = Object.keys(API);
  const make = new Function(...names, `"use strict";\n${src}\nreturn {init: init, step: step, effects: effects};`);
  return make(...names.map((n) => API[n]));
}

/** func.py's rule: buttons and toggles step, the rest ramp between keys. */
export function controlAt(c, k, t) {
  if (!k || k.length === 0) { return c.default; }
  if (t <= k[0][0]) { return t >= k[0][0] ? k[0][1] : c.default; }
  const stepped = c.kind === "button" || c.kind === "toggle";
  for (let i = 0; i + 1 < k.length; i++) {
    const t0 = k[i][0], v0 = k[i][1], t1 = k[i + 1][0], v1 = k[i + 1][1];
    if (t0 <= t && t <= t1) {
      return stepped ? v0 : v0 + (v1 - v0) * (t - t0) / Math.max(t1 - t0, 1e-9);
    }
  }
  return k[k.length - 1][1];
}

/** The whole timeline: the same loop as twin_runtime.py's run_python. */
export function run(req) {
  const fn = load(req.js);
  const controls = req.controls, keys = req.keys || {};
  const fps = req.fps, sub = req.substeps, n = req.frames;
  const dt = 1.0 / (fps * sub);
  const out = { T: [], C: {}, X: {}, E: {} };
  for (const c of controls) { out.C[c.id] = []; }
  for (const s of req.states) { out.X[s] = []; }
  for (const e of req.effects) { out.E[e] = []; }
  const cab = req.cables || [];
  if (cab.length) { out.K = {}; for (const c of cab) { out.K[c.name] = []; } }   // cable nodes (m) / polylines (mm) per frame
  const at = (t) => {
    const cv = Object.create(null);
    for (const c of controls) { cv[c.id] = controlAt(c, keys[c.id], t); }
    return cv;
  };
  let S = fn.init();
  let t = 0.0;
  for (let i = 0; i < n; i++) {
    const steps = i ? sub : 1;
    for (let k = 0; k < steps; k++) {
      S = fn.step(S, at(t), t, dt);
      if (i) { t += dt; }
    }
    t = i / fps;
    const cv = at(t);
    out.T.push(t);
    for (const c of controls) { out.C[c.id].push(cv[c.id]); }
    for (const s of req.states) { out.X[s].push(fin(Number(S[s]))); }
    const ev = fn.effects(S, cv, t);
    for (const e of req.effects) { out.E[e].push(fin(Number(ev[e] === undefined ? 0 : ev[e]))); }
    for (const c of cab) { out.K[c.name].push(Array.from(S[c.key] || [], (v) => fin(Number(v)))); }
  }
  return out;
}

// ---------------------------------------------------------------- cables: nodes -> deforming tube mesh
// The same arithmetic as cable_mesh() in twin_runtime.py; M = the effect's twin:cable:mesh JSON.
export function cableRings(M) {
  return M.turns ? Math.trunc(M.turns * M.spt) + 1 : Math.trunc((M.n - 1) * M.spt) + 1;
}

/** {counts, indices}: quads ring to ring, triangle fans at both ends (fixed topology). */
export function cableTopology(M) {
  const R = cableRings(M), S = Math.trunc(M.sides);
  const counts = [], idx = [];
  for (let k = 0; k < R - 1; k++) {
    for (let j = 0; j < S; j++) {
      const a = k * S + j, b = k * S + (j + 1) % S;
      counts.push(4);
      idx.push(a, b, b + S, a + S);
    }
  }
  const c0 = R * S, c1 = R * S + 1, last = (R - 1) * S;
  for (let j = 0; j < S; j++) {
    counts.push(3, 3);
    idx.push(c0, (j + 1) % S, j, c1, last + j, last + (j + 1) % S);
  }
  return { counts, indices: idx };
}

function unit3(x, y, z) {
  const n = Math.sqrt(x * x + y * y + z * z);
  return n > 1e-15 ? [x / n, y / n, z / n] : [0, 0, 0];
}

function transport(P) {
  const m = P.length, T = [], N = [];
  for (let k = 0; k < m; k++) {
    const a = P[Math.max(k - 1, 0)], b = P[Math.min(k + 1, m - 1)];
    T.push(unit3(b[0] - a[0], b[1] - a[1], b[2] - a[2]));
  }
  let t = T[0];
  const r = Math.abs(t[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0];
  let d = r[0] * t[0] + r[1] * t[1] + r[2] * t[2];
  let n = unit3(r[0] - d * t[0], r[1] - d * t[1], r[2] - d * t[2]);
  for (let k = 0; k < m; k++) {
    t = T[k];
    d = n[0] * t[0] + n[1] * t[1] + n[2] * t[2];
    const q = unit3(n[0] - d * t[0], n[1] - d * t[1], n[2] - d * t[2]);
    if (q[0] !== 0 || q[1] !== 0 || q[2] !== 0) { n = q; }
    N.push(n);
  }
  return [T, N];
}

/** Mesh points [[x, y, z]] (m) for the centreline nodes xs (flat, m): see cable_mesh() in twin_runtime.py. */
export function cableMesh(M, xs) {
  const n = Math.trunc(M.n);
  const P = [];
  for (let i = 0; i < n; i++) { P.push([xs[3 * i], xs[3 * i + 1], xs[3 * i + 2]]); }
  const S = [0];
  for (let i = 1; i < n; i++) {
    const a = P[i - 1], b = P[i];
    const dx = b[0] - a[0], dy = b[1] - a[1], dz = b[2] - a[2];
    S.push(S[S.length - 1] + Math.sqrt(dx * dx + dy * dy + dz * dz));
  }
  const L = S[S.length - 1];
  const R = cableRings(M);
  const C = [];
  let i = 0;
  for (let k = 0; k < R; k++) {
    const s = L * k / (R - 1);
    while (i < n - 2 && S[i + 1] < s) { i += 1; }
    let u = (s - S[i]) / Math.max(S[i + 1] - S[i], 1e-15);
    u = Math.min(Math.max(u, 0), 1);
    const p0 = P[Math.max(i - 1, 0)], p1 = P[i], p2 = P[i + 1], p3 = P[Math.min(i + 2, n - 1)];
    const u2 = u * u, u3 = u * u * u;
    const c = [];
    for (let j = 0; j < 3; j++) {
      c.push(0.5 * (2 * p1[j] + (p2[j] - p0[j]) * u + (2 * p0[j] - 5 * p1[j] + 4 * p2[j] - p3[j]) * u2
                    + (3 * p1[j] - p0[j] - 3 * p2[j] + p3[j]) * u3));
    }
    C.push(c);
  }
  const turns = +(M.turns || 0);
  let H = C;
  if (turns > 0) {
    const [T, N] = transport(C);
    const span = Math.max(+M.Lmax - +M.L0, 1e-9);
    const ext = Math.min(Math.max((L - +M.L0) / span, 0), 1);
    const rho = +M.rho * (1 - +(M.shrink || 0) * ext);
    const spt = +M.spt;
    const ramp = Math.max(+(M.ramp === undefined ? 1 : M.ramp) * spt, 1);
    H = [];
    for (let k = 0; k < R; k++) {
      const t = T[k], nn = N[k];
      const b = [t[1] * nn[2] - t[2] * nn[1], t[2] * nn[0] - t[0] * nn[2], t[0] * nn[1] - t[1] * nn[0]];
      const f = rho * Math.min(1, k / ramp, (R - 1 - k) / ramp);
      const ph = 2 * Math.PI * k / spt;
      const c = Math.cos(ph), sn = Math.sin(ph);
      H.push([0, 1, 2].map((j) => C[k][j] + f * (c * nn[j] + sn * b[j])));
    }
  }
  const [T, N] = transport(H);
  const sides = Math.trunc(M.sides), rw = +M.rw;
  const out = [];
  for (let k = 0; k < R; k++) {
    const t = T[k], nn = N[k];
    const b = [t[1] * nn[2] - t[2] * nn[1], t[2] * nn[0] - t[0] * nn[2], t[0] * nn[1] - t[1] * nn[0]];
    for (let j = 0; j < sides; j++) {
      const a = 2 * Math.PI * j / sides;
      const c = Math.cos(a), sn = Math.sin(a);
      out.push([0, 1, 2].map((q) => H[k][q] + rw * (c * nn[q] + sn * b[q])));
    }
  }
  out.push(H[0].slice());
  out.push(H[H.length - 1].slice());
  return out;
}

// ---------------------------------------------------------------- polylines: a drawn line -> ribbon mesh
// The same arithmetic as polyline_mesh() in twin_runtime.py; M = the effect's twin:polyline:mesh JSON
// (segments, width mm, head, stride, origin m, u, v, unit). The run collects the polyline array of the state like a
// cable's nodes (req.cables entries {name, key} -> out.K).
/** {counts, indices}: one quad per segment, points 4k .. 4k+3. */
export function polylineTopology(M) {
  const n = Math.trunc(M.segments), counts = [], idx = [];
  for (let k = 0; k < n; k++) { counts.push(4); idx.push(4 * k, 4 * k + 1, 4 * k + 2, 4 * k + 3); }
  return { counts, indices: idx };
}

/** Ribbon points [[x, y, z]] (m) for xs = [pu, pv, (au, av, bu, bv, alive) x segments]: see polyline_mesh(). */
export function polylineMesh(M, xs) {
  const n = Math.trunc(M.segments), h = +M.width / 2;
  const hd = Math.trunc(M.head === undefined ? 2 : M.head), st = Math.trunc(M.stride === undefined ? 5 : M.stride);
  const o = M.origin, U = M.u, V = M.v, k_ = +(M.unit === undefined ? 0.001 : M.unit);
  const P = (a, b) => [o[0] + (U[0] * a + V[0] * b) * k_, o[1] + (U[1] * a + V[1] * b) * k_, o[2] + (U[2] * a + V[2] * b) * k_];
  const pen = xs.length >= 2 ? P(xs[0], xs[1]) : P(0, 0);
  const out = [];
  for (let k = 0; k < n; k++) {
    const b = hd + st * k;
    if (b + 4 >= xs.length || !(xs[b + 4] > 0.5)) { out.push(pen, pen, pen, pen); continue; }
    const au = xs[b], av = xs[b + 1], bu = xs[b + 2], bv = xs[b + 3];
    let du = bu - au, dv = bv - av;
    const ln = Math.sqrt(du * du + dv * dv);
    if (ln > 1e-12) { du /= ln; dv /= ln; } else { du = 1; dv = 0; }
    const nu = -dv, nv = du;
    out.push(P(au - (du + nu) * h, av - (dv + nv) * h), P(bu + (du - nu) * h, bv + (dv - nv) * h),
             P(bu + (du + nu) * h, bv + (dv + nv) * h), P(au - (du - nu) * h, av - (dv - nv) * h));
  }
  return out;
}

/** The `twin:script:js` string of a .usda text (a minimal reader: no USD library needed). */
export function scriptFromUsda(text, attr = "twin:script:js") {
  const head = text.indexOf(`string ${attr} = `);
  if (head < 0) { return null; }
  let at = head + `string ${attr} = `.length;
  const triple = text.startsWith('"""', at) || text.startsWith("'''", at);
  const quote = triple ? text.slice(at, at + 3) : text[at];
  at += quote.length;
  let out = "";
  while (at < text.length && !text.startsWith(quote, at)) {
    if (text[at] === "\\") {
      const c = text[at + 1];
      out += c === "n" ? "\n" : c === "t" ? "\t" : c === "r" ? "\r" : c;
      at += 2;
    } else {
      out += text[at++];
    }
  }
  return out;
}

// ---------------------------------------------------------------- Node: a filter
if (typeof process !== "undefined" && process.argv && import.meta.url === new URL(`file://${process.argv[1]}`).href) {
  const fs = await import("node:fs");
  try {
    const usda = process.argv.indexOf("--usda");
    if (process.argv.includes("--cable-mesh")) {          // {M, frames: [[nodes]]} -> {points: [[[x,y,z]]]}
      const q = JSON.parse(fs.readFileSync(0, "utf8"));
      process.stdout.write(JSON.stringify({ points: q.frames.map((f) => cableMesh(q.M, f)), topology: cableTopology(q.M) }));
    } else if (process.argv.includes("--polyline-mesh")) {   // {M, frames: [[polyline]]} -> {points: [[[x,y,z]]]}
      const q = JSON.parse(fs.readFileSync(0, "utf8"));
      process.stdout.write(JSON.stringify({ points: q.frames.map((f) => polylineMesh(q.M, f)), topology: polylineTopology(q.M) }));
    } else if (usda > 0) {
      const src = scriptFromUsda(fs.readFileSync(process.argv[usda + 1], "utf8"));
      if (src === null) { throw new Error("no twin:script:js in that file"); }
      validate(src);
      process.stdout.write(src);
    } else {
      const req = JSON.parse(fs.readFileSync(0, "utf8"));
      process.stdout.write(JSON.stringify(run(req)));
    }
  } catch (e) {
    process.stderr.write(`twin_runtime.mjs: ${e.message}\n`);
    process.exit(2);
  }
}
