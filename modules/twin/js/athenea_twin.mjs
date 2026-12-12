// Copyright (c) 2026 jesus luque.
//
// athenea's side of the twins' run. One door,
//     atheneaTwin(method, argumentsJson) -> resultJson
// onto kami's World and Session (kami/world.js, kami/session.js, as kami wrote them): the twins on one clock, their
// MCP tools, their ports and links, their compatibility layer. The logic is each twin's own (twin:script:js), loaded
// and checked by flexo's twin_runtime.mjs. What kami's Twin does with three.js -- the scene -- is this engine's: here
// a twin is its block, its functions and its state, and `frame` hands the engine what to show.
import * as RT from "./flexo/twin_runtime.mjs";
import { parseActions, InputError, PRESS } from "./kami/script.js";
import { World } from "./kami/world.js";
import { COMPAT_ACTIONS } from "./kami/session.js";
import { compileExpr } from "./kami/expr.js";
import { soundFrame } from "./flexo/twin_sound.mjs";

/** A twin's physics as kami's world asks for it, answered by the engine's MuJoCo (atheneaPhysics). `P` is the
 *  block's `physics`: {when: {joint: expression}} from twin:physics servo_when. */
function physicsOf(id, js, P) {
  const door = (method, a) => JSON.parse(globalThis.atheneaPhysics(id, method, a ? JSON.stringify(a) : "{}"));
  const when = Object.fromEntries(Object.entries(P.when || {}).map(([j, e]) => [j, compileExpr(e)]));
  const feedsJoints = js.includes("phys."), feedsContacts = js.includes("contact_N");
  return {
    when, feedsJoints, feedsContacts,
    reset() { door("reset"); },
    step() { door("step"); },
    /** jv: {joint: value in the spec's units}; env: controls + states, for the servos that hold and let go. */
    setTargets(jv, env) {
      const off = env ? Object.keys(when).filter((j) => !when[j](env)) : [];
      door("set_targets", { jv, off });
    },
    jointValues() { return door("joint_values"); },
    feedback(all = false) { return door("feedback", { joints: all || feedsJoints, contacts: all || feedsContacts }); },
    summary() { return door("summary"); },
  };
}

let world = new World();
let selected = null;

/** kami's readTwin block from what the engine read of the stage, and the few attribute reads its Session makes. */
function twinOf(P) {
  const fnPath = P.root + "/Function";
  const stateId = Object.fromEntries(P.states.map((s) => [s.prim, s.id]));
  const leaf = (p) => (p ? p.split("/").pop() : null);
  const B = {
    root: P.root, name: P.root.slice(1), fps: P.fps | 0, substeps: P.substeps | 0, js: P.js,
    variants: P.variants ?? null,   // the factory finishes (SPEC 0.8.1): {set, default, variants}, or null
    controls: P.controls.map((c) => ({ id: c.id, kind: c.kind, label: c.label, desc: c.desc, default: +c.default || 0,
      range: [+c.range[0], +c.range[1]], joint: leaf(c.joint) })),
    states: P.states.map((s) => ({ id: s.id, prim: s.prim, unit: s.unit, desc: s.desc, init: s.init, min: s.min, max: s.max })),
    effects: P.effects.map((e) => ({ name: e.name, kind: e.kind, target: e.target, targets: e.targets,
      state: e.statePrim ? stateId[e.statePrim] ?? leaf(e.statePrim) : null, color: e.color, nits: e.nits,
      param: e.param || null, scaleBase: e.scaleBase, ...(e.arr ? { arr: e.arr } : {}) })),
    joints: P.joints, bodies: P.bodies, readout: [], ports: {},
  };
  try { B.readout = JSON.parse(P.attrs["twin:doc:readout"] || "[]"); } catch { B.readout = []; }
  for (const [name, text] of Object.entries(P.attrs)) {
    if (!name.startsWith("twin:port:")) continue;
    try { const p = JSON.parse(text); if (p && p.name && p.direction) B.ports[p.name] = p; } catch { /* not a port */ }
  }
  const L = {
    attrs: new Map([[fnPath, new Map(Object.keys(P.attrs).map((k) => [k, true]))]]),
    str: (path, name, fallback = "") => (path === fnPath && name in P.attrs ? P.attrs[name] : fallback),
  };
  const jmap = Object.fromEntries(B.joints.map((j) => [j.id, j]));
  const tw = {
    id: P.id, B, L, fn: RT.load(B.js), S: null, t: 0, cv: {}, ev: {},
    variant: P.variants ? (P.variant || P.variants.default) : null,   // the engine selects it on the stage from the frame
    phys: P.physics ? physicsOf(P.id, P.js, P.physics) : null,
    physicsMode: P.physics ? "dynamic" : "kinematic", physicsNote: P.physicsNote || "",
    arrFx: B.effects.filter((e) => e.arr).map((e) => ({ e })),
    apply() {},
    /** kami's Twin.jointTargets: a control's joint over its range, and the joint effects. */
    jointTargets(cv, ev) {
      const jv = {};
      for (const c of B.controls) {
        const j = jmap[c.joint];
        if (j && j.range) {
          const [lo, hi] = j.range, [r0, r1] = c.range;
          jv[j.id] = lo + Math.min(Math.max((cv[c.id] - r0) / Math.max(r1 - r0, 1e-9), 0), 1) * (hi - lo);
        }
      }
      for (const e of B.effects) if (e.kind === "joint" && e.target) jv[e.target.split("/").pop()] = Number(ev?.[e.name] ?? 0);
      return jv;
    },
  };
  return tw;
}

// ---- forward kinematics, as kami's twin.js and flexo's twin_runtime.py: 4 x 4, row-major, column vectors
const IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
function mul(A, C) {
  const M = new Array(16);
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) {
    M[r * 4 + c] = A[r * 4] * C[c] + A[r * 4 + 1] * C[4 + c] + A[r * 4 + 2] * C[8 + c] + A[r * 4 + 3] * C[12 + c];
  }
  return M;
}
function jointMatrix(j, q) {
  const d = q - j.rest, [x, y, z] = j.axis, a = j.anchor;
  if (j.type === "revolute" || j.type === "screw") {
    const th = d * Math.PI / 180, c = Math.cos(th), s = Math.sin(th);
    const R = [[c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
      [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
      [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)]];
    const t = [0, 1, 2].map((i) => a[i] - (R[i][0] * a[0] + R[i][1] * a[1] + R[i][2] * a[2])
      + (j.type === "screw" ? j.axis[i] * d / 360 * j.pitch * 0.001 : 0));
    return [R[0][0], R[0][1], R[0][2], t[0], R[1][0], R[1][1], R[1][2], t[1], R[2][0], R[2][1], R[2][2], t[2], 0, 0, 0, 1];
  }
  if (j.type === "prismatic") return [1, 0, 0, x * d * 0.001, 0, 1, 0, y * d * 0.001, 0, 0, 1, z * d * 0.001, 0, 0, 0, 1];
  return IDENTITY;
}
/** Each body's pose from the joints' values; the engine sets it before the body's rest transform. */
function bodyMatrices(B, jv) {
  const byChild = {};
  for (const j of B.joints) byChild[j.child] = j;
  const T = {};
  const get = (b, depth = 0) => {
    if (T[b]) return T[b];
    const j = byChild[b];
    T[b] = !j || depth > 64 ? IDENTITY : mul(get(j.parent, depth + 1), jointMatrix(j, jv[j.id] ?? j.rest));
    return T[b];
  };
  const out = {};
  for (const b of B.bodies) out[b] = get(b);
  return out;
}

const session = (a) => {
  const id = a.object ?? selected;
  if (!id) throw new InputError("no twin is open");
  return world.get(id);
};

/** What the engine shows of a twin now: its effects' numbers by name, its joints' values (degrees, or millimetres
 *  for a prismatic), each body's pose from them, and the arrays its cables and drawn lines follow. */
function frameOf(s, light = false) {
  const tw = s.tw;
  const effects = {};
  for (const e of tw.B.effects) effects[e.name] = Number(tw.ev[e.name] ?? 0);
  const arrays = {};
  for (const { e } of tw.arrFx) { const v = tw.S[e.arr.key]; if (Array.isArray(v)) arrays[e.arr.key] = v.map(Number); }
  const joints = tw.phys && tw.JV ? tw.JV : tw.jointTargets(tw.cv, tw.ev);   // dynamic: where the physics put them
  const finish = tw.B.variants ? { variant: tw.variant } : {};
  if (light) return { object: s.id, t: world.t, frame: world.frame, effects, bodies: bodyMatrices(tw.B, joints), ...finish };
  return { object: s.id, t: world.t, frame: world.frame, states: s.states(), controls: { ...tw.cv }, effects,
    joints, bodies: bodyMatrices(tw.B, joints), arrays, ...finish };
}

/** flexo's frame count for `seconds` (twin_runtime.py frames_for): the last frame boundary at or before it. */
const FRAME_EPS = 1e-6;
const framesFor = (seconds, fps) => { const x = Number(seconds) * fps; return x > 0 ? Math.floor(x + FRAME_EPS) : 0; };

/** flexo's rule for an example's expectation (twin_doc.py close). */
function close(a, e, tol) {
  a = Number(a); e = Number(e);
  if (e !== e) return a !== a;
  return tol === undefined || tol === null ? Math.abs(a - e) <= 1e-6 + 1e-3 * Math.abs(e) : Math.abs(a - e) <= Number(tol);
}

const METHODS = {
  /** Adds a twin to the world (its frame 0 run) and selects it. */
  open(a) {
    const tw = twinOf(a.twin);
    if (world.sessions.has(tw.id)) throw new InputError(`${tw.id} is already open`);
    const s = world.add(tw);
    selected = s.id;
    return frameOf(s);
  },
  close_all() { world = new World(); selected = null; return {}; },
  /** Takes one twin out of the world (kami's World.remove): its links go with it; the engine frees its physics
   *  and its place on the stage. The selection passes to the last twin left. */
  close_object(a) {
    const id = world.remove(String(a.object ?? selected)).id;
    const left = [...world.sessions.keys()];
    if (selected === id) selected = left.length ? left[left.length - 1] : null;
    return { closed: id, objects: left, selected, t: world.t, frame: world.frame };
  },
  list_objects() { return { objects: [...world.sessions.keys()], selected }; },
  select_object(a) { selected = world.get(a.id).id; return { selected }; },
  /** One of the twin's MCP tools, by its manifest's name or a fixed one (advance, run_script, type_keys, get_state,
   *  reset, describe, list_controls, a compat action), as kami's session answers it. */
  tool(a) { return session(a).call(String(a.name), a.arguments || {}); },
  /** kami's `operate`: a control by id. */
  operate(a) {
    const s = session(a);
    const c = s.ctl[a.control];
    if (!c) throw new InputError(`no control '${a.control}' in ${s.id}`);
    const verb = a.action || (c.kind === "button" ? "press" : c.kind === "toggle" ? "toggle" : "set");
    return s.operate(c.id, verb, a, +(a.settle ?? 0.5));
  },
  /** Actions started now, the clock left where it is: a script, or a tool's name and arguments as its line. */
  schedule(a) {
    const s = session(a);
    let line = a.script;
    if (line === undefined) {
      const name = String(a.name ?? ""), args = a.arguments || {};
      const t = s.tools[name];
      if (t && t._meta?.["twin/control"]) {
        const cid = t._meta["twin/control"], verb = t._meta["twin/verb"], c = s.ctl[cid];
        if (world.driven(s).has(cid)) throw new InputError(`${cid} is driven by a port link (twin_disconnect first)`);
        if (verb === "press") line = `press ${cid} ${args.hold_seconds ?? PRESS}`;
        else if (verb === "toggle") line = args.on === undefined ? `toggle ${cid}` : `set ${cid} ${args.on ? Math.max(...c.range) : Math.min(...c.range)}`;
        else line = `set ${cid} ${args.value}${args.over != null ? ` over ${args.over}` : ""}`;
      } else if (name === "type_keys") line = `type ${args.keys}`;
      else if (name === "run_script") line = String(args.script ?? "");
      else throw new InputError(`'${name}' cannot be scheduled: a control's tool, type_keys or run_script, or a script`);
    }
    const { end, log } = s.schedule(String(line));
    // kami's rule in Session.apply: actions at t = 0 on a world nothing has run in yet enter frame 0, which is
    // computed again with them, as flexo's runtime does. (Each twin opened leaves one frame in the history.)
    if (world.frame === 0 && world.history.length <= world.sessions.size && log.some((x) => x.t <= 1e-9)) world.reset(true);
    // What twin_call would run on for after the actions: the caller's settle, else the tool's own default.
    const given = a.settle ?? (a.arguments || {}).settle;
    const settle = Math.max(Number(given ?? (a.script === undefined && a.name === "run_script" ? 1 : 0.5)) || 0, 0);
    return { object: s.id, t: world.t, end: world.t + end, seconds: end, settle, settled: world.t + end + settle,
      script: line, actions: log };
  },
  /** The twin's declared sound (twin:sound, SPEC 9a) evaluated over its states now, as flexo's sound_frame: each
   *  source with freq, level_db and on, and what a player needs to synthesise it. Nothing declared: no sources. */
  sound(a) {
    const s = session(a), text = s.tw.L.str(s.tw.B.root + "/Function", "twin:sound", "");
    let decl = null;
    if (a.declaration !== undefined) {      // a declaration of the caller's, for a twin that carries none
      try { decl = typeof a.declaration === "string" ? JSON.parse(a.declaration) : a.declaration; }
      catch (e) { throw new InputError(`twin_sound: declaration is not JSON: ${e.message}`); }
    } else if (text) { try { decl = JSON.parse(text); } catch { decl = null; } }
    if (!decl || !Array.isArray(decl.sources)) return { object: s.id, t: world.t, sources: [] };
    const states = {};
    for (const x of s.tw.B.states) states[x.id] = Number(s.tw.S[x.id] ?? 0);
    const { sources, errors } = soundFrame(decl, states);
    const out = decl.sources.map((d) => ({ id: d.id, wave: d.wave, ...sources[d.id],
      ...Object.fromEntries(["env", "partials", "sample", "sample_hz", "pos", "directivity"].filter((k) => k in d).map((k) => [k, d[k]])) }));
    return { object: s.id, t: world.t, sound_api: decl.sound_api,
      level_ref: "94 dB SPL -> -18 dBFS; level_db is SPL at 1 m",
      sounding: out.filter((x) => x.on).map((x) => x.id), sources: out,
      ...(Object.keys(errors).length ? { errors } : {}) };
  },
  manifest(a) { return session(a).manifest; },
  resource(a) { return { text: session(a).resource(String(a.uri)) }; },
  /** `light`: effects and bodies alone, what the stage needs. */
  frame(a) { return frameOf(session(a), !!a.light); },
  /** The clock on by `frames` (or `seconds`), every twin, with no report: what a player calls a frame. */
  step(a) {
    const n = a.frames !== undefined ? Math.max(Math.round(Number(a.frames)), 0)
      : Math.max(Math.round(Number(a.seconds ?? 1 / world.fps) * world.fps), 0);
    world.run(n);
    return { t: world.t, frame: world.frame };
  },
  twin_ports(a) { return world.portsInfo(a.object); },
  twin_connect(a) { return world.connect(String(a.from), String(a.to)); },
  twin_disconnect(a) { return world.disconnect(String(a.to)); },
  twin_links() { return world.links.map((l) => world.describeLink(l)); },
  compat_actions() { return Object.keys(COMPAT_ACTIONS); },
  /** The twin's own examples (twin:examples), each from a fresh start and read as flexo's twin_doc.py reads it. */
  check_examples(a) {
    const s = session(a), out = [];
    for (const ex of s.examples) {
      world.reset();
      const fails = [];
      try {
        const { end } = s.schedule(String(ex.script ?? ""));
        // flexo runs an example with its keys there from the start: frame 0's one step already reads them
        // (kami's reset, keeping the keys).
        world.reset(true);
        const secs = ex.duration && Number(ex.duration) > 0 ? Number(ex.duration) : end + 1;
        world.run(framesFor(secs, world.fps));
        const X = s.states();
        for (const [id, want] of Object.entries(ex.expect || {})) {
          if (!(id in X)) fails.push(`${id}: no such state`);
          else if (!close(X[id], want, ex.tol)) fails.push(`${id} = ${X[id]}, expected ${want}`);
        }
      } catch (e) { fails.push(String(e.message || e)); }
      out.push({ script: ex.script, fails });
    }
    world.reset();
    return out;
  },
};

globalThis.atheneaTwin = (method, argumentsJson) => {
  const m = METHODS[method];
  if (!m) throw new InputError(`unknown method ${method}`);
  return JSON.stringify(m(argumentsJson ? JSON.parse(argumentsJson) : {}));
};
