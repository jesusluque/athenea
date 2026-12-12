// One object's MCP session inside a World: its manifest (twin:mcp:manifest, else derived per fab/SCHEMA.md), its tools,
// its controls' keys on the world clock, and its documentation (twin:doc:*).
import { readout } from "./readout.js";
import { InputError, parseActions, PRESS } from "./script.js";

/** kami engine's twin_runtime.frames_for, THE frame-count convention: running `seconds` takes floor(seconds * fps)
 * frames (FRAME_EPS = 1e-6 of a frame absorbs float noise, 3.3 * 30 = 98.99999999999999), so a run ends on the last
 * frame boundary at or before `seconds`. */
export const framesFor = (seconds, fps) => { const x = +seconds * fps; return x > 0 ? Math.floor(x + 1e-6) : 0; };
import * as RT from "/flexo/twin_runtime.mjs";
import { evalExpr, compatNames, predicates } from "/flexo/twin_compat.mjs";

// The compatibility layer's vocabulary (fab/SCHEMA.md «Compatibility layer», compat_api 1): type, AI2-THOR, OmniGibson, meaning.
const PREDICATES = {
  toggled_on: ["bool", "isToggled", "ToggledOn", "the object's main switch is on"],
  open: ["bool", "isOpen", "Open", "a lid, door or drawer is open"],
  openness: ["float", "openness", "Open (joint fraction)", "how far it is open, 0 closed .. 1 fully open"],
  temperature_c: ["float", "temperature (Hot/Cold/RoomTemp)", "Temperature", "temperature in degrees Celsius"],
  cooked: ["bool", "isCooked", "Cooked", "its contents are cooked"],
  burnt: ["bool", "-", "Burnt", "its contents are burnt"],
  filled: ["bool", "isFilledWithLiquid", "Filled", "it holds a liquid"],
  fill_liquid: ["string", "fillLiquid", "Filled (system name)", "which liquid it holds ('none' when empty)"],
  broken: ["bool", "isBroken", "-", "it is broken"],
  dirty: ["bool", "isDirty", "Covered (dust / stain)", "it is dirty"],
  used_up: ["bool", "isUsedUp", "-", "its consumable is used up"],
  on_fire: ["bool", "-", "OnFire", "it is on fire"],
};
export const COMPAT_ACTIONS = {
  toggle_on: ["ToggleObjectOn", "ToggledOn.set_value(True)"], toggle_off: ["ToggleObjectOff", "ToggledOn.set_value(False)"],
  open: ["OpenObject(openness)", "Open.set_value(True)"], close: ["CloseObject", "Open.set_value(False)"],
  fill: ["FillObjectWithLiquid(fillLiquid)", "Filled.set_value(system, True)"], empty: ["EmptyLiquidFromObject", "Filled.set_value(system, False)"],
};

const VARIANT_META = 'visual only: the USD variantSet "colorway" (factory finishes of identical geometry, fab/SCHEMA.md "Variants"); the logic, states and controls do not change';
/** list_variants / set_variant as kami engine's twin_mcp variant_tools writes them. */
export function variantTools(V) {
  return [
    { name: "list_variants", description: "The object's factory finishes (colourways / materials of the same model, identical geometry): slug, name, years, confidence and colour_basis (how the colour was obtained), the default and the current one. Visual only.",
      inputSchema: { type: "object", properties: {}, additionalProperties: false }, _meta: { "twin/action": `read only (${VARIANT_META})` } },
    { name: "set_variant", description: "Show the object in another factory finish (a slug from list_variants). Visual only: states, controls and the logic are unchanged; get_state reports it as `variant`, render_state renders it.",
      inputSchema: { type: "object", properties: { name: { type: "string", maxLength: 64, enum: V.variants.map((v) => v.slug) } }, required: ["name"], additionalProperties: false },
      _meta: { "twin/action": `select the colorway variant (${VARIANT_META})` } },
  ];
}

function sanitize(id) { return id.replace(/[^A-Za-z0-9_]/g, "_"); }
function deriveManifest(tw) {
  const B = tw.B, tools = [];
  const r7 = (x) => +(+x).toPrecision(7);
  for (const c of B.controls) {
    const meta = { "twin/control": c.id, "twin/kind": c.kind, "twin/range": c.range.map(r7), "twin/default": c.default };
    const lab = c.label ? ` (${c.label})` : "";
    const settle = { type: "number", minimum: 0, maximum: 60, default: 0.5 };
    if (c.kind === "button") tools.push({ name: `press_${sanitize(c.id)}`, description: `Press${lab}: ${c.desc}`, _meta: { ...meta, "twin/verb": "press", "twin/action": `press ${c.id} <hold_seconds>` },
      inputSchema: { type: "object", properties: { hold_seconds: { type: "number", minimum: 0.01, maximum: 600, default: 0.15 }, settle } } });
    else if (c.kind === "toggle") tools.push({ name: `toggle_${sanitize(c.id)}`, description: `Switch${lab}: ${c.desc}`, _meta: { ...meta, "twin/verb": "toggle", "twin/action": `set ${c.id} <hi|lo> / toggle ${c.id}` },
      inputSchema: { type: "object", properties: { on: { type: "boolean" }, settle } } });
    else tools.push({ name: `set_${sanitize(c.id)}`, description: `Set${lab} ${r7(c.range[0])}..${r7(c.range[1])}: ${c.desc}`, _meta: { ...meta, "twin/verb": "set", "twin/action": `set ${c.id} <value> [over <over>]` },
      inputSchema: { type: "object", required: ["value"], properties: { value: { type: "number", minimum: Math.min(...c.range), maximum: Math.max(...c.range) }, over: { type: "number", minimum: 0 }, settle } } });
  }
  return { server: `twin-${tw.id}`, version: "1.0", api: 1, object: tw.id, derived: true, fps: B.fps, substeps: B.substeps, tools };
}

export class Session {
  constructor(world, tw) {
    this.world = world; this.tw = tw; this.id = tw.id;
    const L = tw.L, fn = tw.B.root + "/Function";
    this.doc = {};
    for (const [name] of L.attrs.get(fn) || []) if (name.startsWith("twin:doc:")) this.doc[name.slice(9)] = L.str(fn, name);
    tw.doc = this.doc;
    try { this.examples = JSON.parse(L.str(fn, "twin:examples", "[]")); } catch { this.examples = []; }
    let m = null;
    const txt = L.str(fn, "twin:mcp:manifest", "");
    if (txt) { try { m = JSON.parse(txt); m.derived = false; } catch (e) { console.warn("twin:mcp:manifest is not JSON:", e.message); } }
    this.manifest = m || deriveManifest(tw);
    if (tw.B.variants && !this.manifest.tools.some((t) => t.name === "list_variants")) this.manifest.tools.push(...variantTools(tw.B.variants));
    this.compat = null;                     // twin:compat (compat_api 1), the standard view of the twin
    const ct = L.str(fn, "twin:compat", "");
    if (ct) { try { this.compat = JSON.parse(ct); } catch (e) { console.warn(`${tw.id}: twin:compat is not JSON:`, e.message); } }
    this.tools = Object.fromEntries(this.manifest.tools.map((t) => [t.name, t]));
    this.ctl = Object.fromEntries(tw.B.controls.map((c) => [c.id, c]));
    this.sid = Object.fromEntries(tw.B.states.map((s) => [s.id, s]));
    this.ports = { ...(tw.B.ports || {}) };
    this.channel = {};          // "<in port>.<field>" -> value (the port channel step() reads)
    this.keys = {};             // control -> [[t, v]] (session time)
    this.hold = {};
    this.screen = null;         // rf_video picture state
  }

  ctlAt(c, t) {
    const k = this.keys[c.id];
    return k && k.length && t >= k[0][0] ? RT.controlAt(c, k, t) : this.hold[c.id];
  }
  controls(t) {
    const cv = {};
    for (const c of this.tw.B.controls) cv[c.id] = this.ctlAt(c, t);
    return Object.assign(cv, this.channel);
  }
  states() { return Object.fromEntries(this.tw.B.states.map((s) => [s.id, Number(this.tw.S[s.id])])); }

  readoutBoth() {
    return { en: readout(this.tw.B, this.tw.S, "en").lines, es: readout(this.tw.B, this.tw.S, "es").lines };
  }

  /** A script's keys from now (the controls' current positions, keys shifted to the session time): {end, log}. */
  schedule(script) {
    const t0 = this.world.t;
    const cur = Object.fromEntries(this.tw.B.controls.map((c) => [c.id, this.ctlAt(c, t0)]));
    const { keys, end, log } = parseActions(this.tw.B, script, cur);
    for (const [k, v] of Object.entries(keys)) {
      const old = (this.keys[k] || []).filter(([t]) => t <= t0).slice(-1);
      this.keys[k] = [...old, ...v.map(([t, x]) => [t0 + t, x])];
    }
    return { end, log };
  }
  runFor(secs) { this.world.run(framesFor(secs, this.world.fps)); }

  /** A script from now, run to its end + settle (or `duration`). */
  apply(script, settle, duration, what) {
    const { end, log } = this.schedule(script);
    // a script from the very start (frame 0, nothing run yet) with actions at t = 0: frame 0 is computed again with
    // them, as flexo's runtime does (its frame 0 is the first step under the script's t = 0 controls)
    const w = this.world;
    if (w.frame === 0 && w.history.length <= 1 && log.some((a) => a.t <= 1e-9)) w.reset(true);
    const secs = duration != null ? +duration : end + settle;
    return this.world.operating(this, what, () => this.runFor(secs), { script, actions: log });
  }

  // ---- the compatibility layer (twin:compat): predicates over the twin's own names, generic actions over its controls
  compatNames() {
    const B = this.tw.B, t = this.world.t;
    return compatNames({ controls: B.controls, joints: B.joints, effects: B.effects },
      { C: Object.fromEntries(B.controls.map((c) => [c.id, this.ctlAt(c, t)])), S: this.tw.S, E: this.tw.ev });
  }
  compatValues() { return predicates(this.compat, this.compatNames()); }
  compatDescribe() {
    const d = this.compat;
    return { compat_api: d.compat_api,
      predicates: Object.fromEntries(Object.entries(d.predicates).map(([k, p]) => {
        const [type, ai2thor, omnigibson, meaning] = PREDICATES[k] || ["?", "-", "-", ""];
        return [k, { type, ai2thor, omnigibson, meaning: p.desc || meaning, ...("expr" in p ? { expr: p.expr } : { cases: p.cases, else: p.else }) }];
      })),
      actions: Object.keys(COMPAT_ACTIONS).filter((a) => a in d.actions).map((a) => ({ action: a, ai2thor: COMPAT_ACTIONS[a][0], omnigibson: COMPAT_ACTIONS[a][1],
        ...(a === "open" ? { args: { openness: "0..1, default 1" } } : {}), ...(a === "fill" ? { liquids: Object.keys(d.actions.fill.liquids) } : {}) })),
      unsupported_actions: Object.keys(COMPAT_ACTIONS).filter((a) => !(a in d.actions)) };
  }
  /** A generic action through the twin's declared steps (tools/twin_compat.py run_action): the operating result,
   *  the steps that ran, and compat {before, after}. */
  compatAction(action, args = {}) {
    if (!this.compat) throw new InputError(`${this.id} declares no compatibility layer (twin:compat): generic actions are not available; operate its own controls (list_controls)`);
    const d = this.compat, all = Object.keys(COMPAT_ACTIONS);
    if (!all.includes(action)) throw new InputError(`unknown generic action '${action}' (${all.join(", ")})`);
    if (!(action in d.actions)) throw new InputError(`${this.id}: this twin does not support '${action}' (supported: ${all.filter((a) => a in d.actions).join(", ") || "none"})`);
    let a = d.actions[action];
    const params = {};
    if (action === "open") {
      const o = +(args.openness ?? 1);
      if (!(o >= 0 && o <= 1)) throw new InputError(`${this.id}: openness ${o} must be within 0..1`);
      params.openness = o;
    }
    if (action === "fill") {
      const liqs = Object.keys(a.liquids);
      const liq = args.liquid ?? (liqs.length === 1 ? liqs[0] : undefined);
      if (!liqs.includes(liq)) throw new InputError(`${this.id}: this twin can be filled with ${liqs.join(", ")}, not ${liq === undefined ? "None" : `'${liq}'`}`);
      params.liquid = liq; a = a.liquids[liq];
    }
    const settle = +(args.settle ?? 0.5), fps = this.world.fps;
    const before = this.compatValues().values, extra = { steps: [] };
    const what = action + (params.liquid ? `(${params.liquid})` : params.openness !== undefined ? `(${params.openness})` : "");
    const r = this.world.operating(this, what, () => {
      a.steps.forEach((st, k) => {
        const nm = { ...this.compatNames(), ...(params.openness !== undefined ? { openness: params.openness } : {}) };
        if ("if" in st && !(evalExpr(st.if, nm) > 0.5)) { extra.steps.push({ step: k, skipped: st.if }); return; }
        const stSettle = +(st.settle ?? 1 / fps);         // default one frame: a pressed button is released before the next step
        if ("do" in st) {
          const script = st.do.replace(/\{([^{}]+)\}/g, (_, e) => String(evalExpr(e, nm)));
          this.runFor(this.schedule(script).end + stSettle);
          extra.steps.push({ step: k, script });
        } else {
          const c = this.ctl[st.control];
          if (!c) throw new InputError(`step ${k}: no control '${st.control}' in ${this.id}`);
          const [lo, hi] = c.range, v = "value" in st ? evalExpr(st.value, nm) : hi;
          let line, rec;
          if (c.kind === "button") { line = `press ${c.id} ${PRESS}`; rec = { verb: "press" }; }
          else if (c.kind === "toggle") { const on = Math.abs(v - hi) <= Math.abs(v - lo); line = `set ${c.id} ${on ? hi : lo}`; rec = { verb: "toggle", on }; }
          else { line = `set ${c.id} ${v}${st.over != null ? ` over ${st.over}` : ""}`; rec = { verb: "set", value: v, ...(st.over != null ? { over: st.over } : {}) }; }
          this.runFor(this.schedule(line).end + stSettle);
          extra.steps.push({ step: k, control: c.id, ...rec });
        }
      });
      if (settle > 0) this.runFor(settle);
    }, extra);
    const post = this.compatValues();
    r.compat = { before, after: post.values, ...(Object.keys(post.errors).length ? { errors: post.errors } : {}) };
    if (!extra.steps.some((s) => !("skipped" in s))) r.note = `nothing to do: the twin is already in the state '${action}' leads to`;
    return r;
  }

  operate(cid, verb, args, settle) {
    const c = this.ctl[cid];
    if (this.world.driven(this).has(cid)) throw new InputError(`${cid} is driven by a port link (twin_disconnect first)`);
    let line;
    if (verb === "press") line = `press ${cid} ${args.hold_seconds ?? PRESS}`;
    else if (verb === "toggle") line = args.on === undefined ? `toggle ${cid}` : `set ${cid} ${args.on ? Math.max(...c.range) : Math.min(...c.range)}`;
    else if (verb === "release") line = `release ${cid}`;
    else line = `set ${cid} ${args.value}${args.over != null ? ` over ${args.over}` : ""}`;
    return this.apply(line, settle, null, `${verb} ${cid}`);
  }

  getState(names = null, effects = true) {
    const out = { object: this.id, t: +this.world.t.toFixed(9), runtime: "js (three.js / kami)", states: {}, controls: {}, readout: this.readoutBoth() };
    for (const s of this.tw.B.states) if (!names || names.includes(s.id)) out.states[s.id] = { value: Number(this.tw.S[s.id]), unit: s.unit, desc: s.desc };
    for (const c of this.tw.B.controls) out.controls[c.id] = this.ctlAt(c, this.world.t);
    if (effects) {
      out.effects = this.tw.B.effects.map((e) => ({ effect: e.name, kind: e.kind, target: e.target, state: e.state, value: Number(this.tw.ev[e.name] ?? 0) }));
      out.effects_active = out.effects.filter((e) => Math.abs(e.value) > 1e-9).length;
    }
    out.physics = this.physicsInfo(true);
    const pv = this.world.portViews(this);
    if (Object.keys(pv).length) out.ports = pv;
    if (this.compat) {
      const { values, errors } = this.compatValues();
      out.compat = values;
      if (Object.keys(errors).length) out.compat_errors = errors;
    }
    if (this.tw.B.variants) out.variant = this.tw.variant;
    return out;
  }

  describe(lang = "en") {
    const pick = (k) => (lang === "both" ? { en: this.doc[`${k}:en`], es: this.doc[`${k}:es`] } : this.doc[`${k}:${lang}`] || this.doc[`${k}:en`] || "");
    return { object: this.id, name: this.tw.B.name, summary: pick("summary"), howto: this.doc.howto || "", states: this.doc.states || "",
      laws: this.doc.laws || "", limits: this.doc.limits || "", prelude: this.doc.prelude || "", ports: Object.values(this.ports),
      physics: this.tw.physicsMode, ...(this.tw.physicsNote ? { physics_note: this.tw.physicsNote } : {}),
      ...(this.compat ? { compat: this.compatDescribe() } : {}) };
  }

  /** {mode, note?, engine, dt, joints, contacts} as flexo's twin_mcp results carry it. */
  physicsInfo(full = true) {
    const tw = this.tw;
    return { mode: tw.physicsMode || "kinematic", ...(tw.physicsNote ? { note: tw.physicsNote } : {}), ...(tw.phys && full ? tw.phys.summary() : {}) };
  }

  listControls() {
    return { object: this.id, controls: this.tw.B.controls.map((c) => {
      const tool = this.manifest.tools.find((t) => t._meta?.["twin/control"] === c.id);
      return { id: c.id, kind: c.kind, label: c.label, range: c.range, default: c.default, value: this.ctlAt(c, this.world.t), desc: c.desc,
        tool: tool?.name, inputSchema: tool?.inputSchema, driven_by_port: this.world.driven(this).has(c.id) || undefined };
    }) };
  }

  // ---- colorway variants (docs/SPEC.md §4.1; kami engine twin_mcp list_variants / set_variant): visual only
  listVariants() {
    const V = this.tw.B.variants;
    if (!V) throw new InputError(`${this.id} carries no colorway variants`);
    return { object: this.id, set: V.set, default: V.default, current: this.tw.variant, variants: V.variants,
      note: "visual only: identical geometry and logic; confidence / colour_basis say how sure each colour is" };
  }

  setVariant(name) {
    const V = this.tw.B.variants;
    if (!V) throw new InputError(`${this.id} carries no colorway variants`);
    const rec = V.variants.find((v) => v.slug === name);
    if (!rec) throw new InputError(`unknown variant '${name}'; variants: ${V.variants.map((v) => v.slug).join(", ")}`);
    const prev = this.tw.variant;
    if (this.tw.setVariant) this.tw.setVariant(name); else this.tw.variant = name;
    return { object: this.id, variant: name, previous: prev, ...rec, t: +this.world.t.toFixed(6), changed: {}, note: "visual only: no state or control changed" };
  }

  call(name, args = {}) {
    const t = this.tools[name];
    const settle = +(args.settle ?? 0.5);
    if (t && t._meta?.["twin/control"]) return this.operate(t._meta["twin/control"], t._meta["twin/verb"], args, settle);
    if (t && t._meta?.["twin/compat"]) return this.compatAction(t._meta["twin/compat"], args);
    if (!t && name in COMPAT_ACTIONS) return this.compatAction(name, args);   // undeclared: the clear refusal
    switch (name) {
      case "advance": return this.world.operating(this, "advance", () => this.runFor(+args.seconds), {});
      case "run_script": return this.apply(String(args.script), +(args.settle ?? 1), args.duration, "run_script");
      case "type_keys": return this.apply(`type ${args.keys}`, settle, null, "type_keys");
      case "get_state": return this.getState(args.names || null, args.effects !== false);
      case "reset": return this.world.operating(this, "reset", () => this.world.reset(), {});
      case "describe": return this.describe(args.lang || "en");
      case "list_controls": return this.listControls();
      case "list_variants": return this.listVariants();
      case "set_variant": return this.setVariant(String(args.name ?? ""));
      default: throw new InputError(`unknown tool '${name}' for ${this.id}`);
    }
  }

  resource(uri) {
    const m = /^twin:\/\/([^/]+)\/(.+)$/.exec(uri);
    if (!m || m[1] !== this.id) throw new InputError(`unknown resource ${uri}`);
    const p = m[2];
    if (p.startsWith("doc/")) {
      const k = p.slice(4);
      return k === "summary" ? `${this.doc["summary:en"] || ""}\n\n${this.doc["summary:es"] || ""}`.trim() : this.doc[k] || "";
    }
    if (p === "examples") return JSON.stringify(this.examples, null, 1);
    if (p === "manifest") return JSON.stringify(this.manifest, null, 1);
    if (p === "usd") return `package/${this.id}/${this.id}.usda`;
    throw new InputError(`unknown resource ${uri}`);
  }
}
