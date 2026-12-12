// The world: the loaded twins on one clock (a room). Every substep, before stepping, each link copies its source's
// out-port fields (states after the previous substep) into the receiver's port channel, which step() reads as
// controls["<in port>.<field>"]; then every twin steps (one-substep latency, order-free). fab/SCHEMA.md «Ports and
// connections». A receiving video in-port gets the source's picture painted on its screen material.
import { InputError, PRESS } from "./script.js";
import { mates, utilityHint } from "./ports.js";
import { compileExpr } from "./expr.js";
import { ENCODINGS, LAYER_SETS } from "./encodings.js";
import { findScreen } from "./screens.js";
import { Session } from "./session.js";


/** A port field's value: the source state x scale + offset (port_api 1.2, SPEC 8.2), as flexo's twin_mcp.field_value. */
const fieldValue = (S, d, missing = 0) => { const v = S[d.state]; return v === undefined ? missing : Number(v) * (d.scale ?? 1) + (d.offset ?? 0); };
export class World {
  constructor() { this.sessions = new Map(); this.links = []; this.t = 0; this.frame = 0; this.fps = 30; this.substeps = 20; this.history = []; }

  add(tw) {
    if (this.sessions.size && (tw.B.fps !== this.fps || tw.B.substeps !== this.substeps)) {
      console.warn(`${tw.id}: ${tw.B.fps}x${tw.B.substeps} differs from the world's ${this.fps}x${this.substeps}`);
    }
    if (!this.sessions.size) { this.fps = tw.B.fps; this.substeps = tw.B.substeps; }
    const s = new Session(this, tw);
    this.sessions.set(tw.id, s);
    s.hold = Object.fromEntries(tw.B.controls.map((c) => [c.id, c.default]));
    tw.S = tw.fn.init();
    tw.t = this.t;
    this.resetPhysics(s);
    this.stepAll([s], 0, 1 / (this.fps * this.substeps));   // its frame 0 = one step
    this.finishFrame([s]);
    tw.apply();
    this.paintScreens();
    return s;
  }

  /** Take an object out of the world: its links both ways go (each receiver's channel for them cleared, as
   * disconnect), and its session and history entries with it. The caller frees its scene and physics. */
  remove(id) {
    const s = this.get(id);
    for (const l of this.links.filter((x) => x.src === s && x.dst !== s)) {
      for (const k of Object.keys(l.dst.channel)) if (k.startsWith(l.dport.name + ".")) delete l.dst.channel[k];
    }
    this.links = this.links.filter((l) => l.src !== s && l.dst !== s);
    this.sessions.delete(id);
    for (const h of this.history) if (h.tw) delete h.tw[id];
    if (!this.sessions.size) { this.t = 0; this.frame = 0; this.history = []; }
    this.paintScreens();
    return s;
  }

  get(id) {
    const s = this.sessions.get(id);
    if (!s) throw new InputError(`object ${id} is not loaded (select_object / twin_open first)`);
    return s;
  }

  /** Back to init() for every object (t = 0). keep: the controls' keys and holds stay (frame 0 again with them). */
  reset(keep = false) {
    this.t = 0; this.frame = 0; this.history = [];
    const all = [...this.sessions.values()];
    for (const s of all) {
      if (!keep) { s.keys = {}; s.hold = Object.fromEntries(s.tw.B.controls.map((c) => [c.id, c.default])); }
      s.channel = {};
      s.tw.S = s.tw.fn.init(); s.tw.t = 0;
      this.resetPhysics(s);
    }
    this.copyLinks();
    this.stepAll(all, 0, 1 / (this.fps * this.substeps));
    this.finishFrame(all);
  }

  /** The link whose source really sends the values: through utility twins' passthrough out-ports (SPEC 8.3), as
   * flexo's twin_mcp Link.origin. `active` is false when any hop on the way is not passing. */
  origin(l) {
    let o = l, active = true;
    const seen = new Set(), blocked = [];
    while (o.sport.passthrough && !seen.has(o)) {
      seen.add(o);
      if (o.sport.active && !(Number(o.src.tw.S[o.sport.active]) > 0.5)) {
        active = false;
        blocked.unshift({ hop: `${o.src.id}.${o.sport.name}`, state: o.sport.active });   // in order from the origin
      }
      const up = this.links.find((x) => x.dst === o.src && x.dport.name === o.sport.passthrough);
      if (!up) break;
      o = up;
    }
    return { src: o.src, sport: o.sport, active, blocked };
  }
  /** [field, definition] carried by a link: the origin's out-port fields the receiver reads. */
  fieldsOf(l) {
    const want = l.dport.reads, o = this.origin(l);
    return Object.entries(o.sport.fields || {}).filter(([f]) => !want || want.includes(f));
  }
  /** A link's payload as the receiver sees it: the origin's, gated by every passthrough hop. */
  linkPayload(l) {
    const o = this.origin(l), pl = this.payload(o.src, o.sport);
    if (o.src !== l.src) {
      // as kami engine's link_payload: whether the origin itself sends, and every passthrough hop that cuts it
      pl.origin_active = pl.active;
      if (o.blocked.length) pl.blocked_by = o.blocked;
      pl.via = `${l.src.id}.${l.sport.name}`;
    }
    if (!o.active) pl.active = false;
    return pl;
  }

  copyLinks() {
    const vals = this.links.map((l) => { const o = this.origin(l); return [l.dst, this.fieldsOf(l).map(([f, d]) => [`${l.dport.name}.${f}`, fieldValue(o.src.tw.S, d)])]; });
    for (const [dst, kv] of vals) for (const [k, v] of kv) dst.channel[k] = v;
  }

  resetPhysics(s) {
    const ph = s.tw.phys;
    if (!ph) return;
    ph.reset(); s.tw.jeff = null;
    Object.assign(s.channel, ph.feedback());
  }

  /** One substep of every twin; with physics, the function's joint targets drive MuJoCo, which steps after it. */
  stepAll(list, t, dt) {
    for (const s of list) {
      const tw = s.tw, cv = s.controls(t);
      tw.S = tw.fn.step(tw.S, cv, t, dt);
      const ph = tw.phys;
      if (ph) {
        const jv = tw.jointTargets(cv, null);
        if (tw.jeff) Object.assign(jv, tw.jeff);
        ph.setTargets(jv, ph.when && Object.keys(ph.when).length ? { ...cv, ...tw.S } : null);
        ph.step();
        if (ph.feedsJoints || ph.feedsContacts) Object.assign(s.channel, ph.feedback());
      }
    }
  }

  finishFrame(list) {
    for (const s of list) {
      s.tw.t = this.t;
      s.tw.cv = s.controls(this.t);
      s.tw.ev = s.tw.fn.effects(s.tw.S, s.tw.cv, this.t);
      const ph = s.tw.phys;
      if (ph) {          // joint effects: drive targets, refreshed once per frame; the pose comes from MuJoCo
        s.tw.jeff = {};
        for (const e of s.tw.B.effects) if (e.kind === "joint" && e.target) s.tw.jeff[e.target.split("/").pop()] = Number(s.tw.ev[e.name] ?? 0);
        s.tw.JV = ph.jointValues();
      }
    }
    this.record();
  }

  /** The names a drive or gate expression sees, as kami engine's source_names: the origin source's fields (scaled)
   * and `active` as the link delivers it, cut by any passthrough hop that is not passing (so no power means off
   * also when a box in between cuts it). */
  sourceNames(l) {
    const o = this.origin(l), S = o.src.tw.S;
    const names = Object.fromEntries(Object.entries(o.sport.fields || {}).map(([f, d]) => [f, fieldValue(S, d, 0) || 0]));
    names.active = this.linkPayload(l).active ? 1 : 0;
    return names;
  }

  /** No power means off (SPEC 8.4), as kami engine's apply_gate: while the linked supply does not satisfy `on_when`,
   * the gated control is held at `off`; when power returns it goes back to the user's position. A `latch` (a push
   * button that toggles) is pressed once to switch off. */
  gate(l) {
    const g = l.dport.gate, d = l.dst, cid = g.control;
    if (!d.ctl[cid]) return;
    let on;
    try { on = compileExpr(g.on_when)(this.sourceNames(l)) > 0.5; } catch { on = false; }
    const t = this.t;
    if (g.latch) {
      if (!on) {
        let isOn;
        try { isOn = compileExpr(g.latch)(d.tw.S) > 0.5; } catch { isOn = false; }
        if (isOn && t - (l.gateUser ?? -1e9) > 0.5) { d.keys[cid] = [[t, 1], [t + PRESS, 0]]; l.gateUser = t; }
      }
      return;
    }
    if (!on) {
      if (l.gateUser == null) l.gateUser = d.hold[cid] ?? d.ctl[cid].default;
      d.keys[cid] = [[t, +g.off]]; d.hold[cid] = +g.off;
    } else if (l.gateUser != null) {
      d.keys[cid] = [[t, +l.gateUser]]; d.hold[cid] = +l.gateUser; l.gateUser = null;
    }
  }

  drives() {
    for (const l of this.links) {
      const g = l.dport.gate;
      if (g && !g.script && g.control) this.gate(l);
      if (!l.dport.drive) continue;
      const names = this.sourceNames(l);
      for (const [cid, ex] of Object.entries(l.dport.drive)) {
        const c = l.dst.ctl[cid], lo = Math.min(...c.range), hi = Math.max(...c.range);
        const v = Math.min(Math.max(compileExpr(ex)(names), lo), hi);
        l.dst.keys[cid] = [[this.t, v]]; l.dst.hold[cid] = v;
      }
    }
  }

  /** n frames of every twin in lockstep, substep by substep, links copied before each substep. */
  run(n) {
    const all = [...this.sessions.values()];
    const dt = 1 / (this.fps * this.substeps);
    for (let f = 0; f < n; f++) {
      this.drives();
      let t = this.t;
      for (let k = 0; k < this.substeps; k++) {
        this.copyLinks();
        this.stepAll(all, t, dt);
        t += dt;
      }
      this.frame += 1;
      this.t = this.frame / this.fps;
      this.finishFrame(all);
    }
    for (const s of all) {     // keys in the past: keep the control where they left it
      for (const [k, v] of Object.entries(s.keys)) {
        if (v.length && v[v.length - 1][0] <= this.t) { s.hold[k] = v[v.length - 1][1]; delete s.keys[k]; }
      }
    }
    for (const s of all) s.tw.apply();
    this.paintScreens();
  }

  operating(sess, action, body, extra) {
    const before = sess.states();
    const t0 = this.t;
    body();
    const after = sess.states();
    const changed = [];
    for (const [k, v] of Object.entries(after)) {
      const a = before[k];
      if (Math.abs(v - a) > 1e-12 * Math.max(1, Math.abs(v))) changed.push([k, a, v, Math.abs(v - a) / Math.max(Math.abs(a), Math.abs(v), 1e-12)]);
    }
    changed.sort((x, y) => y[3] - x[3]);
    const out = { object: sess.id, action, t: +this.t.toFixed(9), ...extra, seconds: +(this.t - t0).toFixed(6), changed: {}, readout: sess.readoutBoth() };
    for (const [k, a, v] of changed.slice(0, 40)) out.changed[k] = { from: a, to: v, unit: sess.sid[k]?.unit, desc: sess.sid[k]?.desc };
    const pv = this.portViews(sess);
    if (Object.keys(pv).length) out.ports = pv;
    out.physics = sess.physicsInfo(true);
    return out;
  }

  record() {
    const h = { t: this.t, tw: {} };
    for (const [id, s] of this.sessions) {
      h.tw[id] = { C: { ...s.tw.cv }, X: s.states(), E: { ...s.tw.ev }, ...(s.tw.phys ? { J: s.tw.JV } : {}) };
      if (s.tw.arrFx?.length) {          // the arrays cables and drawn lines read: a copy when they change, else the last one
        const prev = this.history.at(-1)?.tw[id]?.K || {}, K = {};
        for (const { e } of s.tw.arrFx) {
          const k = e.arr.key, v = s.tw.S[k], p = prev[k];
          K[k] = !Array.isArray(v) ? p : p && p.length === v.length && p.every((x, i) => x === v[i]) ? p : v.slice();
        }
        h.tw[id].K = K;
      }
    }
    this.history.push(h);
  }

  // ---- ports
  portRef(ref) {
    const i = String(ref).lastIndexOf(".");
    if (i < 0) throw new InputError(`'${ref}': expected "<object id>.<port>"`);
    const s = this.get(ref.slice(0, i)), p = s.ports[ref.slice(i + 1)];
    if (!p) throw new InputError(`${s.id} has no port '${ref.slice(i + 1)}' (ports: ${Object.keys(s.ports).join(", ") || "none"})`);
    return [s, p];
  }

  connect(from, to) {
    const [src, sport] = this.portRef(from), [dst, dport] = this.portRef(to);
    if (sport.direction !== "out") throw new InputError(`${from} is an ${sport.direction}-port: the source must be an out-port`);
    if (dport.direction !== "in") throw new InputError(`${to} is an ${dport.direction}-port: the receiver must be an in-port`);
    if (sport.kind !== dport.kind) throw new InputError(`kinds differ: ${from} is ${sport.kind}, ${to} is ${dport.kind}`);
    // SPEC 0.6.0 mating (connector, signal standard, fields), as kami engine's twin_connect: a passthrough source is
    // checked with the fields of what reaches its in-port
    const up0 = sport.passthrough ? this.links.find((x) => x.dst === src && x.dport.name === sport.passthrough) : null;
    const [mok, mwhy] = mates(sport, dport, up0 ? Object.keys(this.origin(up0).sport.fields || {}) : null);
    if (!mok) throw new InputError(`${from} cannot feed ${to}: ${mwhy.join("; ")}. Put a utility twin between them (e.g. ${utilityHint(sport, dport)}: docs/SPEC.md 8.3)`);
    if (this.links.some((l) => l.dst === dst && l.dport.name === dport.name)) throw new InputError(`${to} is already connected (twin_disconnect first)`);
    if (src.tw.B.fps !== dst.tw.B.fps || src.tw.B.substeps !== dst.tw.B.substeps) throw new InputError("linked twins must step at the same rate");
    const want = dport.reads;
    // a utility's passthrough out-port carries what reaches its in-port: check the receiver against that origin
    const upl = sport.passthrough ? this.links.find((x) => x.dst === src && x.dport.name === sport.passthrough) : null;
    const osport = upl ? this.origin(upl).sport : sport;
    const fieldMap = Object.entries(osport.fields || {}).filter(([f]) => !want || want.includes(f)).map(([f, d]) => [f, d]);
    // refuse a link the receiver cannot read (rather than fail at every step after it): no common field, or a drive
    // expression naming a field the sender does not send
    const sends = Object.keys(osport.fields || {}), fits = (p) => !p.reads || p.reads.some((f) => sends.includes(f));
    const other = () => Object.values(dst.ports).filter((p) => p !== dport && p.direction === "in" && p.kind === sport.kind && fits(p)).map((p) => `${dst.id}.${p.name}`);
    const why = (m) => { const o = other(); return new InputError(`${from} -> ${to}: ${m} (${from} sends ${sends.join(", ") || "nothing"})${o.length ? `; try ${o.join(" or ")}` : ""}`); };
    if (want && sends.length && !fieldMap.length && !(sport.passthrough && !upl)) throw why(`${to} reads ${want.join(", ")}`);
    const probe = Object.fromEntries([...sends.map((f) => [f, 0]), ["active", 0]]);
    for (const [cid, ex] of Object.entries(dport.drive || {})) {
      try { compileExpr(ex)(probe); } catch (e) { throw why(`its drive of ${cid} (${ex}) cannot be computed: ${e.message || e}`); }
    }
    const l = { src, sport, dst, dport, fieldMap };
    this.links.push(l);
    this.paintScreens();
    return { connected: this.describeLink(l), links: this.links.map((x) => this.describeLink(x)), receiver: this.inView(dst, dport) };
  }

  disconnect(to) {
    const [dst, dport] = this.portRef(to);
    const n = this.links.length;
    this.links = this.links.filter((l) => !(l.dst === dst && l.dport.name === dport.name));
    if (n === this.links.length) throw new InputError(`${to} is not connected`);
    for (const k of Object.keys(dst.channel)) if (k.startsWith(dport.name + ".")) delete dst.channel[k];
    this.paintScreens();
    return { disconnected: to, links: this.links.map((x) => this.describeLink(x)) };
  }

  describeLink(l) {
    return { from: `${l.src.id}.${l.sport.name}`, to: `${l.dst.id}.${l.dport.name}`, kind: l.sport.kind,
      channel: this.fieldsOf(l).map(([f]) => `${l.dport.name}.${f}`), drive: Object.keys(l.dport.drive || {}), peer: null };
  }

  driven(sess) {
    const out = new Set();
    for (const l of this.links) if (l.dst === sess) for (const c of Object.keys(l.dport.drive || {})) out.add(c);
    return out;
  }

  cells(src, arr) {
    const rx = new RegExp(arr.states);
    const out = [];
    for (const s of src.tw.B.states) {
      const m = rx.exec(s.id);
      if (m) out.push([m.slice(1).map(Number), Number(src.tw.S[s.id])]);
    }
    return out;
  }

  payload(src, port) {
    const S = src.tw.S;
    const pl = { from: `${src.id}.${port.name}`, kind: port.kind, carrier: port.carrier || {},
      active: port.active ? Number(S[port.active]) > 0.5 : true,
      fields: Object.fromEntries(Object.entries(port.fields || {}).map(([f, d]) => [f, fieldValue(S, d, NaN)])) };
    if (port.layer_set) pl.layer_set = port.layer_set;
    const arrs = {};
    for (const [k, d] of Object.entries(port.arrays || {})) {
      const cells = this.cells(src, d);
      const a = { shape: d.shape, encoding: d.encoding, count: cells.length,
        nonzero: Object.fromEntries(cells.filter(([, v]) => v).map(([i, v]) => [i.join("_"), v])) };
      if (ENCODINGS[d.encoding]) a.text = ENCODINGS[d.encoding](cells);
      arrs[k] = a;
    }
    if (Object.keys(arrs).length) pl.arrays = arrs;
    return pl;
  }

  inView(dst, port) {
    const links = this.links.filter((l) => l.dst === dst && l.dport.name === port.name);
    const v = { port: port.name, kind: port.kind, direction: "in", linked: links.map((l) => `${l.src.id}.${l.sport.name}`) };
    if (!links.length) { v.receiving = false; v.why = "not connected"; return v; }
    const l = links[0], pl = this.linkPayload(l), S = dst.tw.S, why = [];
    if (!pl.active) {
      const blk = pl.blocked_by || [];
      for (const b of blk) why.push(`${b.hop} is not passing (${b.state} = 0)`);
      if (!(blk.length && pl.origin_active !== false)) why.push(`${pl.from} is not transmitting`);
    }
    const tu = port.tuning;
    if (tu) {
      const want = (pl.carrier || {})[tu.carrier_key || "mhz"], have = Number(S[tu.state]);
      v.tuned = { state: tu.state, value: have, carrier: want, tolerance: tu.tolerance || 0 };
      if (want == null || !Number.isFinite(have) || Math.abs(have - want) > +(tu.tolerance || 0)) why.push(`tuned to ${+have.toPrecision(7)}, the signal is at ${want}`);
    }
    if (port.accept) {
      let ok = false;
      try { ok = !!compileExpr(port.accept)(Object.fromEntries(Object.keys(S).map((k) => [k, Number(S[k])]))); }
      catch (e) { why.push(String(e.message)); }
      if (!ok) why.push(`${port.accept} is false here`);
    }
    v.receiving = !why.length;
    if (why.length) v.why = why.join("; ");
    else {
      v.payload = pl;
      const texts = Object.values(pl.arrays || {}).flatMap((a) => (a.text || []).map((x) => x.text));
      if (texts.length) v.shows = texts;
    }
    return v;
  }

  portViews(sess) {
    const out = {};
    for (const [n, p] of Object.entries(sess.ports)) {
      if (p.direction === "in") {
        if (this.links.some((l) => l.dst === sess && l.dport.name === n)) out[n] = this.inView(sess, p);
      } else {
        const ls = this.links.filter((l) => l.src === sess && l.sport.name === n);
        if (ls.length) { const pl = this.payload(sess, p); out[n] = { port: n, kind: p.kind, direction: "out", active: pl.active, to: ls.map((l) => `${l.dst.id}.${l.dport.name}`), fields: pl.fields }; }
      }
    }
    return out;
  }

  portsInfo(id) {
    const list = id ? [this.get(id)] : [...this.sessions.values()];
    return list.map((s) => ({ object: s.id, fps: s.tw.B.fps, substeps: s.tw.B.substeps, ports: Object.values(s.ports),
      links: this.links.filter((l) => l.src === s || l.dst === s).map((l) => this.describeLink(l)) }));
  }

  // ---- the picture: a receiving rf_video / composite / rgb in-port gets the source's frame on its screen material
  paintScreens() {
    for (const s of this.sessions.values()) {
      for (const p of Object.values(s.ports)) {
        if (p.direction !== "in" || !["rf_video", "composite", "rgb"].includes(p.kind)) continue;
        const scr = (s.screen ||= findScreen(s));
        if (!scr) continue;
        const v = this.inView(s, p);
        const l = this.links.find((x) => x.dst === s && x.dport.name === p.name);
        const o = l && this.origin(l);
        const draw = v.receiving && l && LAYER_SETS[o.sport.layer_set];
        for (const m of scr.mats) {
          if (draw) {
            if (m.emissiveMap !== scr.tex) { m.emissiveMap = scr.tex; m.emissive.setRGB(1, 1, 1); m.needsUpdate = true; }   // emission only: the base stays the dark glass
          } else if (m.emissiveMap === scr.tex) {
            m.emissiveMap = m.userData.origEmissiveMap;
            m.emissive.copy(m.userData.base.emissive); m.needsUpdate = true;
          }
        }
        if (draw) {
          const pl = this.linkPayload(l);
          const arr = Object.values(o.sport.arrays || {})[0];
          LAYER_SETS[o.sport.layer_set](scr.canvas, pl, arr ? this.cells(o.src, arr) : []);
          scr.tex.needsUpdate = true;
        }
      }
    }
  }

  /** The history from frame `from` as per-twin timelines (for filming). */
  timeline(from = 0) {
    const H = this.history.slice(from), out = {};
    for (const [id, s] of this.sessions) {
      const B = s.tw.B, R = { T: H.map((h) => h.t), C: {}, X: {}, E: {} };
      for (const c of B.controls) R.C[c.id] = H.map((h) => h.tw[id]?.C[c.id] ?? c.default);
      for (const st of B.states) R.X[st.id] = H.map((h) => h.tw[id]?.X[st.id] ?? 0);
      for (const e of B.effects) R.E[e.name] = H.map((h) => h.tw[id]?.E[e.name] ?? 0);
      if (s.tw.phys) R.J = H.map((h) => h.tw[id]?.J || s.tw.JV);
      if (s.tw.arrFx?.length) {
        R.K = {};
        for (const { e } of s.tw.arrFx) R.K[e.arr.key] = H.map((h) => h.tw[id]?.K?.[e.arr.key] || s.tw.S[e.arr.key]);
      }
      out[id] = R;
    }
    return out;
  }
}
