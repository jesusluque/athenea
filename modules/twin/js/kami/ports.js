// The port mating rules of kami engine's SPEC 0.6.0 (§8.2-8.4), a line-for-line port of flexo's
// tools/ports_standard.py (mates, interfaces_mate, signal_ok, fields_ok, utility_hint), so that kami web and Athenea
// refuse the links kami engine's twin_connect refuses, with the same reasons. Pure JS, no three.js, no file access:
// the registry is web/core/port_registry.js (bin/kami-ports-registry.mjs).
import REG from "./port_registry.js";

const signalsOf = (p) => { const s = p.signal; return typeof s === "string" ? [s] : [...(s || [])]; };
const also = (sig) => new Set([...((REG.signals[sig] || {}).also_accepts || []), sig]);
const isNum = (x) => typeof x === "number" && Number.isFinite(x);
const g = (x) => String(+(+x).toPrecision(6));        // Python's {:g}

/** [ok, why] for two interface ids, in either order. */
export function interfacesMate(a, b) {
  const ia = REG.interfaces[a], ib = REG.interfaces[b];
  if (!ia || !ib) return [false, `unknown interface '${!ia ? a : b}'`];
  if ((ia.mates || []).includes(b) || (ib.mates || []).includes(a)) return [true, "mates"];
  const fam = REG.families[ia.family] || {};
  if (ia.family === ib.family && ia.gender === ib.gender && ["jack", "socket", "receptacle", "female", "terminal"].includes(ia.gender) && fam.patch_cord)
    return [true, `through a standard ${fam.name} cord`];
  return [false, `${a} does not mate ${b}`];
}

/** [ok, why]: the out-port's signal (one of its list) is accepted by the in-port (DC volts, polarity, barrel, cells, tuner). */
export function signalOk(sp, dp) {
  const so = signalsOf(sp), si = signalsOf(dp);
  if (!so.length || !si.length) return [false, "signal missing"];
  const acc = new Set();
  for (const s of si) for (const x of also(s)) acc.add(x);
  const hit = so.filter((s) => acc.has(s));
  if (!hit.length) return [false, `${so.join("/")} is not accepted by an input for ${si.join("/")}`];
  if (hit.includes("dc") && (sp.dc || dp.dc)) {
    const a = sp.dc || {}, b = dp.dc || {};
    if (a.volts != null && b.volts != null) {
      const tol = +(b.tolerance ?? 0.1);
      let va = +a.volts;
      const cs = (sp.cells || {}).count, cd = (dp.cells || {}).count;
      if (cs && typeof cs === "object" && isNum(cd)) va *= cd;          // a battery utility's per-cell volts x the holder's count
      if (Math.abs(va - +b.volts) > tol * +b.volts + 1e-9) return [false, `${g(va)} V DC into a ${b.volts} V input (±${g(tol * 100)} %)`];
    }
    if (a.polarity && b.polarity && a.polarity !== b.polarity) return [false, `polarity ${a.polarity} into a ${b.polarity} input`];
    if (a.size_mm && b.size_mm && JSON.stringify(a.size_mm) !== JSON.stringify(b.size_mm)) return [false, `barrel ${pyNums(a.size_mm)} mm into a ${pyNums(b.size_mm)} mm jack`];
  }
  const ca = (sp.cells || {}).count, cb = (dp.cells || {}).count;   // a count may follow a state ({state: ...}): checked live
  if (isNum(ca) && isNum(cb) && Math.trunc(ca) !== Math.trunc(cb)) return [false, `${ca} cells into a holder for ${cb}`];
  const tun = dp.tuner, car = sp.carrier || {};
  if (tun && isNum(car.mhz) && !(tun.mhz || []).some(([lo, hi]) => lo <= car.mhz && car.mhz <= hi))
    return [false, `carrier ${car.mhz} MHz outside the tuner's ranges`];
  return [true, hit[0]];
}

/** [ok, why]: the receiver reads at least one field the source sends. A passthrough source forwards its upstream's
 * fields (`sfields`, when known). */
export function fieldsOk(sp, dp, sfields = null) {
  const own = Object.keys(sp.fields || {}), want = dp.reads;
  let sent;
  if (sp.passthrough) {
    if (sfields == null) return [true, "reads all (passthrough: the upstream's fields)"];
    sent = new Set([...sfields, ...own]);
  } else sent = new Set(sfields != null ? sfields : own);
  if (want == null) return [true, "reads all"];
  if (!want.length && !sent.size) return [true, "no fields"];
  const common = [...new Set(want)].filter((f) => sent.has(f)).sort();
  if (!common.length) return [false, `reads ${pyList([...want].sort())} but the source sends ${pyList([...sent].sort())}`];
  return [true, `reads ${pyList(common)}`];
}
const pyNums = (a) => `[${a.map((x) => (Number.isInteger(x) && String(x).indexOf(".") < 0 ? String(x) : String(x))).join(", ")}]`;
const pyList = (a) => `[${a.map((x) => `'${x}'`).join(", ")}]`;

/** [ok, reasons] for linking out-port sp to in-port dp: interface, signal, fields. */
export function mates(sp, dp, sfields = null) {
  if (sp.direction !== "out" || dp.direction !== "in") return [false, ["connect an out-port to an in-port"]];
  if (sp.kind !== dp.kind) return [false, [`kinds differ: ${sp.kind} / ${dp.kind}`]];
  if (!sp.interface || !dp.interface) return [true, ["legacy port without interface: not checked"]];
  const [ok1, w1] = interfacesMate(sp.interface, dp.interface), [ok2, w2] = signalOk(sp, dp), [ok3, w3] = fieldsOk(sp, dp, sfields);
  return [ok1 && ok2 && ok3, [w1, w2, w3]];
}

/** The utility twin that would make an impossible link, by convention util_<from>_to_<to>. */
export function utilityHint(sp, dp) {
  const short = (i) => (REG.interfaces[i || ""] || {}).short || "?";
  const a = short(sp.interface), b = short(dp.interface), so = signalsOf(sp), si = signalsOf(dp);
  if (a === b && so.length && si.length && so[0] !== si[0]) return `util_${so[0].replaceAll("_rf", "")}_to_${si[0].replaceAll("_rf", "")}`;
  return `util_${a}_to_${b}`;
}

export const registrySpec = () => `${REG.spec} (registry ${REG.source_sha256.slice(0, 12)})`;
