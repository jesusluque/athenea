// twin:doc:readout: the twin's own sentences for its state (python format subset: {x:.8g} {m:02.0f}).
function pyfmt(v, spec) {
  const m = /^(0?)(\d*)(?:\.(\d+))?([fgd]?)$/.exec(spec || "");
  if (!m) { return String(v); }
  const [, zero, width, prec, type] = m;
  let out;
  if (type === "f") { out = v.toFixed(+(prec || 6)); }
  else if (type === "g") { out = String(+v.toPrecision(+(prec || 6))); }
  else if (type === "d") { out = String(Math.round(v)); }
  else { out = String(v); }
  if (width) { out = out.padStart(+width, zero ? "0" : " "); }
  return out;
}
export function readout(B, S, lang = "es") {
  const names = Object.keys(S);
  const vals = names.map((k) => Number(S[k]));
  const lines = [], used = new Set();
  for (const r of B.readout || []) {
    let ok = true;
    if (r.if) {
      try { ok = !!new Function(...names, `return (${r.if.replace(/\band\b/g, "&&").replace(/\bor\b/g, "||").replace(/\bnot\b/g, "!")});`)(...vals); }
      catch { ok = false; }
    }
    if (!ok) { continue; }
    const text = (r[lang] || r.en || "").replace(/\{(\w+)(?::([^}]*))?\}/g, (_, k, sp) => { used.add(k); return k in S ? pyfmt(Number(S[k]), sp) : "?"; });
    if (r.state) { used.add(r.state); }
    lines.push(text);
    if (r.stop) { break; }
  }
  return { text: lines.join(" "), used: [...used], lines };
}
