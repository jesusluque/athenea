// The input-script grammar of flexo's twin_runtime.py, in JS: "[t|+dt] press|hold|set|toggle|release|type|wait|key …".
const ALIASES = { "-": "−-", "*": "×*xX", "/": "÷/", ".": "•·.", x: "×", X: "×" };
const STEP_KINDS = ["button", "toggle"];
export const PRESS = 0.15;

export class InputError extends Error {}   // JSON-RPC -32602 in the MCP server

export function findControl(B, word) {
  const cs = B.controls;
  for (const c of cs) if (c.id === word) return c;
  const tests = [(c, w) => c.label === w, (c, w) => c.label.toLowerCase() === w.toLowerCase(),
    (c, w) => c.id.toLowerCase() === w.toLowerCase(),
    (c, w) => ["k" + w.toLowerCase(), "k_" + w.toLowerCase(), "btn_" + w.toLowerCase(), "key_" + w.toLowerCase()].includes(c.id.toLowerCase())];
  for (const test of tests) {
    for (const w of [word, ...(word.length === 1 ? [...(ALIASES[word] || "")] : [])]) {
      for (const c of cs) if (test(c, w)) return c;
    }
  }
  throw new InputError(`no control ${JSON.stringify(word)} in this twin (controls: ${cs.map((c) => c.id).join(", ")})`);
}

/** Script -> {keys: {id: [[t, v]]}, end, log}; `cur` = the controls' current positions. */
export function parseActions(B, text = "", cur0 = null) {
  if (/__|[\u0000-\u0008\u000b\u000c\u000e-\u001f]/.test(text)) throw new InputError("script refused (contains __ or control characters)");
  const keys = {}, log = [];
  const cur = cur0 ? { ...cur0 } : Object.fromEntries(B.controls.map((c) => [c.id, c.default]));
  const st = { cursor: 0, end: 0 };
  const chk = (c, v) => {
    const lo = Math.min(...c.range), hi = Math.max(...c.range);
    if (!(v >= lo - 1e-9 && v <= hi + 1e-9)) throw new InputError(`${c.id}: ${v} is outside its range [${lo}, ${hi}]`);
  };
  const key = (c, t, v) => { chk(c, +v); (keys[c.id] ||= []).push([+t, +v]); cur[c.id] = +v; st.end = Math.max(st.end, +t); };
  const setv = (c, t, v, over = null) => {
    if (STEP_KINDS.includes(c.kind)) { key(c, t, v); return t; }
    const d = over === null ? 0.1 : Math.max(+over, 1e-3);
    key(c, t, cur[c.id]); key(c, t + d, v); return t + d;
  };
  const press = (c, t, d) => {
    const [lo, hi] = c.range; const back = c.kind !== "toggle" ? c.default : lo;
    if (STEP_KINDS.includes(c.kind)) { key(c, t, hi); key(c, t + d, back); return t + d; }
    const t1 = setv(c, t, hi, 0.05); key(c, Math.max(t + d, t1), hi); return setv(c, Math.max(t + d, t1), back, 0.05);
  };
  const act = (t, verb, args) => {
    verb = verb.toLowerCase(); let end;
    if (["press", "hold", "tap"].includes(verb)) {
      const c = findControl(B, args[0]); const d = args.length > 1 ? +args[1] : PRESS;
      end = press(c, t, d); log.push({ t, action: "press", control: c.id, duration: d });
    } else if (verb === "set") {
      const c = findControl(B, args[0]);
      const over = args.length > 3 && args[2].toLowerCase() === "over" ? +args[3] : null;
      end = setv(c, t, +args[1], over); log.push({ t, action: "set", control: c.id, value: +args[1] });
    } else if (verb === "key") {
      const c = findControl(B, args[0]); key(c, t, +args[1]); end = t; log.push({ t, action: "key", control: c.id, value: +args[1] });
    } else if (verb === "release") {
      const c = findControl(B, args[0]); end = setv(c, t, c.default); log.push({ t, action: "release", control: c.id });
    } else if (verb === "toggle") {
      const c = findControl(B, args[0]); const [lo, hi] = c.range;
      const v = cur[c.id] > (lo + hi) / 2 ? lo : hi; end = setv(c, t, v); log.push({ t, action: "toggle", control: c.id, value: v });
    } else if (verb === "type") {
      let gap = PRESS, word = args.join(" ");
      if (args.length > 1 && Number.isFinite(+args[args.length - 1])) { gap = +args[args.length - 1]; word = args.slice(0, -1).join(" "); }
      end = t;
      for (const ch of word.replace(/^["']|["']$/g, "")) {
        if (/\s/.test(ch)) continue;
        const c = findControl(B, ch); end = press(c, end, PRESS) + gap;
        log.push({ t: +(end - gap - PRESS).toFixed(6), action: "press", control: c.id, duration: PRESS });
      }
    } else if (verb === "wait") {
      end = t + (args.length ? +args[0] : 0);
    } else {
      throw new InputError(`unknown action ${JSON.stringify(verb)} (press, hold, set, toggle, release, type, wait, key)`);
    }
    st.cursor = end; st.end = Math.max(st.end, end);
  };
  for (const raw of text.replace(/;/g, "\n").split("\n")) {
    const line = raw.trim().startsWith("type") || raw.includes(" type ") ? raw.trim() : raw.split("#")[0].trim();
    if (!line) continue;
    let w = line.split(/\s+/);
    let t = st.cursor + (log.length ? PRESS : 0);
    if (w[0].startsWith("+") && Number.isFinite(+w[0].slice(1))) { t = st.cursor + +w[0].slice(1); w = w.slice(1); }
    else if (Number.isFinite(+w[0])) { t = +w[0]; w = w.slice(1); }
    if (!w.length) throw new InputError(`no action in line ${JSON.stringify(raw)}`);
    act(t, w[0], w.slice(1));
  }
  for (const k in keys) keys[k].sort((a, b) => a[0] - b[0]);
  return { keys, end: st.end, log, cur };
}
