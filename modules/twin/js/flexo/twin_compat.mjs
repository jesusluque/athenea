// Copyright (c) 2026 Archetype contributors.
//
// The compatibility layer (`twin:compat`, compat_api 1) in JavaScript: the port expression language evaluated with
// Python's semantics (tools/twin_mcp.py expr_check / expr_eval), the names a compat expression sees, and the
// predicates. No Node API in the core: it runs the same in a browser (kami) or QuickJS.
//
//   checkExpr(src)                 -> AST, or throws (the whitelist: numbers, names, + - * / ** %, comparisons,
//                                     and or not, a if c else b, True False, min max abs sqrt log10 clamp lerp)
//   evalExpr(src, names)           -> number (bool -> 1 / 0); division by zero / overflow -> 0, as Python's
//   compatNames(twin, snap)        -> {name: number}: controls, states (shadow controls), joint_<id>
//   predicates(decl, names)        -> {values: {predicate: value}, errors: {predicate: message}}
//
// Under Node, a filter for tools/twin_compat.py's gate:
//   stdin  {decl, twin: {controls: [{id, range, joint}], joints: [{id, range}], effects: [{name, kind, target}]},
//           snaps: [{S, C, E}], names: [{name: number}]}
//   stdout {snaps: [{values, errors}], names: [{values, errors}]}

const FUNCS = {
  min: (...a) => { if (!a.length) { throw new TypeError("min expected at least 1 argument"); } let r = a[0]; for (const x of a.slice(1)) { if (x < r) { r = x; } } return r; },
  max: (...a) => { if (!a.length) { throw new TypeError("max expected at least 1 argument"); } let r = a[0]; for (const x of a.slice(1)) { if (x > r) { r = x; } } return r; },
  abs: (x) => Math.abs(x),
  sqrt: (x) => Math.sqrt(FUNCS.max(x, 0)),
  log10: (x) => Math.log10(FUNCS.max(x, 1e-300)),
  clamp: (x, a, b) => FUNCS.min(FUNCS.max(x, a), b),
  lerp: (a, b, u) => a + (b - a) * u,
};
const ARITY = { abs: 1, sqrt: 1, log10: 1, clamp: 3, lerp: 3 };
const KEYWORDS = new Set(["and", "or", "not", "if", "else", "True", "False"]);
const TOKEN = /\s+|(\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)|([A-Za-z_][A-Za-z0-9_]*)|(\*\*|==|!=|<=|>=|[-+*\/%<>(),])/y;

class ZeroDiv extends Error {}

function tokenize(src) {
  const out = [];
  let at = 0;
  while (at < src.length) {
    TOKEN.lastIndex = at;
    const m = TOKEN.exec(src);
    if (m === null) { throw new SyntaxError(`expression ${JSON.stringify(src)}: character ${JSON.stringify(src[at])} not allowed`); }
    at = TOKEN.lastIndex;
    if (m[1] !== undefined) { out.push({ k: "n", v: Number(m[1]) }); }
    else if (m[2] !== undefined) {
      if (m[2].includes("__")) { throw new SyntaxError(`expression ${JSON.stringify(src)}: name ${m[2]} not allowed`); }
      out.push({ k: KEYWORDS.has(m[2]) ? "k" : "i", v: m[2] });
    } else if (m[3] !== undefined) { out.push({ k: "p", v: m[3] }); }
  }
  out.push({ k: "end", v: "" });
  return out;
}

/** The AST of a whitelisted expression (Python grammar and precedence), or throws. */
export function checkExpr(src) {
  src = String(src);
  const T = tokenize(src);
  let i = 0;
  const peek = () => T[i];
  const is = (k, v) => T[i].k === k && T[i].v === v;
  const eat = (k, v) => { if (!is(k, v)) { throw new SyntaxError(`expression ${JSON.stringify(src)}: expected ${v || k} at token ${i}`); } i++; };
  const CMP = new Set(["<", "<=", ">", ">=", "==", "!="]);

  function expr() {                       // or_test ['if' or_test 'else' expr]
    const a = orTest();
    if (is("k", "if")) { i++; const c = orTest(); eat("k", "else"); const b = expr(); return { t: "if", c, a, b }; }
    return a;
  }
  function orTest() { const v = [andTest()]; while (is("k", "or")) { i++; v.push(andTest()); } return v.length > 1 ? { t: "or", v } : v[0]; }
  function andTest() { const v = [notTest()]; while (is("k", "and")) { i++; v.push(notTest()); } return v.length > 1 ? { t: "and", v } : v[0]; }
  function notTest() { if (is("k", "not")) { i++; return { t: "not", a: notTest() }; } return comparison(); }
  function comparison() {
    const terms = [arith()], ops = [];
    while (peek().k === "p" && CMP.has(peek().v)) { ops.push(T[i++].v); terms.push(arith()); }
    return ops.length ? { t: "cmp", terms, ops } : terms[0];
  }
  function arith() {
    let a = term();
    while (is("p", "+") || is("p", "-")) { const op = T[i++].v; a = { t: "bin", op, a, b: term() }; }
    return a;
  }
  function term() {
    let a = factor();
    while (is("p", "*") || is("p", "/") || is("p", "%")) {
      const op = T[i++].v;
      if (op === "/" && is("p", "/")) { throw new SyntaxError(`expression ${JSON.stringify(src)}: FloorDiv not allowed`); }
      a = { t: "bin", op, a, b: factor() };
    }
    return a;
  }
  function factor() {
    if (is("p", "-") || is("p", "+")) { const op = T[i++].v; return { t: "un", op, a: factor() }; }
    return power();
  }
  function power() {
    const a = atom();
    if (is("p", "**")) { i++; return { t: "bin", op: "**", a, b: factor() }; }
    return a;
  }
  function atom() {
    const tk = T[i];
    if (tk.k === "n") { i++; return { t: "num", v: tk.v }; }
    if (tk.k === "k" && (tk.v === "True" || tk.v === "False")) { i++; return { t: "num", v: tk.v === "True" ? 1 : 0, bool: true }; }
    if (tk.k === "i") {
      i++;
      if (is("p", "(")) {
        if (!(tk.v in FUNCS)) { throw new SyntaxError(`expression ${JSON.stringify(src)}: only ${Object.keys(FUNCS).join(", ")} may be called`); }
        i++;
        const args = [];
        if (!is("p", ")")) { args.push(expr()); while (is("p", ",")) { i++; args.push(expr()); } }
        eat("p", ")");
        return { t: "call", f: tk.v, args };
      }
      return { t: "name", v: tk.v };
    }
    if (is("p", "(")) { i++; const e = expr(); eat("p", ")"); return e; }
    throw new SyntaxError(`expression ${JSON.stringify(src)}: unexpected ${JSON.stringify(tk.v)}`);
  }
  const ast = expr();
  if (peek().k !== "end") { throw new SyntaxError(`expression ${JSON.stringify(src)}: unexpected ${JSON.stringify(peek().v)}`); }
  return ast;
}

const truthy = (x) => x !== 0 && x !== false;        // Python: NaN is true, 0 / 0.0 / False are false
function pymod(a, b) {
  if (b === 0) { throw new ZeroDiv(); }
  let m = a % b;
  if (m !== 0 && ((m < 0) !== (b < 0))) { m += b; }
  return m;
}
function pypow(a, b) {
  if (a === 0 && b < 0) { throw new ZeroDiv(); }
  if (a < 0 && Number.isFinite(b) && !Number.isInteger(b)) { throw new TypeError("negative number to a fractional power (complex)"); }
  const r = Math.pow(a, b);
  if (!Number.isFinite(r) && Number.isFinite(a) && Number.isFinite(b)) { throw new ZeroDiv(); }   // Python: OverflowError -> 0
  return r;
}

function run(n, names) {
  switch (n.t) {
    case "num": return n.v;
    case "name":
      if (!Object.prototype.hasOwnProperty.call(names, n.v)) { throw new ReferenceError(`name '${n.v}' is not defined`); }
      return +names[n.v];
    case "un": { const a = +run(n.a, names); return n.op === "-" ? -a : a; }
    case "not": return truthy(run(n.a, names)) ? 0 : 1;
    case "and": { let v; for (const x of n.v) { v = run(x, names); if (!truthy(v)) { return v; } } return v; }
    case "or": { let v; for (const x of n.v) { v = run(x, names); if (truthy(v)) { return v; } } return v; }
    case "if": return truthy(run(n.c, names)) ? run(n.a, names) : run(n.b, names);
    case "cmp": {
      let a = +run(n.terms[0], names);
      for (let k = 0; k < n.ops.length; k++) {
        const b = +run(n.terms[k + 1], names);
        const o = n.ops[k];
        const ok = o === "<" ? a < b : o === "<=" ? a <= b : o === ">" ? a > b : o === ">=" ? a >= b : o === "==" ? a === b : a !== b;
        if (!ok) { return 0; }
        a = b;
      }
      return 1;
    }
    case "bin": {
      const a = +run(n.a, names), b = +run(n.b, names);
      switch (n.op) {
        case "+": return a + b;
        case "-": return a - b;
        case "*": return a * b;
        case "/": if (b === 0) { throw new ZeroDiv(); } return a / b;
        case "%": return pymod(a, b);
        case "**": return pypow(a, b);
      }
      break;
    }
    case "call": {
      const args = n.args.map((x) => +run(x, names));
      if (ARITY[n.f] !== undefined && args.length !== ARITY[n.f]) { throw new TypeError(`${n.f}() takes ${ARITY[n.f]} arguments`); }
      return FUNCS[n.f](...args);
    }
  }
  throw new Error(`bad node ${n.t}`);
}

const CACHE = new Map();
/** One expression over `names`, as tools/twin_mcp.py expr_eval: a number; ZeroDivision / overflow give 0. */
export function evalExpr(src, names) {
  let ast = CACHE.get(src);
  if (ast === undefined) { ast = checkExpr(src); CACHE.set(src, ast); }
  try {
    return +run(ast, names);
  } catch (e) {
    if (e instanceof ZeroDiv) { return 0; }
    throw e;
  }
}

/** {name: number}: controls, then states (a state shadows a control of the same id), then joint_<id>. */
export function compatNames(twin, snap) {
  const nm = Object.create(null);
  for (const k in snap.C) { nm[k] = +snap.C[k]; }
  for (const k in snap.S) { nm[k] = +snap.S[k]; }
  const jmap = Object.create(null);
  for (const j of twin.joints || []) { jmap[j.id] = j; }
  const jv = new Map();
  for (const c of twin.controls || []) {
    const j = c.joint ? jmap[c.joint] : undefined;
    if (j && j.range) {
      const [lo, hi] = j.range, [r0, r1] = c.range;
      const u = (+snap.C[c.id] - r0) / Math.max(r1 - r0, 1e-9);
      jv.set(j.id, lo + Math.min(Math.max(u, 0), 1) * (hi - lo));
    }
  }
  for (const e of twin.effects || []) {
    if (e.kind === "joint" && e.target) { jv.set(e.target.split("/").pop(), +(snap.E[e.name] ?? 0)); }
  }
  for (const [k, v] of jv) { nm[`joint_${k}`] = v; }
  return nm;
}

const TYPES = { toggled_on: "bool", open: "bool", openness: "float", temperature_c: "float", cooked: "bool",
  burnt: "bool", filled: "bool", fill_liquid: "string", broken: "bool", dirty: "bool", used_up: "bool", on_fire: "bool" };

/** {values, errors} of the declared predicates. A condition holds when its value is > 0.5. */
export function predicates(decl, names) {
  const values = {}, errors = {};
  for (const [name, p] of Object.entries(decl.predicates)) {
    const typ = TYPES[name];
    try {
      if (typ === "string") {
        values[name] = p.else;
        for (const [label, e] of p.cases) { if (evalExpr(e, names) > 0.5) { values[name] = label; break; } }
      } else {
        const v = evalExpr(p.expr, names);
        if (typ === "bool") { values[name] = v > 0.5; }
        else if (name === "openness") { values[name] = Number.isNaN(v) ? null : Math.min(Math.max(v, 0), 1); }
        else { values[name] = Number.isFinite(v) ? v : null; }
      }
    } catch (e) {
      values[name] = null;
      errors[name] = `${e.name}: ${e.message}`;
    }
  }
  return { values, errors };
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
    const out = {
      snaps: (req.snaps || []).map((s) => predicates(req.decl, compatNames(req.twin, s))),
      names: (req.names || []).map((n) => predicates(req.decl, n)),
    };
    process.stdout.write(JSON.stringify(out));
  });
}
