// Port expressions (fab/SCHEMA.md): numbers, names, + - * / ** %, comparisons, and or not, a if c else b,
// min max abs sqrt log10 clamp lerp. Nothing else is callable.
import { InputError } from "./script.js";

const FUNCS = { min: Math.min, max: Math.max, abs: Math.abs, sqrt: (x) => Math.sqrt(Math.max(x, 0)),
  log10: (x) => Math.log10(Math.max(x, 1e-300)), clamp: (x, a, b) => Math.min(Math.max(x, a), b), lerp: (a, b, u) => a + (b - a) * u };
export function compileExpr(src) {
  const toks = [];
  const re = /\s*(?:(\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+)|([A-Za-z_][A-Za-z0-9_.]*)|(\*\*|<=|>=|==|!=|[-+*/%<>(),]))/y;
  let at = 0;
  while (at < src.length) {
    re.lastIndex = at; const m = re.exec(src);
    if (!m) { if (/^\s*$/.test(src.slice(at))) break; throw new InputError(`expression ${JSON.stringify(src)}: cannot read at ${at}`); }
    at = re.lastIndex;
    if (m[1] !== undefined) toks.push(["n", +m[1]]); else if (m[2] !== undefined) toks.push(["i", m[2]]); else toks.push(["p", m[3]]);
  }
  let k = 0;
  const peek = (v) => toks[k] && toks[k][1] === v, eat = (v) => { if (!peek(v)) throw new InputError(`expression ${JSON.stringify(src)}: expected ${v}`); k++; };
  const ifexp = () => { const a = or(); if (peek("if")) { k++; const c = or(); eat("else"); const b = ifexp(); return (e) => (c(e) ? a(e) : b(e)); } return a; };
  const or = () => { let a = and(); while (peek("or")) { k++; const l = a, r = and(); a = (e) => (l(e) || r(e) ? 1 : 0); } return a; };
  const and = () => { let a = not(); while (peek("and")) { k++; const l = a, r = not(); a = (e) => (l(e) && r(e) ? 1 : 0); } return a; };
  const not = () => { if (peek("not")) { k++; const a = not(); return (e) => (a(e) ? 0 : 1); } return cmp(); };
  const OPS = { "<": (a, b) => a < b, "<=": (a, b) => a <= b, ">": (a, b) => a > b, ">=": (a, b) => a >= b, "==": (a, b) => a === b, "!=": (a, b) => a !== b };
  const cmp = () => {
    const first = add(); const parts = [];
    while (toks[k] && OPS[toks[k][1]]) { const op = toks[k++][1]; parts.push([OPS[op], add()]); }
    if (!parts.length) return first;
    return (e) => { let l = first(e); for (const [f, r] of parts) { const rv = r(e); if (!f(l, rv)) return 0; l = rv; } return 1; };
  };
  const add = () => { let a = mul(); while (peek("+") || peek("-")) { const op = toks[k++][1], l = a, r = mul(); a = op === "+" ? (e) => l(e) + r(e) : (e) => l(e) - r(e); } return a; };
  const mul = () => { let a = unary(); while (peek("*") || peek("/") || peek("%")) { const op = toks[k++][1], l = a, r = unary();
    a = op === "*" ? (e) => l(e) * r(e) : op === "/" ? (e) => { const d = r(e); return d === 0 ? 0 : l(e) / d; } : (e) => { const d = r(e); return d === 0 ? 0 : ((l(e) % d) + d) % d; }; } return a; };
  const unary = () => { if (peek("-")) { k++; const a = unary(); return (e) => -a(e); } if (peek("+")) { k++; return unary(); } return pow(); };
  const pow = () => { const a = atom(); if (peek("**")) { k++; const b = unary(); return (e) => Math.pow(a(e), b(e)); } return a; };
  const atom = () => {
    const t = toks[k++];
    if (!t) throw new InputError(`expression ${JSON.stringify(src)}: unexpected end`);
    if (t[0] === "n") return () => t[1];
    if (t[1] === "(") { const a = ifexp(); eat(")"); return a; }
    if (t[0] === "i") {
      if (t[1].includes("__")) throw new InputError(`expression ${JSON.stringify(src)}: name ${t[1]} not allowed`);
      if (t[1] === "True" || t[1] === "true") return () => 1;
      if (t[1] === "False" || t[1] === "false") return () => 0;
      if (peek("(")) {
        const f = FUNCS[t[1]]; if (!f) throw new InputError(`expression ${JSON.stringify(src)}: only ${Object.keys(FUNCS).join(", ")} may be called`);
        k++; const args = []; if (!peek(")")) { args.push(ifexp()); while (peek(",")) { k++; args.push(ifexp()); } } eat(")");
        return (e) => f(...args.map((a) => a(e)));
      }
      const name = t[1];
      return (e) => { if (!(name in e)) throw new Error(`expression ${JSON.stringify(src)}: name ${name} is not defined`); return +e[name]; };
    }
    throw new InputError(`expression ${JSON.stringify(src)}: unexpected ${t[1]}`);
  };
  const f = ifexp();
  if (k !== toks.length) throw new InputError(`expression ${JSON.stringify(src)}: unexpected ${toks[k][1]}`);
  return f;
}
