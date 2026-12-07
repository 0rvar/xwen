// Per-position comparison of two [n_tokens, n_vocab] f32 logit dumps.
//
//   bun scripts/qwen4-logits-compare.ts <a-prefix> <b-prefix> [--split 2048,..] [--vocab N] [--label s]
//
// `logits-dump --all-positions` and `llama-logits-all` write the same layout, row-major
// little-endian f32 in `<prefix>.f32`, so either side can be either tool. A is the
// reference: KL is KL(A || B), the margin of a mismatch is A's margin over B's pick, and
// the top-10 distance is over A's ten highest tokens.
//
// The dumps are read one row at a time, so a 3851-token dump (3.8 GB a side) needs no
// more memory than two rows. `--split` reports the rows in ranges cut at the given
// positions; `--split 2048` is the form that separates Qwen4-35B-A3B's positions below
// the QSA indexer's budget from the ones above it. `--vocab` defaults to 248320.
//
// Prints one JSON line per range:
//   positions   rows in the range
//   agree       rows where both argmaxes are the same token
//   nearTie     mismatches where A held its token by under 1.0 logit
//   hard        mismatches past that margin, with the first twelve as [position, margin]
//   meanKL, maxKL         KL(A || B) in nats over the full vocabulary
//   meanTop10, maxTop10   mean absolute log-probability difference over A's top ten
//   nonfinite   logits that are NaN or infinite on either side
//
// The commands that make the two dumps are in docs/parity.md, "The Qwen4 track".
import { openSync, readSync, fstatSync } from "node:fs";

const args = process.argv.slice(2);
const opt = (name: string, fallback: string) => {
  const i = args.indexOf(`--${name}`);
  return i >= 0 ? args[i + 1] : fallback;
};
const [a, b] = args;
if (!a || !b || a.startsWith("--") || b.startsWith("--")) {
  console.error("usage: bun scripts/qwen4-logits-compare.ts <a-prefix> <b-prefix> [--split 2048,..] [--vocab N] [--label s]");
  process.exit(2);
}
const V = Number(opt("vocab", "248320"));
const splits = opt("split", "").split(",").filter(Boolean).map(Number);
const HARD_MARGIN = 1.0;

const fa = openSync(`${a}.f32`, "r");
const fb = openSync(`${b}.f32`, "r");
const T = fstatSync(fa).size / (V * 4);
if (!Number.isInteger(T) || fstatSync(fb).size !== T * V * 4) {
  throw new Error(`shape mismatch: ${a}.f32 is ${fstatSync(fa).size} bytes, ${b}.f32 is ${fstatSync(fb).size}, vocab ${V}`);
}

const bounds = [0, ...splits.filter((s) => s > 0 && s < T).sort((x, y) => x - y), T];
const empty = () => ({
  n: 0, agree: 0, near: 0, hard: 0, sumKl: 0, maxKl: 0, sumD: 0, maxD: 0, nonfinite: 0,
  hardList: [] as [number, number][],
});
const ranges = bounds.slice(0, -1).map(() => empty());

const ba = Buffer.alloc(V * 4);
const bb = Buffer.alloc(V * 4);
const ra = new Float32Array(ba.buffer, ba.byteOffset, V);
const rb = new Float32Array(bb.buffer, bb.byteOffset, V);

for (let t = 0; t < T; t++) {
  readSync(fa, ba, 0, V * 4, t * V * 4);
  readSync(fb, bb, 0, V * 4, t * V * 4);

  let ia = 0, ib = 0, ma = -Infinity, mb = -Infinity, bad = 0;
  for (let i = 0; i < V; i++) {
    const x = ra[i], y = rb[i];
    if (!Number.isFinite(x) || !Number.isFinite(y)) bad++;
    if (x > ma) { ma = x; ia = i; }
    if (y > mb) { mb = y; ib = i; }
  }

  // Log-partition of each row, shifted by its maximum.
  let za = 0, zb = 0;
  for (let i = 0; i < V; i++) { za += Math.exp(ra[i] - ma); zb += Math.exp(rb[i] - mb); }
  const la = ma + Math.log(za), lb = mb + Math.log(zb);

  // KL(A || B). Terms below e^-27 of probability are under f64 resolution of the sum.
  let kl = 0;
  const top: number[] = [];
  for (let i = 0; i < V; i++) {
    const lp = ra[i] - la;
    if (lp > -27) kl += Math.exp(lp) * (lp - (rb[i] - lb));
    if (ra[i] > ma - 12) top.push(i);
  }
  top.sort((p, q) => ra[q] - ra[p]);
  const k = Math.min(10, top.length);
  let d = 0;
  for (let j = 0; j < k; j++) d += Math.abs((ra[top[j]] - la) - (rb[top[j]] - lb));
  d /= k;

  const r = ranges[bounds.findIndex((_, i) => t >= bounds[i] && t < bounds[i + 1])];
  r.n++;
  r.sumKl += kl; r.maxKl = Math.max(r.maxKl, kl);
  r.sumD += d; r.maxD = Math.max(r.maxD, d);
  r.nonfinite += bad;
  if (ia === ib) r.agree++;
  else {
    const margin = ra[ia] - ra[ib];
    if (margin < HARD_MARGIN) r.near++;
    else { r.hard++; r.hardList.push([t, +margin.toFixed(2)]); }
  }
}

ranges.forEach((r, i) => console.log(JSON.stringify({
  label: opt("label", ""),
  range: `${bounds[i]}..${bounds[i + 1]}`,
  positions: r.n,
  agree: r.agree,
  agreeFrac: +(r.agree / r.n).toFixed(4),
  nearTie: r.near,
  hard: r.hard,
  meanKL: +(r.sumKl / r.n).toFixed(5),
  maxKL: +r.maxKl.toFixed(3),
  meanTop10: +(r.sumD / r.n).toFixed(4),
  maxTop10: +r.maxD.toFixed(3),
  nonfinite: r.nonfinite,
  hardList: r.hardList.slice(0, 12),
})));
