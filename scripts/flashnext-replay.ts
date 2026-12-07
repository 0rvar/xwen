// Flash-Next correctness check: forced replay against the pinned llama.cpp oracle.
//
// The four-tier parity harness (parity-gate.ts) cannot run on Qwen3.8-Flash-Next
// (ReferenceExperts panics on its 512-expert geometry; docs/parity.md
// "Limitations"), so this checkpoint is graded the decode-tier way with
// llama.cpp standing in for the reference runner: the oracle free-runs greedy
// N steps on each committed fixture, the candidate is teacher-forced along that
// exact trajectory, and its own argmax at every step is compared with the
// oracle's. Method and first results: docs/qwen4exp-parity-2026-08-29.md.
//
// Grading, per fixture (N = 64 steps on Flash-Next, 256 on Qwen4-35B-A3B):
//   - a step AGREES when the candidate's top-1 is the oracle's token;
//   - otherwise it is EXCUSED as a near-tie when EITHER
//       (a) the oracle's own margin over the candidate's pick is below the band
//           (1.0 logit at q8 attention decode, 0.5 otherwise; the decode tier's
//           NEAR_TIE_MARGIN), or
//       (b) `--control` was given and the control arm (the same binary with the
//           change under test switched OFF) holds the oracle's token over the
//           candidate's pick by less than the band. The pre-change engine did
//           not confidently make that decision either, so a flip there is
//           reassociation crossing a boundary, not new math. The 2026-09-05
//           PLE device tail is the recorded case: reversing the summation order
//           of one host f32 dot product reproduced the identical "hard"
//           mismatch (docs/log.md 2026-09-05, gate and conv);
//       or, on Qwen4-35B-A3B only,
//       (c) the oracle's own CPU backend, teacher-forced along the same
//           trajectory, holds the oracle's token over the candidate's pick by
//           less than the band (or prefers the pick outright). llama.cpp does
//           not make that decision the same way on its two backends, so a
//           disagreement there grades the oracle's backend and not xwen. This
//           checkpoint's Q8_0 continuations are near-tie-dense: the CPU
//           backend leaves the Metal trajectory on 23 of 768 steps
//           (2026-12-07);
//   - anything else is a HARD mismatch and fails the fixture;
//   - Flash-Next: more than 8 excused steps fails the fixture (a flood of
//     near-ties is drift);
//   - Qwen4-35B-A3B: there is no fixed cap, because the oracle's own backends
//     exceed 8 on the long fixture. The bar is the CPU witness's count, over
//     all fixtures together: the run fails when xwen leaves the Metal
//     trajectory on more steps than llama.cpp CPU does by over two standard
//     errors of the difference, 2 * sqrt(xwen + cpu). Both counts are printed,
//     so the plain comparison is always in the output;
//   - a non-finite logit anywhere fails the fixture.
//
// A gap is computable only for a token inside a recorded list. Flash-Next's
// lists are the top 5; Qwen4-35B-A3B's are the top 20 on every arm (oracle,
// CPU witness, candidate and control), because its near-tie-dense steps put
// the candidate's pick below fifth place on the oracle often enough to leave a
// step with no gap at all. The rules are the same at either width: a pick
// outside every list has no excuse and is hard.
//
// Flash-Next's grading is rules (a) and (b) and the cap of 8, unchanged.
//
// Usage:
//   bun scripts/flashnext-replay.ts [--control XWEN_PLE_TAIL_CLASSIC=1[,K=V...]]
//                                   [--model flash-next|qwen4-35b|<gguf>]
//                                   [--oracle reference/llama.cpp-qwen4]
//                                   [--dir /tmp/xwen-flashnext-replay]
//                                   [--rebuild-oracle] [--port 18099] [--steps 64]
//                                   [--bin target/release/logits-dump]
//                                   [--candidate XWEN_HC_BF16_PREFILL=1[,K=V...]]
//
// Both qwen4exp checkpoints are graded here, each against its own oracle
// checkout and into its own cache directory: Flash-Next against the main pin
// (reference/llama.cpp), Qwen4-35B-A3B against reference/llama.cpp-qwen4, the
// first revision that reads its merged tensors. --oracle and --dir override
// either; a model given as a path takes the main pin unless --oracle says
// otherwise.
//
// The oracle dumps are cached under --dir and reused while the llama.cpp pin,
// the fixture tokens, the step count and the list width match; --rebuild-oracle
// forces a fresh run. --bin grades another build's logits-dump (a pinned
// baseline) against the same caches. Inherited XWEN_* variables are stripped from every arm so a stray switch
// in the caller's shell cannot grade a path the report does not name; the
// candidate arm is the binary's defaults plus --candidate (an opt-in path
// under test), the control arm adds --control on top.
// Needs the oracle built once (`bash scripts/build-llamacpp.sh`) and exclusive
// use of the GPU: no bench, no serve, no test suite alongside.

import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readdirSync } from "node:fs";
import { join, resolve } from "node:path";
import { modelPath, rejectUnknownFlags, resolveModelRef } from "./hf";

const root = new URL("..", import.meta.url).pathname.replace(/\/$/, "");
const args = process.argv.slice(2);
const flag = (name: string) => args.includes(`--${name}`);
// Both spellings, `--name value` and `--name=value`: the unknown-flag check
// accepts either, so reading only one would run the default and report it as
// what was asked for.
const opt = (name: string, dflt: string) => {
  const joined = args.find((a) => a.startsWith(`--${name}=`));
  if (joined !== undefined) return joined.slice(name.length + 3) || dflt;
  const i = args.indexOf(`--${name}`);
  return i >= 0 && args[i + 1] ? args[i + 1] : dflt;
};
const fail = (msg: string): never => {
  console.error(`flashnext-replay: ${msg}`);
  process.exit(2);
};

rejectUnknownFlags("flashnext-replay", args, ["dir", "steps", "port", "control", "model", "oracle", "rebuild-oracle", "bin", "candidate"]);
const port = Number(opt("port", "18099"));
const envSpec = (name: string) => {
  const env: Record<string, string> = {};
  const spec = opt(name, "");
  for (const kv of spec ? spec.split(",") : []) {
    const eq = kv.indexOf("=");
    if (eq <= 0) fail(`--${name} expects KEY=VALUE, got "${kv}"`);
    env[kv.slice(0, eq)] = kv.slice(eq + 1);
  }
  return env;
};
const control = envSpec("control");
// Switches the CANDIDATE arm runs under, for grading an opt-in path. The
// control arm gets them too, so --control still switches off one thing.
const candidate = envSpec("candidate");
const bin = resolve(root, opt("bin", "target/release/logits-dump"));
if (!existsSync(bin)) fail(`${bin} missing; cargo build --release --bin logits-dump`);

// `--model`, else $XWEN_MODEL, else the cached Flash-Next. Both consumers below
// (logits-dump and llama-server's `-m`) get a PATH: llama-server knows no
// aliases. The fixtures are token ids of the vocabulary the qwen4exp
// checkpoints share, so any other registry checkpoint is refused by name; a
// path is the operator's word that the file is a qwen4exp build.
// Each checkpoint also names its fixtures, which hold ids from ITS tokenizer
// (the two share an id space and split a minority of words differently), and
// whether the oracle's CPU backend is run as a second witness.
type Checkpoint = { oracle: string; dir: string; fixtures: string; ids: Record<string, string> | null; cpuWitness: boolean; steps: number; topN: number };
const QWEN4EXP: Record<string, Checkpoint> = {
  "flash-next": {
    oracle: "reference/llama.cpp",
    dir: "/tmp/xwen-flashnext-replay",
    fixtures: "tests/fixtures/parity-prompts.json",
    ids: null,
    cpuWitness: false,
    steps: 64,
    topN: 5,
  },
  "qwen4-35b": {
    oracle: "reference/llama.cpp-qwen4",
    dir: "/tmp/xwen-qwen4-replay",
    fixtures: "tests/fixtures/qwen4-prompts.json",
    ids: { "code-short": "parity-code-short", "text-mixed": "parity-text-mixed", "long-mixed": "parity-long-mixed" },
    cpuWitness: true,
    steps: 256,
    topN: 20,
  },
};
const { model, checkpoint } = (() => {
  try {
    const ref = resolveModelRef(opt("model", ""), "flash-next");
    if (ref.kind === "registry" && !(ref.size in QWEN4EXP)) {
      return fail(`this replay grades the qwen4exp checkpoints (${Object.keys(QWEN4EXP).join(", ")}), not ${ref.size}; name one of them or pass a path to a qwen4exp GGUF`);
    }
    return { model: modelPath(ref), checkpoint: QWEN4EXP[ref.kind === "registry" ? ref.size : "flash-next"] };
  } catch (e) {
    return fail((e as Error).message);
  }
})();
const steps = Number(opt("steps", String(checkpoint.steps)));
const topN = checkpoint.topN;
// A dump written before the width was recorded holds the top 5.
const widthOf = (j: { oracleProvenance?: Record<string, unknown> }) => Number(j.oracleProvenance?.topN ?? 5);
const dir = opt("dir", checkpoint.dir);
const oracleDir = resolve(root, opt("oracle", checkpoint.oracle));
const oracleBin = join(oracleDir, "build/bin/llama-server");
if (!existsSync(oracleBin)) fail(`${oracleBin} missing; bash scripts/build-llamacpp.sh ${oracleDir}`);

// Every arm runs on a clean environment: no inherited kernel switch, no profiler.
const baseEnv: Record<string, string> = {};
for (const [k, v] of Object.entries(process.env)) {
  if (v !== undefined && !k.startsWith("XWEN_")) baseEnv[k] = v;
}
// Set after the XWEN_ strip, which is what every other var here is subject to.
// logits-dump writes no metrics record today, so this changes nothing now; it
// is here so that a replay run can never reach the history as real use.
baseEnv.XWEN_METRICS_TAG = "bench";

async function run(cmd: string[], env = baseEnv): Promise<string> {
  const p = Bun.spawn(cmd, { cwd: root, env, stdout: "pipe", stderr: "pipe" });
  const [out, err, code] = await Promise.all([new Response(p.stdout).text(), new Response(p.stderr).text(), p.exited]);
  if (code !== 0) fail(`${cmd.join(" ")} exited ${code}\n${err.slice(-2000)}`);
  return (out + err).trim();
}
const sha256 = async (path: string) =>
  createHash("sha256").update(new Uint8Array(await Bun.file(path).arrayBuffer())).digest("hex");

const pin = await run(["git", "-C", oracleDir, "rev-parse", "HEAD"]);
const oracleVersion = await run([oracleBin, "--version"]);
if (!oracleVersion.includes(pin.slice(0, 7))) fail(`llama-server version "${oracleVersion}" is not the pinned ${pin.slice(0, 7)}; rebuild the oracle`);
const fixturesPath = join(root, checkpoint.fixtures);
const fixtures: { id: string; tokens: number[] }[] = await (async () => {
  const all: { id: string; tokens?: number[]; ids?: number[] }[] = (await Bun.file(fixturesPath).json()).prompts;
  if (!checkpoint.ids) return all.map((f) => ({ id: f.id, tokens: f.tokens! }));
  return Object.entries(checkpoint.ids).map(([id, name]) => {
    const f = all.find((x) => x.id === name) ?? fail(`${fixturesPath} has no prompt ${name}`);
    return { id, tokens: (f.ids ?? f.tokens)! };
  });
})();
mkdirSync(dir, { recursive: true });

// ------------------------------------------------------------------ oracle

type Step = { token: number; top1: [number, number]; top2: [number, number]; top5: [number, number][] };
type OracleDump = { kind: "greedy"; model: string; tokens: number[]; steps: Step[]; oracleProvenance: Record<string, unknown> };

async function cachedOracle(id: string, tokens: number[]): Promise<OracleDump | null> {
  const path = join(dir, `${id}.oracle.json`);
  if (!existsSync(path)) return null;
  try {
    const j = (await Bun.file(path).json()) as OracleDump;
    const ok =
      j.kind === "greedy" &&
      j.model === model &&
      j.steps?.length === steps &&
      JSON.stringify(j.tokens) === JSON.stringify(tokens) &&
      widthOf(j) === topN &&
      j.oracleProvenance?.oraclePin === pin;
    return ok ? j : null;
  } catch {
    return null;
  }
}

// `forced` set: the CPU witness, teacher-forced along the Metal oracle's
// trajectory and recording its own list at each step. Unset: the oracle
// itself, free-running greedy on Metal. Both keep the checkpoint's width.
async function buildOracles(missing: { id: string; tokens: number[] }[], forced: Map<string, number[]> | null = null) {
  try {
    await fetch(`http://127.0.0.1:${port}/health`, { signal: AbortSignal.timeout(500) });
    fail(`port ${port} already answers; another server is up`);
  } catch (e) {
    if (String(e).includes("already answers")) throw e;
  }
  const server = Bun.spawn([oracleBin, "-m", model, "-ngl", forced ? "0" : "999", "-c", "4096", "--parallel", "1", "--host", "127.0.0.1", "--port", String(port)], {
    cwd: root,
    env: baseEnv,
    stdout: Bun.file(join(dir, "oracle.stdout")),
    stderr: Bun.file(join(dir, "oracle.stderr")),
  });
  const stop = async () => {
    server.kill("SIGTERM");
    await server.exited;
  };
  process.on("SIGINT", () => void stop().then(() => process.exit(130)));
  try {
    let ready = false;
    for (let i = 0; i < 300 && !ready; i++) {
      if (server.exitCode !== null) fail("llama-server exited during startup; see oracle.stderr");
      try {
        ready = (await fetch(`http://127.0.0.1:${port}/health`, { signal: AbortSignal.timeout(1000) })).ok;
      } catch {}
      if (!ready) await Bun.sleep(1000);
    }
    if (!ready) fail("llama-server did not become healthy in 300 s");
    for (const f of missing) {
      const tokens = [...f.tokens];
      const out: Step[] = [];
      for (let i = 0; i < steps; i++) {
        const body = {
          prompt: [...tokens],
          n_predict: 1,
          temperature: 0,
          top_k: 1,
          seed: 0,
          cache_prompt: i > 0,
          return_tokens: true,
          n_probs: Math.max(20, topN),
          post_sampling_probs: false,
          ignore_eos: false,
          repeat_penalty: 1,
        };
        const r = await fetch(`http://127.0.0.1:${port}/completion`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
          signal: AbortSignal.timeout(300_000),
        });
        if (!r.ok) fail(`oracle ${f.id} step ${i}: ${await r.text()}`);
        const probs = (await r.json()).completion_probabilities;
        if (probs?.length !== 1) fail(`oracle ${f.id} step ${i}: expected one probability row`);
        const top: [number, number][] = probs[0].top_logprobs.map((p: any) => [p.id, p.logprob]);
        top.sort((a, b) => b[1] - a[1]);
        if (top.length < topN || !top.every((p) => Number.isInteger(p[0]) && Number.isFinite(p[1]))) fail(`oracle ${f.id} step ${i}: bad probabilities`);
        const next = forced ? forced.get(f.id)![i] : top[0][0];
        out.push({ token: next, top1: top[0], top2: top[1], top5: forced ? top.slice(0, Math.max(20, topN)) : top.slice(0, topN) });
        tokens.push(next);
      }
      const dump = {
        kind: forced ? "cpu-witness" : "greedy",
        model,
        tokens: f.tokens,
        steps: out,
        oracleProvenance: { oraclePin: pin, oracleVersion, oracleSha256: await sha256(oracleBin), date: new Date().toISOString(), steps, topN },
      };
      await Bun.write(join(dir, `${f.id}.${forced ? "oraclecpu" : "oracle"}.json`), JSON.stringify(dump));
      console.log(JSON.stringify({ fixture: f.id, [forced ? "cpuWitness" : "oracle"]: "built", steps }));
    }
  } finally {
    await stop();
  }
}

const missing: { id: string; tokens: number[] }[] = [];
// --rebuild-oracle decides what is built, never what is read back afterwards.
for (const f of fixtures) if (flag("rebuild-oracle") || !(await cachedOracle(f.id, f.tokens))) missing.push(f);
if (missing.length) await buildOracles(missing);
else console.log(JSON.stringify({ oracle: "reused", pin: pin.slice(0, 7), fixtures: fixtures.map((f) => f.id) }));

// The CPU witness is valid for exactly one Metal trajectory, so it is rebuilt
// whenever the oracle dump it was forced along was.
async function cachedWitness(id: string, oracle: OracleDump): Promise<OracleDump | null> {
  const path = join(dir, `${id}.oraclecpu.json`);
  if (!existsSync(path)) return null;
  try {
    const j = (await Bun.file(path).json()) as OracleDump & { kind: string };
    const ok =
      j.kind === "cpu-witness" &&
      j.model === model &&
      j.steps?.length === steps &&
      JSON.stringify(j.tokens) === JSON.stringify(oracle.tokens) &&
      j.steps.every((st, i) => st.token === oracle.steps[i].token) &&
      widthOf(j) === topN &&
      j.oracleProvenance?.oraclePin === pin;
    return ok ? j : null;
  } catch {
    return null;
  }
}
if (checkpoint.cpuWitness) {
  const forced = new Map<string, number[]>();
  const todo: { id: string; tokens: number[] }[] = [];
  for (const f of fixtures) {
    const oracle = (await cachedOracle(f.id, f.tokens))!;
    if (!flag("rebuild-oracle") && (await cachedWitness(f.id, oracle))) continue;
    forced.set(f.id, oracle.steps.map((st) => st.token));
    todo.push(f);
  }
  if (todo.length) await buildOracles(todo, forced);
}

// ---------------------------------------------------------------- replays

type ReplayStep = { forced_token: number; top1: [number, number]; top5: [number, number][]; l2: number; nonfinite: number };
type ReplayDump = { kind: "replay"; tokens: number[]; steps: ReplayStep[]; provenance: Record<string, unknown> };

async function replay(id: string, arm: string, env: Record<string, string>): Promise<ReplayDump> {
  const out = join(dir, `${id}.${arm}.json`);
  const width = topN === 5 ? [] : ["--top-n", String(topN)];
  await run([bin, "--model", model, "--moe-impl", "fused", "--replay", join(dir, `${id}.oracle.json`), "--output", out, ...width], env);
  const d = (await Bun.file(out).json()) as ReplayDump;
  if (d.kind !== "replay" || d.steps.length !== steps) fail(`${id}/${arm}: bad replay dump`);
  if (!d.steps.every((st) => st.top5.length === topN)) fail(`${id}/${arm}: the replay dump does not hold the top ${topN} at every step`);
  return d;
}

const candidateEnv = { ...baseEnv, ...candidate };
const controlEnv = { ...baseEnv, ...candidate, ...control };
const hasControl = Object.keys(control).length > 0;
const binarySha = await sha256(bin);
const grades: any[] = [];

for (const f of fixtures) {
  const oracle = (await cachedOracle(f.id, f.tokens))!;
  const witness = checkpoint.cpuWitness ? (await cachedWitness(f.id, oracle))! : null;
  const witnessLeaves = witness ? witness.steps.filter((st, i) => st.top1[0] !== oracle.steps[i].token).length : 0;
  // Flash-Next's fixed cap; with a CPU witness the count is judged over the
  // whole run instead, below.
  const cap = witness ? null : 8;
  const cand = await replay(f.id, "candidate", candidateEnv);
  const ctrl = hasControl ? await replay(f.id, "control", controlEnv) : null;
  if (JSON.stringify(cand.tokens) !== JSON.stringify(oracle.tokens)) fail(`${f.id}: candidate prompt differs from the oracle's`);
  const band = cand.provenance.attn_decode === "q8" ? 1.0 : 0.5;
  let agree = 0;
  const excused: any[] = [];
  const hard: any[] = [];
  let winnerChangesVsControl = 0;
  let maxCommonLogitDeltaVsControl = 0;
  for (let i = 0; i < steps; i++) {
    const o = oracle.steps[i];
    const c = cand.steps[i];
    if (c.forced_token !== o.token) fail(`${f.id} step ${i}: forced trajectory diverged`);
    if (c.nonfinite !== 0 || !Number.isFinite(c.l2) || !c.top5.every((x) => Number.isFinite(x[1]))) hard.push({ step: i, reason: "non-finite" });
    if (ctrl) {
      const k = ctrl.steps[i];
      if (k.top1[0] !== c.top1[0]) winnerChangesVsControl++;
      for (const [tok, v] of c.top5) {
        const kv = k.top5.find((x) => x[0] === tok);
        if (kv) maxCommonLogitDeltaVsControl = Math.max(maxCommonLogitDeltaVsControl, Math.abs(v - kv[1]));
      }
    }
    if (c.top1[0] === o.token) {
      agree++;
      continue;
    }
    const pick = c.top1[0];
    const inOracle = o.top5.find((x) => x[0] === pick);
    const oracleGap = inOracle ? o.top1[1] - inOracle[1] : null;
    let controlGap: number | null = null;
    if (ctrl) {
      const k = ctrl.steps[i];
      const kOracle = k.top5.find((x) => x[0] === o.token);
      const kPick = k.top5.find((x) => x[0] === pick);
      if (kOracle && kPick) controlGap = kOracle[1] - kPick[1];
    }
    let witnessGap: number | null = null;
    if (witness) {
      const w = witness.steps[i];
      const wOracle = w.top5.find((x) => x[0] === o.token);
      const wPick = w.top5.find((x) => x[0] === pick);
      if (wOracle && wPick) witnessGap = wOracle[1] - wPick[1];
    }
    const row = { step: i, oracle: o.token, candidate: pick, oracleGap, controlGap, witnessGap };
    if (oracleGap !== null && oracleGap < band) excused.push({ ...row, by: "oracle near-tie" });
    else if (controlGap !== null && controlGap < band) excused.push({ ...row, by: "engine near-tie" });
    else if (witnessGap !== null && witnessGap < band) excused.push({ ...row, by: "oracle backends differ" });
    else hard.push({ ...row, reason: "hard mismatch" });
  }
  if (cap !== null && excused.length > cap) hard.push({ reason: "near-tie cap exceeded", excused: excused.length, cap });
  const grade = {
    fixture: f.id,
    promptTokens: f.tokens.length,
    steps,
    band,
    topN,
    agree,
    excused,
    excuseCap: cap,
    cpuWitnessLeaves: witness ? witnessLeaves : null,
    hard,
    passed: hard.length === 0,
    vsControl: ctrl ? { winnerChanges: winnerChangesVsControl, maxCommonLogitDelta: +maxCommonLogitDeltaVsControl.toFixed(4) } : null,
    candidateProvenance: cand.provenance,
  };
  grades.push(grade);
  console.log(
    JSON.stringify({
      fixture: f.id,
      agree: `${agree}/${steps}`,
      excused: excused.map((e) => {
        const [tag, gap] = e.by === "oracle near-tie" ? ["o", e.oracleGap] : e.by === "engine near-tie" ? ["e", e.controlGap] : ["w", e.witnessGap];
        return `${e.step}:${tag}${gap.toFixed(3)}`;
      }),
      ...(witness ? { cpuWitnessLeaves: witnessLeaves } : {}),
      hard: hard.map((h) => h.step ?? h.reason),
      passed: grade.passed,
    }),
  );
}

// The witness bar: xwen's distance from llama.cpp Metal against llama.cpp
// CPU's, as counts of steps off the trajectory over every fixture.
const spread = checkpoint.cpuWitness
  ? (() => {
      const xwen = grades.reduce((n, g) => n + (g.steps - g.agree), 0);
      const cpu = grades.reduce((n, g) => n + g.cpuWitnessLeaves, 0);
      const allowance = 2 * Math.sqrt(xwen + cpu);
      return { xwenOffTrajectory: xwen, cpuOffTrajectory: cpu, allowance: +allowance.toFixed(1), passed: xwen <= cpu + allowance };
    })()
  : null;
if (spread) console.log(JSON.stringify({ spread }));
const report = {
  date: new Date().toISOString(),
  repoHead: await run(["git", "rev-parse", "HEAD"]),
  repoDirty: (await run(["git", "status", "--porcelain"])) !== "",
  model,
  oraclePin: pin,
  candidate: { binary: bin, sha256: binarySha, env: candidate },
  control: hasControl ? control : null,
  spread,
  grades,
};
await Bun.write(join(dir, "grades.json"), JSON.stringify(report, null, 2));
const passed = grades.every((g) => g.passed) && (spread?.passed ?? true);
console.log(`${passed ? "PASS" : "FAIL"}: ${grades.map((g) => `${g.fixture} ${g.agree}/${steps} (${g.excused.length} excused, ${g.hard.length} hard)`).join("; ")} -> ${join(dir, "grades.json")}`);
process.exit(passed ? 0 : 1);
