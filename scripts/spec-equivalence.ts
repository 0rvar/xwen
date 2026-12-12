#!/usr/bin/env bun
// Speculative decoding must be lossless: `--draft` has to emit the same text as
// `--no-draft`, because every drafted token is only committed after the target's
// own forward agrees with it.
//
// Two modes, because they catch different bugs:
//
//   greedy    temperature 0. The sampler takes the argmax and never draws from
//             the RNG, so this checks the verify walk's token selection alone.
//   sampled   temperature > 0 at a fixed seed, with `--draft-p-min 0` and
//             `--draft-pause-margin 0` so every round drafts a full block and
//             nothing pauses into plain decoding. This is the only mode that can
//             catch the spec loop advancing the SAMPLER STREAM a different number
//             of times than the plain loop: one extra or missing draw reroutes
//             every token after it, so a stream bug diverges at the first
//             sampled token rather than somewhere in the middle. Auto-pause is
//             off because with it on, which rounds batch-verify depends on
//             wall-clock timing and a temperature>0 run is not reproducible from
//             a seed at all (see serve/config.rs, `pause_margin`).
//
// Both modes assert the spec path actually RAN. A run that paused into plain
// decoding, or one whose drafter never cleared `p_min`, would otherwise report a
// cheerful OK having exercised no verify or rollback at all.
//
// The known-benign divergence: the verify walk's batched forward over a drafted
// span reassociates its f32 sums differently from the single-token forward the
// plain loop runs, so at a NEAR-TIE the two argmaxes can pick different tokens
// and the texts fork from there. That is the same reassociation the decode
// parity tier's near-tie rule exists to grade (docs/parity.md), not a
// verify-walk bug, and it is why this is a hand-run diagnostic rather than a
// `cargo test` gate. A fork at the very first line in `sampled` mode is the
// opposite: that is the sampler stream, and it is a real bug.
//
// Both drafter kinds are covered, and they are not the same test. A DFlash
// block drafter proposes a whole block out of one forward, so its verify walk
// rolls back a block at a time; an MTP head chains one forward per step and
// feeds itself, so a rollback has to unwind the head's own carried hidden as
// well as the target's KV. The 3.8-27b arm is the only one that exercises the
// second. It was hand-run for the MTP arc's stage B and wired up here in stage
// C (docs/log.md 2026-08-15).
//
// Greedy mode runs the drafted arm under XWEN_VERIFY_ROWWISE=1, the exact arm: a
// verify span is forwarded as one-token decode steps, so every row and every state a
// rollback keeps is plain decode's to the bit, and the drafted text must be
// byte-identical to --no-draft on EVERY checkpoint that drafts, for any accept length.
// That holds the whole round (chain, accept walk, rollback, drafter sync, think budget,
// stops, penalty) to equality. It says nothing about the shipped batched verify's
// arithmetic, which is equal to plain decode only to rounding and is graded apart: on
// Qwen4-35B-A3B by `verify_rows_are_plain_steps_to_rounding_on_the_real_checkpoint`
// and its above-budget twin in src/qwen4exp/mtp.rs, on the others by the parity gate.
// Auto-pause is off in greedy mode, so the rounds and the coverage are the same on
// every run; the text would be equal under any pause pattern.
// Coverage is asserted per checkpoint, over its greedy prompts: rounds that accepted
// all, some and none of a draft all occurred, and on qwen4-35b, whose attention
// selects from 2048 tokens on, at least one round ran past that (its third prompt is
// 3851 tokens for this). --trace records XWEN_PICK_TRACE on both arms and prints the
// top five at the first differing pick, for reading a failure.
//
// Measured 2026-07-29 on the P9 adaptation: see docs/log.md.
//
// Usage:
//   bun scripts/spec-equivalence.ts                     # every model, both modes
//   bun scripts/spec-equivalence.ts --models 27b        # one model
//   bun scripts/spec-equivalence.ts --models 3.8-27b    # the MTP arm alone
//   bun scripts/spec-equivalence.ts --models qwen4-35b --modes greedy
//   bun scripts/spec-equivalence.ts --modes sampled --n 256
//   bun scripts/spec-equivalence.ts --presence-penalty 0   # pin the penalty on both arms

import { mkdirSync, writeFileSync, statSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { join, dirname } from "node:path";
import { DRAFT_PROMPTS } from "./lib/draft-prompts";
import { CHECKPOINTS, officialDrafter, officialModel, rejectUnknownFlags, type ModelSize } from "./hf";

const repo = dirname(import.meta.dir);
const args = process.argv.slice(2);
const opt = (n: string, d: string) => {
  const i = args.indexOf(`--${n}`);
  return i >= 0 && args[i + 1] ? args[i + 1] : d;
};

rejectUnknownFlags("spec-equivalence", args, [
  "models", "modes", "n", "out-dir", "p-min", "presence-penalty", "seed", "temp", "trace",
]);
// A sweep over official checkpoints by alias: $XWEN_MODEL names one model for
// the single-model scripts and would be silently ignored here, so say so.
if (process.env.XWEN_MODEL && !args.includes("--models")) {
  console.error("spec-equivalence: $XWEN_MODEL is set, and this sweep does not read it: pass --models <aliases>, or unset it");
  process.exit(2);
}
const models = opt("models", "27b,35b,3.8-27b,qwen4-35b").split(",");
// The checkpoints whose attention selects past a token budget, and the budget: their
// greedy mode gets a prompt longer than it and must run a round there.
const INDEXER_BUDGET: Record<string, number> = { "qwen4-35b": 2048 };
const LONG_PROMPT_FILE = join(repo, "tests/fixtures/bench-prompts/prefill-4k.txt");
const traceAll = args.includes("--trace");
const modes = opt("modes", "greedy,sampled").split(",");
const nTokens = opt("n", "128");
// One value for every model on purpose, and at or below every shipped floor
// (0.5, 0.3, 0.7 and 0.5 for 27b, 35b, 3.8-27b and qwen4-35b): this is a COVERAGE
// knob, not a fitted default. A
// lower floor drafts longer chains, which is more verify and more rollback per
// run — the opposite of what a sweep wants and exactly what a lossless-ness
// check wants.
const greedyPMin = opt("p-min", "0.3");
const seed = opt("seed", "42");
const temp = opt("temp", "0.8");
// Passthrough for the sampler's presence penalty, mirroring --temp. Unset, both
// arms take the checkpoint's own mode default, which is what ships — and since
// this harness sends a RAW prompt, that is the THINKING default (1.5 on the
// 35B-A3B, 0 elsewhere). Both arms always get the same value: the property under
// test is that drafting is lossless, so the penalty has to be live on both sides
// or the comparison is between two different samplers. Pin it to 0 to reproduce
// the pre-penalty behaviour.
const presencePenalty = args.includes("--presence-penalty")
  ? opt("presence-penalty", "0")
  : null;
const penaltyArgs = presencePenalty === null ? [] : ["--presence-penalty", presencePenalty];
const outDir = opt("out-dir", "/tmp/xwen-spec-equivalence");
mkdirSync(outDir, { recursive: true });

// Shared with scripts/retune-draft.ts: both harnesses have to exercise the same
// two prompt kinds, and the tuning one compares against numbers recorded from
// these exact strings.
const prompts = DRAFT_PROMPTS;

function guardNoModelProcess() {
  // By executable name, never by command line: a shell that is only waiting
  // for the GPU lock mentions a model binary in its arguments and runs none.
  const proc = Bun.spawnSync(["ps", "-axo", "pid=,comm="]);
  const hits = proc.stdout
    .toString()
    .split("\n")
    .filter((l) =>
      /(^|\/|\s)(xwen|logits-dump|spec-verify-bench|parity[-\w]*|llama-(cli|server|bench|eval-callback))$/.test(
        l.trim(),
      ),
    );
  if (hits.length > 0) {
    console.error("ABORT: model process already running:\n" + hits.join("\n"));
    process.exit(1);
  }
}

/// Rebuild before comparing. Without this the script blesses whatever binary
/// happens to be on disk, which after an edit is the PREVIOUS build — an
/// equivalence result for code that is no longer the code.
function buildRelease() {
  console.log("building (release)...");
  const proc = Bun.spawnSync(["cargo", "build", "--release"], {
    cwd: repo,
    stdout: "pipe",
    stderr: "pipe",
  });
  if (proc.exitCode !== 0) {
    console.error("ABORT: cargo build --release failed:\n" + proc.stderr.toString());
    process.exit(1);
  }
  // Belt and braces, since a build can report success without producing a newer
  // binary: verify it is not older than the newest source file.
  const bin = join(repo, "target/release/xwen");
  const binAge = statSync(bin).mtimeMs;
  let newest = 0;
  const walk = (dir: string) => {
    for (const e of readdirSync(dir, { withFileTypes: true })) {
      const full = join(dir, e.name);
      if (e.isDirectory()) walk(full);
      else if (/\.(rs|metal)$/.test(e.name)) newest = Math.max(newest, statSync(full).mtimeMs);
    }
  };
  walk(join(repo, "src"));
  if (newest > binAge) {
    console.error(
      "ABORT: target/release/xwen is older than the newest source file " +
        `(${new Date(binAge).toISOString()} vs ${new Date(newest).toISOString()})`,
    );
    process.exit(1);
  }
}

interface Run {
  /// Generated text: STDOUT only. The stats all go to stderr, so nothing has to
  /// be filtered out of the content — an earlier version stripped lines matching
  /// the stat patterns from both streams, which would silently discard a real
  /// divergence in any generated line that happened to look like one.
  text: string;
  verifyPositions: number | null;
  drafted: number | null;
  paused: number | null;
  /// Speculative rounds by how much of their draft was accepted, and the
  /// furthest cache length one ended at.
  full: number;
  partial: number;
  zero: number;
  deepest: number;
}

interface Pick {
  pick: number;
  top: [number, number | null][];
}

function readTrace(file: string): Pick[] {
  try {
    return readFileSync(file, "utf8").split("\n").filter((l) => l.trim()).map((l) => JSON.parse(l));
  } catch {
    return [];
  }
}

/// Where two greedy runs part ways, and the margin the PLAIN run held there
/// between its own pick and the drafted run's: null when the traces never
/// differ, an unknown margin when the drafted pick is outside plain's twenty.
function gradeFork(plain: Pick[], draft: Pick[]) {
  const n = Math.min(plain.length, draft.length);
  for (let t = 0; t < n; t++) {
    if (plain[t].pick === draft[t].pick) continue;
    const mine = plain[t].top.find(([id]) => id === plain[t].pick)?.[1] ?? null;
    const theirs = plain[t].top.find(([id]) => id === draft[t].pick)?.[1] ?? null;
    const margin = mine !== null && theirs !== null ? mine - theirs : null;
    const five = (p: Pick) => p.top.slice(0, 5).map(([id, v]) => `${id}:${v === null ? "-inf" : v.toFixed(3)}`).join(" ");
    return { t, margin, plain: `pick ${plain[t].pick} [${five(plain[t])}]`, draft: `pick ${draft[t].pick} [${five(draft[t])}]` };
  }
  return null;
}

/// The environment a run gets: the caller's, minus any pick trace it carries
/// (two arms appending to one inherited file would be read as one run), plus
/// this run's own trace when --trace asked for one.
function childEnv(trace: string | undefined, extra: Record<string, string>): Record<string, string> {
  const env: Record<string, string> = {};
  for (const [k, v] of Object.entries(process.env)) {
    if (v !== undefined && k !== "XWEN_PICK_TRACE") env[k] = v;
  }
  env.XWEN_METRICS_TAG = "bench";
  if (trace) env.XWEN_PICK_TRACE = trace;
  return { ...env, ...extra };
}

function generate(
  model: string,
  prompt: string,
  extra: string[],
  file: string,
  trace?: string,
  env: Record<string, string> = {},
): Run {
  if (trace) rmSync(trace, { force: true });
  const proc = Bun.spawnSync(
    [
      join(repo, "target/release/xwen"),
      "generate",
      "--model", model,
      "--prompt", prompt,
      "-n", nTokens,
      "--seed", seed,
      "--stats",
      ...extra,
    ],
    {
      cwd: repo,
      stdin: "ignore",
      // Harness-driven, so the runs stay out of `xwen stats`' default table.
      env: childEnv(trace, env),
      maxBuffer: 64 * 1024 * 1024,
    },
  );
  const out = proc.stdout.toString();
  const err = proc.stderr.toString();
  writeFileSync(file, `=== stdout\n${out}\n=== stderr\n${err}`);
  if (proc.exitCode !== 0) {
    console.error(`ABORT: ${model} exited ${proc.exitCode}; see ${file}`);
    process.exit(1);
  }
  const num = (re: RegExp) => {
    const m = err.match(re);
    return m ? Number(m[1]) : null;
  };
  return {
    text: out,
    verifyPositions: num(/(\d+) verified positions/),
    drafted: num(/spec:.*?, (\d+) drafted/),
    paused: num(/spec:\s+\d+ rounds \((\d+) paused\)/),
    full: num(/accept shapes: (\d+) full/) ?? 0,
    partial: num(/accept shapes: \d+ full, (\d+) partial/) ?? 0,
    zero: num(/accept shapes: \d+ full, \d+ partial, (\d+) zero/) ?? 0,
    deepest: num(/deepest at position (\d+)/) ?? 0,
  };
}

buildRelease();
guardNoModelProcess();

/// Why `model` cannot run here, or null. A checkpoint the default list names
/// and the cache lacks is skipped with a line; one asked for by name is not.
function uncached(model: string): string | null {
  if (!(model in CHECKPOINTS)) return null;
  try {
    officialModel(model as ModelSize);
  } catch (e) {
    return (e as Error).message;
  }
  if (CHECKPOINTS[model as ModelSize].drafter && !officialDrafter(model as ModelSize)) {
    return `its drafter sidecar is not in the Hugging Face cache; run \`xwen fetch --model ${model}\``;
  }
  return null;
}

let failures = 0;
let skipped = 0;
const namedModels = args.includes("--models") || !!process.env.XWEN_MODEL;
for (const model of models) {
  const why = uncached(model);
  if (why && !namedModels) {
    console.log(`SKIPPED   ${model}: ${why}`);
    skipped++;
    continue;
  }
  for (const mode of modes) {
    const specArgs = [
      ...(mode === "greedy"
        ? ["--temp", "0", "--draft", "official", "--draft-p-min", greedyPMin, "--draft-pause-margin", "0"]
        : [
            "--temp", temp,
            "--draft", "official",
            "--draft-p-min", "0",
            "--draft-pause-margin", "0",
          ]),
      ...penaltyArgs,
    ];
    const plainArgs = [
      ...(mode === "greedy" ? ["--temp", "0", "--no-draft"] : ["--temp", temp, "--no-draft"]),
      ...penaltyArgs,
    ];

    const budget = mode === "greedy" ? INDEXER_BUDGET[model] : undefined;
    const runPrompts: Record<string, string> = { ...prompts };
    if (budget !== undefined) {
      runPrompts.long =
        "Here is a document:\n\n" + readFileSync(LONG_PROMPT_FILE, "utf8") +
        "\n\nSummarize the document above in a few paragraphs.";
    }
    const shapes = { full: 0, partial: 0, zero: 0, deepest: 0 };
    for (const [name, prompt] of Object.entries(runPrompts)) {
      const tag = `${model}-${mode}-${name}`;
      const traced = mode === "greedy" && traceAll;
      const plainTrace = traced ? join(outDir, `${tag}-plain.picks.jsonl`) : undefined;
      const draftTrace = traced ? join(outDir, `${tag}-draft.picks.jsonl`) : undefined;
      const plain = generate(model, prompt, plainArgs, join(outDir, `${tag}-plain.txt`), plainTrace);
      const spec = generate(
        model,
        prompt,
        specArgs,
        join(outDir, `${tag}-draft.txt`),
        draftTrace,
        mode === "greedy" ? { XWEN_VERIFY_ROWWISE: "1" } : {},
      );
      shapes.full += spec.full;
      shapes.partial += spec.partial;
      shapes.zero += spec.zero;
      shapes.deepest = Math.max(shapes.deepest, spec.deepest);

      // A comparison that never drafted proves nothing about the verify walk.
      if (!spec.verifyPositions || !spec.drafted) {
        console.log(
          `NO COVERAGE ${tag}: the drafter proposed ${spec.drafted ?? 0} tokens over ` +
            `${spec.verifyPositions ?? 0} verified positions — this run exercised no verify ` +
            "or rollback, so its agreement means nothing",
        );
        failures++;
        continue;
      }
      if (mode === "sampled" && spec.paused) {
        console.log(
          `NO COVERAGE ${tag}: ${spec.paused} rounds paused although auto-pause is disabled`,
        );
        failures++;
        continue;
      }

      if (plain.text === spec.text) {
        console.log(
          `OK        ${tag}: identical (${spec.drafted} drafted, ` +
            `${spec.verifyPositions} verified positions)`,
        );
        continue;
      }
      const fork = traced ? gradeFork(readTrace(plainTrace!), readTrace(draftTrace!)) : null;
      if (fork) {
        const held = fork.margin === null ? "by an unknown margin (the drafted pick is outside its top 20)" : `by ${fork.margin.toFixed(3)}`;
        console.log(`FORK      ${tag}: token ${fork.t}, plain held its pick ${held}`);
        console.log(`  plain: ${fork.plain}`);
        console.log(`  draft: ${fork.draft}`);
      }
      failures++;
      const p = plain.text.split("\n");
      const s = spec.text.split("\n");
      const at = p.findIndex((line, i) => line !== s[i]);
      console.log(`DIVERGED  ${tag}: first difference at line ${at + 1}`);
      console.log(`  plain: ${JSON.stringify(p[at] ?? "")}`);
      console.log(`  draft: ${JSON.stringify(s[at] ?? "")}`);
      if (mode === "sampled" && at <= 0) {
        console.log(
          "  NOTE: diverging on the very first line under a fixed seed points at the sampler " +
            "stream, not a near tie — the spec loop drew a different number of times than plain",
        );
      }
      console.log(`  full outputs under ${outDir}/${tag}-{plain,draft}.txt`);
    }
    // The equality above is only as wide as the rounds it ran: every accept
    // shape must have occurred, and where attention selects past a budget, a
    // round past it.
    if (mode === "greedy") {
      const missing = [
        shapes.full === 0 ? "a fully accepted draft" : "",
        shapes.partial === 0 ? "a partly accepted draft" : "",
        shapes.zero === 0 ? "a fully rejected draft" : "",
        budget !== undefined && shapes.deepest <= budget ? `a round past ${budget} tokens` : "",
      ].filter(Boolean);
      if (missing.length > 0) {
        console.log(`NO COVERAGE ${model}-greedy: no round with ${missing.join(", ")}`);
        failures++;
      } else {
        console.log(
          `COVERAGE  ${model}-greedy: ${shapes.full} full, ${shapes.partial} partial, ${shapes.zero} zero ` +
            `accepts; deepest round ended at position ${shapes.deepest}`,
        );
      }
    }
  }
}

console.log(
  failures === 0
    ? "\nevery comparison passed, and every one of them drafted" +
        (skipped > 0 ? `; ${skipped} checkpoint(s) skipped, not in the cache` : "")
    : `\n${failures} comparison(s) diverged or had no coverage. A greedy divergence is a bug in ` +
        "the round: the drafted arm there runs plain decode's own arithmetic. A sampled one may " +
        "be a near tie",
);
process.exit(failures === 0 ? 0 : 1);
