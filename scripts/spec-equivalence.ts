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
// What a batched verify can differ by: its forward over a drafted span reassociates
// its f32 sums differently from the single-token forward the plain loop runs, so at a
// NEAR-TIE the two argmaxes can pick different tokens and the texts fork from there.
// That is the reassociation the decode parity tier's near-tie rule grades
// (docs/parity.md), and it is why the batch arm is a separate run from the exact arm
// and why this is a hand-run check rather than a `cargo test`. A fork on the exact
// arm, or at the very first line in `sampled` mode, is the opposite: a real bug.
//
// Both drafter kinds are covered, and they are not the same test. A DFlash
// block drafter proposes a whole block out of one forward, so its verify walk
// rolls back a block at a time; an MTP head chains one forward per step and
// feeds itself, so a rollback has to unwind the head's own carried hidden as
// well as the target's KV. The 3.8-27b arm is the only one that exercises the
// second. It was hand-run for the MTP arc's stage B and wired up here in stage
// C (docs/log.md 2026-08-15).
//
// Greedy mode runs the drafted side twice, once per verify arm, and says in the run's
// own stats which arm forwarded the spans.
//
// The EXACT arm (XWEN_VERIFY_ROWWISE=1) forwards a verify span as one-token decode
// steps, so every row and every state a rollback keeps is plain decode's to the bit,
// and the drafted text must be byte-identical to --no-draft on EVERY checkpoint that
// drafts, for any accept length. That holds the whole round (chain, accept walk,
// rollback, drafter sync, think budget, stops, penalty) to equality.
//
// The BATCH arm is what ships: the span in one forward, equal to plain decode only to
// rounding. It is gated on every checkpoint with one excuse, the replay gate's band: a
// run that parts from plain decode passes when plain held its pick over the batch
// arm's at the first differing token by less than 0.5 logit, and fails at or above
// that, or when the margin cannot be read. An excused run prints its fork and the
// margin, and the last line counts them; there is no cap on the count. A near-tie
// router pick moves a logit by tenths on Qwen4-35B-A3B, so its batched text parts on
// rounding alone; its batched arithmetic is also graded row by row, by
// `verify_rows_are_plain_steps_to_rounding_on_the_real_checkpoint` and its long-text
// twins in src/qwen4exp/mtp.rs.
//
// Sampled mode runs under the exact arm, where it checks the sampler stream: a
// difference is almost always a draw too many or too few. Not always: a verified row's
// probabilities are computed on the host and plain decode's on the device, the two
// softmaxes are not bitwise equal, and a draw landing within a last place of a
// cumulative boundary can pick a neighbour. So a sampled divergence prints each run's
// probability for both picks at the fork: equal rows mean the stream slipped, rows that
// differ in the last place mean the boundary case.
//
// Auto-pause is off in both modes, so the rounds and the coverage are the same on
// every run; the text would be equal under any pause pattern.
// Coverage is asserted per checkpoint and per verify arm, over its greedy prompts:
// rounds that accepted all, some and none of a draft all occurred, and on qwen4-35b,
// whose attention selects from 2048 tokens on, at least one round ran past that (its
// third prompt is 3851 tokens for this). Every run records XWEN_PICK_TRACE, and the
// comparison is over the picked token ids, not only the text: two runs whose ids
// differ can print the same text (two stop tokens both render nothing), so equal
// text with unequal picks is a divergence, and a run whose trace cannot be read
// fails. A divergence prints the top five at the first differing pick.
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
import { CHECKPOINTS, officialDrafter, officialModel, parseModelRef, rejectUnknownFlags, type ModelSize } from "./hf";

const repo = dirname(import.meta.dir);
const args = process.argv.slice(2);
const opt = (n: string, d: string) => {
  const i = args.indexOf(`--${n}`);
  return i >= 0 && args[i + 1] ? args[i + 1] : d;
};

rejectUnknownFlags("spec-equivalence", args, [
  "models", "modes", "n", "out-dir", "p-min", "presence-penalty", "seed", "temp",
]);
// Values are read from the argument after the flag. `--models=27b` would pass
// the check above and then be ignored, running the default list instead.
const joined = args.find((arg) => arg.startsWith("--") && arg.includes("="));
if (joined) {
  const [flag, value] = [joined.slice(0, joined.indexOf("=")), joined.slice(joined.indexOf("=") + 1)];
  console.error(`spec-equivalence: ${joined}: write the value as its own argument, ${flag} ${value}`);
  process.exit(2);
}
// A sweep over official checkpoints by alias: $XWEN_MODEL names one model for
// the single-model scripts and would be silently ignored here, so say so.
if (process.env.XWEN_MODEL && !args.includes("--models")) {
  console.error("spec-equivalence: $XWEN_MODEL is set, and this sweep does not read it: pass --models <aliases>, or unset it");
  process.exit(2);
}
// Every spelling the binary takes for a checkpoint names one row of the tables
// below, so the list is canonical aliases from here on.
const models = opt("models", "27b,35b,3.8-27b,qwen4-35b").split(",").map((name) => {
  let ref;
  try {
    ref = parseModelRef(name);
  } catch (e) {
    console.error(`spec-equivalence: --models ${name}: ${(e as Error).message}`);
    process.exit(2);
  }
  if (ref.kind !== "registry") {
    console.error(`spec-equivalence: --models ${name} is not a registry checkpoint; this sweep runs official checkpoints by name`);
    process.exit(2);
  }
  return ref.size as string;
});
// The checkpoints whose attention selects past a token budget, and the budget: their
// greedy mode gets a prompt longer than it and must run a round there.
const INDEXER_BUDGET: Record<string, number> = { "qwen4-35b": 2048 };
const LONG_PROMPT_FILE = join(repo, "tests/fixtures/bench-prompts/prefill-4k.txt");
const modes = opt("modes", "greedy,sampled").split(",");
// Anything that is not "greedy" would run as sampled, on the exact arm only and
// with no coverage check, and count as a pass.
const unknownMode = modes.find((mode) => mode !== "greedy" && mode !== "sampled");
if (unknownMode !== undefined) {
  console.error(`spec-equivalence: --modes ${unknownMode}: the modes are greedy and sampled`);
  process.exit(2);
}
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
  /// Armed verify spans by the arm that forwarded them.
  asSteps: number;
  batched: number;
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

/// How two runs' pick sequences compare: "same" when both traces were read and
/// name the same ids in the same order, "unreadable" when either is missing or
/// empty (a run that generated anything picked at least once), else "differ".
function comparePicks(a: Pick[], b: Pick[]): "same" | "differ" | "unreadable" {
  if (a.length === 0 || b.length === 0) return "unreadable";
  if (a.length !== b.length) return "differ";
  return a.every((row, t) => row.pick === b[t].pick) ? "same" : "differ";
}

/// Where two greedy runs part ways, and the margin the PLAIN run held there
/// between its own pick and the drafted run's: null when the traces never
/// differ over their common length (one run then stopped where the other
/// went on), an unknown margin when the drafted pick is outside plain's twenty.
function gradeFork(plain: Pick[], draft: Pick[]) {
  const n = Math.min(plain.length, draft.length);
  for (let t = 0; t < n; t++) {
    if (plain[t].pick === draft[t].pick) continue;
    const value = (row: Pick, id: number) => row.top.find(([i]) => i === id)?.[1] ?? null;
    const mine = value(plain[t], plain[t].pick);
    const theirs = value(plain[t], draft[t].pick);
    const margin = mine !== null && theirs !== null ? mine - theirs : null;
    const five = (p: Pick) => p.top.slice(0, 5).map(([id, v]) => `${id}:${v === null ? "-inf" : v.toFixed(3)}`).join(" ");
    return {
      t, margin, mine, theirs,
      picks: [plain[t].pick, draft[t].pick],
      draftMine: value(draft[t], plain[t].pick),
      draftTheirs: value(draft[t], draft[t].pick),
      plain: `pick ${plain[t].pick} [${five(plain[t])}]`, draft: `pick ${draft[t].pick} [${five(draft[t])}]`,
    };
  }
  return null;
}

/// The environment a run gets: the caller's, minus any pick trace it carries
/// (two arms appending to one inherited file would be read as one run), plus
/// this run's own trace file.
function childEnv(trace: string | undefined, extra: Record<string, string>): Record<string, string> {
  const env: Record<string, string> = {};
  for (const [k, v] of Object.entries(process.env)) {
    if (v !== undefined && k !== "XWEN_PICK_TRACE") env[k] = v;
  }
  // The verify arm is this harness's to choose, per run.
  delete env.XWEN_VERIFY_ROWWISE;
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
    asSteps: num(/verify arms: \d+ spans batched, (\d+) as decode steps/) ?? 0,
    batched: num(/verify arms: (\d+) spans batched/) ?? 0,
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

/// A batch-arm fork is excused when plain decode held its pick by less than
/// this many logits (the header says why).
const BATCH_BAND = 0.5;
const EXACT = { XWEN_VERIFY_ROWWISE: "1" };

let failures = 0;
let excused = 0;
let comparisons = 0;
const skippedModels: string[] = [];

/// Say how a drafted run differs from the plain one. `fork` is the graded
/// first differing pick when both runs were traced.
function printDivergence(tag: string, plain: Run, spec: Run, plainTrace?: string, draftTrace?: string, sampled = false) {
  const fork = plainTrace && draftTrace ? gradeFork(readTrace(plainTrace), readTrace(draftTrace)) : null;
  if (fork && sampled) {
    // The traced rows are probabilities here: what each run gave both picks,
    // over the whole vocabulary, before the top-k and top-p cut renormalizes
    // the candidates. Both runs cut the same way from equal rows, so equal
    // rows mean the draws themselves parted.
    const p = (v: number | null) => (v === null ? "outside its top 20" : v.toPrecision(9));
    console.log(`FORK      ${tag}: draw ${fork.t}, plain drew ${fork.picks[0]} and the drafted run ${fork.picks[1]} (full-vocabulary probabilities)`);
    console.log(`  plain's row:   p(${fork.picks[0]}) = ${p(fork.mine)}, p(${fork.picks[1]}) = ${p(fork.theirs)}`);
    console.log(`  drafted's row: p(${fork.picks[0]}) = ${p(fork.draftMine)}, p(${fork.picks[1]}) = ${p(fork.draftTheirs)}`);
    console.log(`  plain: ${fork.plain}`);
    console.log(`  draft: ${fork.draft}`);
  } else if (fork) {
    const held = fork.margin === null ? "by an unknown margin (the drafted pick is outside its top 20)" : `by ${fork.margin.toFixed(3)}`;
    console.log(`FORK      ${tag}: token ${fork.t}, plain held its pick ${held}`);
    console.log(`  plain: ${fork.plain}`);
    console.log(`  draft: ${fork.draft}`);
  }
  if (plain.text === spec.text) {
    const [a, b] = [plainTrace ? readTrace(plainTrace) : [], draftTrace ? readTrace(draftTrace) : []];
    console.log(
      a.length === 0 || b.length === 0
        ? `  the texts are equal and a pick trace is missing or empty (plain ${a.length} picks, drafted ${b.length})`
        : `  the texts are equal and the picked ids are not (plain ${a.length} picks, drafted ${b.length})`,
    );
    return -1;
  }
  const p = plain.text.split("\n");
  const s = spec.text.split("\n");
  const at = p.findIndex((line, i) => line !== s[i]);
  console.log(`  first difference at line ${at + 1}`);
  console.log(`  plain: ${JSON.stringify(p[at] ?? "")}`);
  console.log(`  draft: ${JSON.stringify(s[at] ?? "")}`);
  return at;
}

/// Whether a drafted run exercised verify at all, on the arm it was asked to.
function covered(tag: string, spec: Run, exact: boolean): boolean {
  if (!spec.verifyPositions || !spec.drafted) {
    console.log(
      `NO COVERAGE ${tag}: the drafter proposed ${spec.drafted ?? 0} tokens over ` +
        `${spec.verifyPositions ?? 0} verified positions — this run exercised no verify ` +
        "or rollback, so its agreement means nothing",
    );
    return false;
  }
  const [ran, other] = exact ? [spec.asSteps, spec.batched] : [spec.batched, spec.asSteps];
  if (ran === 0 || other !== 0) {
    console.log(
      `WRONG ARM ${tag}: asked for the ${exact ? "exact" : "batch"} arm and the run forwarded ` +
        `${spec.asSteps} span(s) as decode steps and ${spec.batched} batched`,
    );
    return false;
  }
  return true;
}
const namedModels = args.includes("--models") || !!process.env.XWEN_MODEL;
for (const model of models) {
  const why = uncached(model);
  if (why && !namedModels) {
    console.log(`SKIPPED   ${model}: ${why}`);
    skippedModels.push(model);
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
    // Accept shapes per verify arm: the batch arm's equality is only as wide
    // as the rounds the batch arm ran.
    const tally = () => ({ full: 0, partial: 0, zero: 0, deepest: 0 });
    const shapes = { exact: tally(), batch: tally() };
    const count = (into: ReturnType<typeof tally>, run: Run) => {
      into.full += run.full;
      into.partial += run.partial;
      into.zero += run.zero;
      into.deepest = Math.max(into.deepest, run.deepest);
    };
    for (const [name, prompt] of Object.entries(runPrompts)) {
      const tag = `${model}-${mode}-${name}`;
      // Every run traces its picks, so a run that parts from plain decode
      // prints its fork: how firmly plain held a greedy pick, and what each
      // run's row gave the two picks of a sampled one.
      const plainTrace = join(outDir, `${tag}-plain.picks.jsonl`);
      const exactTrace = join(outDir, `${tag}-draft.picks.jsonl`);
      const batchTrace = join(outDir, `${tag}-batch.picks.jsonl`);
      const plain = generate(model, prompt, plainArgs, join(outDir, `${tag}-plain.txt`), plainTrace);

      // The exact arm, on every checkpoint and in both modes.
      const spec = generate(model, prompt, specArgs, join(outDir, `${tag}-draft.txt`), exactTrace, EXACT);
      count(shapes.exact, spec);
      comparisons++;
      if (!covered(tag, spec, true)) {
        failures++;
      } else if (mode === "sampled" && spec.paused) {
        console.log(
          `NO COVERAGE ${tag}: ${spec.paused} rounds paused although auto-pause is disabled`,
        );
        failures++;
      } else if (plain.text === spec.text && comparePicks(readTrace(plainTrace), readTrace(exactTrace)) === "same") {
        console.log(
          `OK        ${tag}: exact arm identical (${spec.drafted} drafted, ` +
            `${spec.verifyPositions} verified positions, ${spec.asSteps} spans as steps)`,
        );
      } else {
        failures++;
        console.log(`DIVERGED  ${tag}: the exact arm`);
        const at = printDivergence(tag, plain, spec, plainTrace, exactTrace, mode === "sampled");
        if (mode === "sampled" && at === 0) {
          console.log(
            "  NOTE: diverging on the very first line under a fixed seed points at the sampler " +
              "stream — the spec loop drew a different number of times than plain",
          );
        }
        console.log(`  full outputs under ${outDir}/${tag}-{plain,draft}.txt`);
      }
      if (mode !== "greedy") continue;

      // The batch arm, the one that ships.
      const batch = generate(model, prompt, specArgs, join(outDir, `${tag}-batch.txt`), batchTrace);
      count(shapes.batch, batch);
      comparisons++;
      if (!covered(`${tag}-batch`, batch, false)) {
        failures++;
      } else if (plain.text === batch.text && comparePicks(readTrace(plainTrace), readTrace(batchTrace)) === "same") {
        console.log(
          `OK        ${tag}: batch arm identical (${batch.drafted} drafted, ` +
            `${batch.verifyPositions} verified positions, ${batch.batched} spans batched)`,
        );
      } else {
        const fork = gradeFork(readTrace(plainTrace), readTrace(batchTrace));
        const margin = fork?.margin ?? null;
        if (margin !== null && margin < BATCH_BAND) {
          excused++;
          console.log(
            `EXCUSED   ${tag}: the batch arm parts from plain decode at token ${fork!.t}, where plain ` +
              `held its pick by ${margin.toFixed(3)}, inside the ${BATCH_BAND} band`,
          );
        } else {
          failures++;
          console.log(
            `DIVERGED  ${tag}: the batch arm, ` +
              (margin === null ? "at a fork with no readable margin" : `${margin.toFixed(3)} is outside the ${BATCH_BAND} band`),
          );
        }
        printDivergence(tag, plain, batch, plainTrace, batchTrace);
        console.log(`  full outputs under ${outDir}/${tag}-{plain,batch}.txt`);
      }
    }
    // The equality above is only as wide as the rounds it ran: every accept
    // shape must have occurred, and where attention selects past a budget, a
    // round past it.
    if (mode === "greedy") {
      for (const [arm, seen] of Object.entries(shapes)) {
        const missing = [
          seen.full === 0 ? "a fully accepted draft" : "",
          seen.partial === 0 ? "a partly accepted draft" : "",
          seen.zero === 0 ? "a fully rejected draft" : "",
          budget !== undefined && seen.deepest <= budget ? `a round past ${budget} tokens` : "",
        ].filter(Boolean);
        if (missing.length > 0) {
          console.log(`NO COVERAGE ${model}-greedy: the ${arm} arm ran no round with ${missing.join(", ")}`);
          failures++;
        } else {
          console.log(
            `COVERAGE  ${model}-greedy, ${arm} arm: ${seen.full} full, ${seen.partial} partial, ${seen.zero} zero ` +
              `accepts; deepest round ended at position ${seen.deepest}`,
          );
        }
      }
    }
  }
}

const skippedNote =
  skippedModels.length > 0 ? `; skipped, not in the cache: ${skippedModels.join(", ")}` : "";
if (comparisons === 0) {
  console.log(`\nno comparison ran${skippedNote}. Nothing was checked`);
  process.exit(1);
}
console.log(
  failures === 0
    ? `\nall ${comparisons} comparisons passed, ${excused} of them a batch arm excused inside the ${BATCH_BAND} band, ` +
      `and every one of them drafted on the arm it named${skippedNote}`
    : `\n${failures} of ${comparisons} comparison(s) diverged, ran the wrong arm or had no coverage ` +
      `(${excused} more excused inside the ${BATCH_BAND} band)${skippedNote}. ` +
        "A divergence on the exact arm is a bug in the round: that arm runs plain decode's own arithmetic",
);
process.exit(failures === 0 ? 0 : 1);
