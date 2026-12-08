// Build the oracle dumps the Qwen4-35B-A3B MTP head is graded against.
//
// Each trajectory is a committed fixture's ids followed by llama.cpp's own greedy
// continuation of it, read from the replay oracle's cache (scripts/flashnext-replay.ts
// --model qwen4-35b builds that). Along a greedy trajectory the next id IS the target's
// argmax, so a draft chain from position p is accepted for as long as it repeats the ids
// after p, and the dump prices acceptance as well as grading the head.
//
//   bun scripts/qwen4-mtp-ref.ts [--dir /tmp/xwen-qwen4-mtp] [--replay /tmp/xwen-qwen4-replay]
//                                [--only code-short,text-mixed] [--depth 4] [--cpu]
//
// --cpu runs llama.cpp's CPU backend instead of Metal: the witness, whose distance from
// the Metal dump is the width of the pipeline bars. Give it its own --dir.
//
// One model process at a time: take /tmp/xwen-gpu.lock around this script.
import { join, dirname } from "node:path";
import { mkdirSync, existsSync } from "node:fs";
import { cachedFile, officialModel, rejectUnknownFlags } from "./hf";

const root = dirname(import.meta.dir);
const args = process.argv.slice(2);
rejectUnknownFlags("qwen4-mtp-ref", args, ["dir", "replay", "only", "depth", "cpu"]);
const opt = (name: string, dflt: string) => {
  const i = args.indexOf(`--${name}`);
  return i >= 0 && args[i + 1] !== undefined ? args[i + 1]! : dflt;
};
const fail = (msg: string): never => {
  console.error(`qwen4-mtp-ref: ${msg}`);
  process.exit(1);
};

const SIDECAR = "mtp-Qwen4-35B-A3B-Q8_0.gguf";
const dir = opt("dir", "/tmp/xwen-qwen4-mtp");
const replay = opt("replay", "/tmp/xwen-qwen4-replay");
const names = opt("only", "code-short,text-mixed,long-mixed").split(",");
const depth = opt("depth", "4");
const tool = join(root, "reference/llama.cpp-qwen4/build/bin/llama-mtp-logits");
if (!existsSync(tool)) fail(`${tool} is not built: bash scripts/build-llamacpp.sh reference/llama.cpp-qwen4`);
const model = officialModel("qwen4-35b");
const sidecar =
  cachedFile("ggml-org/Qwen4-35B-A3B-GGUF", SIDECAR) ?? fail(`${SIDECAR} is not in the Hugging Face cache`);

mkdirSync(dir, { recursive: true });
for (const name of names) {
  const oracle = join(replay, `${name}.oracle.json`);
  if (!existsSync(oracle)) fail(`${oracle} is missing: run bun scripts/flashnext-replay.ts --model qwen4-35b first`);
  const j: { tokens: number[]; steps: { token: number }[] } = await Bun.file(oracle).json();
  const ids = [...j.tokens, ...j.steps.map((s) => s.token)];
  const idsPath = join(dir, `${name}.ids.txt`);
  await Bun.write(idsPath, ids.join(" ") + "\n");
  const proc = Bun.spawn(
    [tool, "--model", model, "--mtp", sidecar!, "--ids", idsPath, "--out", join(dir, name), "--depth", depth,
      "--n-gpu-layers", args.includes("--cpu") ? "0" : "99", "--threads", "12"],
    { stdout: "inherit", stderr: "inherit" },
  );
  if ((await proc.exited) !== 0) fail(`llama-mtp-logits failed on ${name}`);
  console.log(JSON.stringify({ trajectory: name, prompt: j.tokens.length, tokens: ids.length, out: join(dir, name) }));
}
