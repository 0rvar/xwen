#!/usr/bin/env bun
// Byte-exact validation of tests/fixtures/qwen4-chat.json against the vendored
// Qwen4 chat template (reference/chat_template-qwen4.jinja), rendered by
// llama.cpp's own Jinja engine.
//
// src/chat.rs asserts `build_prompt` under `ChatDialect::Qwen4` reproduces each
// fixture's `expected`, and src/serve/openai.rs asserts the same through the
// OpenAI normalizer; a match here proves those literals are what the template
// writes for the same conversation. A fixture with `raises` holds a
// combination the template refuses, and is checked to raise a message
// containing that text; the Rust side holds the matching refusal.
//
// The renderer is scripts/llama-jinja-render.cpp: the template alone, with no
// model and no server. `llama-server /apply-template` is not used here, unlike
// the other verify scripts, for two reasons. It rewrites the conversation
// before the template sees it (roles, tool descriptions, call arguments), and
// this template's own branches are the thing under test: `developer`, the
// `raise_exception` cases, a bare tool spec. And it needs the checkpoint on
// disk, where this needs only the template file.
//
// Template variables per case: `messages` and `tools` as the fixture has them
// (call arguments are objects, which is the only form the template reads),
// `add_generation_prompt: true`, and the case's `kwargs` (`enable_thinking`,
// `preserve_thinking`, `reasoning_effort`) spread on top.
//
// The engine is built from the Qwen4 llama.cpp checkout,
// reference/llama.cpp-qwen4 (build it with
// `scripts/build-llamacpp.sh reference/llama.cpp-qwen4`), or the tree
// XWEN_LLAMACPP_QWEN4 names. The harness is compiled on first use into that
// tree's build/bin, or to the path XWEN_JINJA_RENDER names.
//
// Usage: bun scripts/verify_chat_template_qwen4.ts [--write] [--xwen]
//   --write  fill every non-raising case's `expected` from the template
//   --xwen   then run the Rust tests that hold xwen to the same fixture

import { spawnSync } from "bun";
import { existsSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const REPO = new URL("..", import.meta.url).pathname.replace(/\/$/, "");
const TREE = process.env.XWEN_LLAMACPP_QWEN4 ?? `${REPO}/reference/llama.cpp-qwen4`;
const BIN = join(TREE, "build/bin");
const SOURCE = `${REPO}/scripts/llama-jinja-render.cpp`;
const RENDER = process.env.XWEN_JINJA_RENDER ?? join(BIN, "llama-jinja-render");
const TEMPLATE = `${REPO}/reference/chat_template-qwen4.jinja`;
const FIXTURE = `${REPO}/tests/fixtures/qwen4-chat.json`;

const args = process.argv.slice(2);
const write = args.includes("--write");
const xwen = args.includes("--xwen");

if (!existsSync(join(BIN, "libllama-common.dylib"))) {
  console.error(
    `no llama.cpp build at ${BIN}: run scripts/build-llamacpp.sh reference/llama.cpp-qwen4, or set XWEN_LLAMACPP_QWEN4`,
  );
  process.exit(1);
}
if (!existsSync(RENDER) || statSync(RENDER).mtimeMs < statSync(SOURCE).mtimeMs) {
  const cmd = [
    "clang++", "-std=c++17", "-O2", "-o", RENDER, SOURCE,
    "-I", join(TREE, "common"), "-I", join(TREE, "vendor"),
    "-L", BIN, "-lllama-common", `-Wl,-rpath,${BIN}`,
  ];
  console.log(`$ ${cmd.join(" ")}`);
  const built = spawnSync({ cmd, stdout: "inherit", stderr: "inherit" });
  if (built.exitCode !== 0) process.exit(1);
}

type Case = {
  name: string;
  messages: unknown[];
  tools?: unknown[];
  kwargs?: Record<string, unknown>;
  needs_normalizer?: boolean;
  expected?: string;
  raises?: string;
};
const file = JSON.parse(readFileSync(FIXTURE, "utf8")) as { note: string; cases: Case[] };

const contexts = file.cases.map((c) => ({
  messages: c.messages,
  ...(c.tools ? { tools: c.tools } : {}),
  add_generation_prompt: true,
  ...(c.kwargs ?? {}),
}));
const run = spawnSync({
  cmd: [RENDER, TEMPLATE],
  stdin: Buffer.from(JSON.stringify(contexts), "utf8"),
  stdout: "pipe",
  stderr: "inherit",
});
if (run.exitCode !== 0) {
  console.error("llama-jinja-render failed");
  process.exit(1);
}
const results = JSON.parse(new TextDecoder().decode(run.stdout)) as { ok?: string; error?: string }[];
if (results.length !== file.cases.length) {
  console.error(`rendered ${results.length} of ${file.cases.length} cases`);
  process.exit(1);
}

function firstDiff(a: string, b: string): number {
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) if (a[i] !== b[i]) return i;
  return n;
}

let failed = 0;
file.cases.forEach((c, i) => {
  const result = results[i]!;
  if (c.raises !== undefined) {
    if (result.error?.includes(c.raises)) {
      console.log(`RAISES ${c.name}`);
    } else {
      failed += 1;
      console.log(`FAIL   ${c.name}: expected the template to raise ${JSON.stringify(c.raises)}, got ${JSON.stringify(result)}`);
    }
    return;
  }
  if (result.ok === undefined) {
    failed += 1;
    console.log(`FAIL   ${c.name}: the template raised: ${result.error}`);
    return;
  }
  if (write) {
    c.expected = result.ok;
    console.log(`WROTE  ${c.name}`);
  } else if (c.expected === result.ok) {
    console.log(`PASS   ${c.name}`);
  } else {
    failed += 1;
    const at = firstDiff(c.expected ?? "", result.ok);
    console.log(`FAIL   ${c.name}: first difference at byte ${at}`);
    console.log(`  fixture:  ${JSON.stringify((c.expected ?? "").slice(Math.max(0, at - 40), at + 60))}`);
    console.log(`  template: ${JSON.stringify(result.ok.slice(Math.max(0, at - 40), at + 60))}`);
  }
});

if (write && failed === 0) {
  writeFileSync(FIXTURE, JSON.stringify(file, null, 2) + "\n");
  console.log(`\nwrote ${FIXTURE}`);
}
console.log(`\n${file.cases.length - failed}/${file.cases.length} cases agree with the template`);
if (failed > 0) process.exit(1);

if (xwen) {
  const cmd = ["cargo", "test", "--release", "--lib", "qwen4_fixtures"];
  console.log(`\n$ ${cmd.join(" ")}`);
  const tests = spawnSync({ cmd, cwd: REPO, stdout: "inherit", stderr: "inherit" });
  process.exit(tests.exitCode ?? 1);
}
