#!/usr/bin/env bun
// Regenerates tests/fixtures/qwen4-prompts.json: prompts with the token ids the
// ORACLE assigns them, which src/tokenizer.rs asserts the embedded Qwen4
// tokenizer reproduces.
//
// The ids come from llama.cpp's `llama-tokenize`, one run per prompt over stdin
// so no shell quoting touches the text:
//
//   llama-tokenize -m <vocab.gguf> --ids --no-bos --stdin
//
// Special-token parsing is on (llama-tokenize's default), the mode
// `LagunaTokenizer::encode` runs in. Vocabulary-only work: no compute graph is
// built and the GPU is not touched.
//
// Two things are particular to this checkpoint. The oracle has to know the
// `qwen4` pre-tokenizer (the Qwen 3.5 regex with ignore_merges on), which the
// main reference/llama.cpp pin predates, so it is reference/llama.cpp-qwen4,
// built with `scripts/build-llamacpp.sh reference/llama.cpp-qwen4`;
// XWEN_LLAMACPP_BIN overrides the bin/ directory. And the GGUF is SPLIT: the
// vocabulary lives in the 11 MB metadata shard, which llama.cpp refuses to open
// without its siblings. The script copies that shard to a temp file with its
// three `split.*` keys renamed, which leaves a standalone file whose metadata
// is otherwise the shard's own, and tokenizes against the copy.
//
// Usage: bun scripts/qwen4-fixtures.ts [--model <shard 1 gguf>] [--out <json>]

import { spawnSync } from "bun";
import { readFileSync, readdirSync, writeFileSync, existsSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const REPO = new URL("..", import.meta.url).pathname.replace(/\/$/, "");
const SHARD = "Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf";

const BIN = process.env.XWEN_LLAMACPP_BIN ?? `${REPO}/reference/llama.cpp-qwen4/build/bin`;
if (!existsSync(join(BIN, "llama-tokenize"))) {
  console.error(
    `no Qwen4-capable llama.cpp at ${BIN}: run scripts/build-llamacpp.sh reference/llama.cpp-qwen4, or set XWEN_LLAMACPP_BIN`,
  );
  process.exit(1);
}
const ORACLE = join(BIN, "llama-tokenize");

/** The metadata shard of the Qwen4 GGUF in the HF cache, or null when absent. */
function findModel(): string | null {
  const hub =
    process.env.HF_HUB_CACHE ??
    (process.env.HF_HOME ? join(process.env.HF_HOME, "hub") : null) ??
    join(process.env.HOME ?? "", ".cache/huggingface/hub");
  const snapshots = join(hub, "models--ggml-org--Qwen4-35B-A3B-GGUF", "snapshots");
  if (!existsSync(snapshots)) return null;
  for (const snap of readdirSync(snapshots)) {
    const file = join(snapshots, snap, SHARD);
    if (existsSync(file)) return file;
  }
  return null;
}

const args = process.argv.slice(2);
const argOf = (flag: string) => {
  const at = args.indexOf(flag);
  return at >= 0 ? args[at + 1] : undefined;
};
const shard = argOf("--model") ?? findModel();
const out = argOf("--out") ?? `${REPO}/tests/fixtures/qwen4-prompts.json`;
if (!shard) {
  console.error(`no ${SHARD} in the HF cache; pass --model <path> or fetch ggml-org/Qwen4-35B-A3B-GGUF`);
  process.exit(1);
}

/**
 * The shard with `split.count`, `split.no` and `split.tensors.count` renamed in
 * place (same length, so no offset moves). Only a real metadata key is touched:
 * the match must be preceded by its own u64 length.
 */
function standalone(path: string): Uint8Array {
  const bytes = new Uint8Array(readFileSync(path));
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const encoder = new TextEncoder();
  for (const key of ["split.count", "split.no", "split.tensors.count"]) {
    const needle = encoder.encode(key);
    let renamed = false;
    outer: for (let i = 8; i + needle.length <= bytes.length; i++) {
      for (let j = 0; j < needle.length; j++) if (bytes[i + j] !== needle[j]) continue outer;
      if (view.getBigUint64(i - 8, true) !== BigInt(needle.length)) continue;
      bytes[i + 4] = "x".charCodeAt(0);
      renamed = true;
      break;
    }
    if (!renamed) throw new Error(`${path} has no ${key} key: not the metadata shard of a split GGUF`);
  }
  return bytes;
}

const scratch = mkdtempSync(join(tmpdir(), "qwen4-vocab-"));
const model = join(scratch, "vocab.gguf");
writeFileSync(model, standalone(shard));

const read = (path: string) => readFileSync(`${REPO}/${path}`, "utf8");
const parity = JSON.parse(read("tests/fixtures/parity-prompts.json"));
const parityText = (id: string) => {
  const found = parity.prompts.find((p: { id: string }) => p.id === id);
  if (!found) throw new Error(`parity-prompts.json has no prompt ${id}`);
  return found.text as string;
};
const corpus = read("tests/fixtures/ppl-corpus.txt");
const prefill4k = read("tests/fixtures/bench-prompts/prefill-4k.txt");

/** Character slice, taken on a whitespace boundary so a slice never cuts a word. */
function slice(text: string, from: number, to: number): string {
  let start = from;
  while (start > 0 && !/\s/.test(text[start - 1]!)) start -= 1;
  let end = Math.min(to, text.length);
  while (end < text.length && !/\s/.test(text[end]!)) end += 1;
  return text.slice(start, end).trim();
}

type Prompt = { id: string; source: string; text: string };

const prompts: Prompt[] = [
  { id: "parity-code-short", source: "tests/fixtures/parity-prompts.json#code-short", text: parityText("code-short") },
  { id: "parity-text-mixed", source: "tests/fixtures/parity-prompts.json#text-mixed", text: parityText("text-mixed") },
  { id: "parity-long-mixed", source: "tests/fixtures/parity-prompts.json#long-mixed", text: parityText("long-mixed") },
  { id: "corpus-head", source: "tests/fixtures/ppl-corpus.txt[0..400]", text: slice(corpus, 0, 400) },
  { id: "corpus-tail", source: "tests/fixtures/ppl-corpus.txt[16000..17600]", text: slice(corpus, 16000, 17600) },
  { id: "bench-prefill-4k", source: "tests/fixtures/bench-prompts/prefill-4k.txt", text: prefill4k.trim() },

  { id: "edge-ascii", source: "hand-written: plain ASCII", text: "The quick brown fox jumps over the lazy dog, 42 times; isn't that enough?" },
  { id: "edge-single-space", source: "hand-written: a single space", text: " " },
  { id: "edge-digit-runs", source: "hand-written: digit runs", text: "1 12 123 1234 12345 1234567890 3.14159 0x7FFF 2026-12-07 +46701234567" },
  { id: "edge-whitespace-runs", source: "hand-written: spaces, tabs and newlines", text: "a  b   c\t\td\n\ne   \n  f\r\n\r\ng      \n\n\n    h" },
  { id: "edge-punctuation", source: "hand-written: dense ASCII punctuation", text: "!@#$%^&*()_+-=[]{}|;':\",./<>?`~\\ ... !!! ??? --> <== ::" },
  { id: "edge-cjk-han", source: "hand-written: Chinese", text: "通义千问是阿里云研发的大规模语言模型。今天天气很好，我们去公园散步吧。" },
  { id: "edge-japanese", source: "hand-written: Japanese with kana and kanji", text: "東京は日本の首都です。ひらがなとカタカナ、そして漢字を混ぜて書きます。コーヒーを飲みたい。" },
  { id: "edge-korean", source: "hand-written: Hangul", text: "안녕하세요, 세계! 한국어 텍스트입니다." },
  { id: "edge-emoji", source: "hand-written: emoji with zero-width joiners", text: "🙂 family: 👨‍👩‍👧‍👦, flag: 🇸🇪, skin tone: 👍🏽, accented: éàü" },
  // No normalizer in this vocabulary: the decomposed spelling keeps its
  // combining marks, where the Qwen 3.6 file would compose them first.
  { id: "edge-decomposed", source: "hand-written: NFD spellings", text: "Café Amélie ñ Ångström" },
  { id: "edge-composed", source: "hand-written: the same words in NFC", text: "Café Amélie ñ Ångström" },
  { id: "edge-rtl-and-diacritics", source: "hand-written: Arabic, Hebrew, Nordic", text: "مرحبا بالعالم — שלום עולם — Ærø, Ångström, œuvre, ß, Ǆ" },
  // ignore_merges: each of these words is a whole vocabulary entry that the
  // merge table alone does not build, so it is one token here and three or
  // four under the Qwen 3.6 file.
  { id: "edge-ignore-merges", source: "hand-written: whole-entry words the merges do not reach", text: "Der Kaffee, selanjutnya terdapat penerbangan; una derrota giuridica, accesorios y obchod." },
  { id: "edge-think-literal", source: "hand-written: thinking markers as literal text", text: "a<think>b</think>c <think>\nplan\n</think>\n\nanswer" },
  { id: "edge-marker-text", source: "hand-written: every structural marker as literal text", text: "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>Hello<tool_call>\n<function=f>\n</function>\n</tool_call><|im_end|>\n<tool_response>ok</tool_response><|endoftext|>" },
  { id: "edge-audio-markers", source: "hand-written: the markers this vocabulary adds over 3.6", text: "<|audio_start|><|audio_pad|><|audio_end|> <tts_pad><tts_text_bos><tts_text_eod><tts_text_bos_single>" },
  { id: "edge-json", source: "hand-written: compact JSON", text: '{"name":"qwen4","count":3,"nested":{"a":[1,2.5,-7,null,true]},"unicode":"café ☕"}' },
  { id: "edge-code-rust", source: "hand-written: Rust with generics and lifetimes", text: "pub fn encode<'a, T: AsRef<str> + ?Sized>(&'a self, text: &'a T) -> Result<Vec<u32>> {\n    let ids = self.inner.encode(text.as_ref(), false)?;\n    Ok(ids.get_ids().to_vec())\n}" },
  { id: "edge-mixed-script-code", source: "hand-written: comments in several scripts", text: "# 计算斐波那契数列\ndef fib(n):  # النمو الأسي\n    return n if n < 2 else fib(n-1) + fib(n-2)\n# Тест: русский текст, ελληνικά, 한국어\n" },
];

if (new Set(prompts.map((p) => p.id)).size !== prompts.length) {
  console.error("prompt ids are not unique");
  process.exit(1);
}

/** One `llama-tokenize` run, prompt on stdin. */
function tokenize(text: string): number[] {
  const run = spawnSync({
    cmd: [ORACLE, "-m", model, "--ids", "--no-bos", "--stdin", "--log-disable"],
    stdin: Buffer.from(text, "utf8"),
    stdout: "pipe",
    stderr: "pipe",
  });
  if (run.exitCode !== 0) {
    throw new Error(`llama-tokenize failed: ${new TextDecoder().decode(run.stderr)}`);
  }
  const stdout = new TextDecoder().decode(run.stdout);
  const match = stdout.match(/\[[^\]]*\]\s*$/);
  if (!match) throw new Error(`no id list in llama-tokenize output: ${stdout.slice(-400)}`);
  return JSON.parse(match[0]);
}

let entries;
try {
  entries = prompts.map((p) => {
    const tokenIds = tokenize(p.text);
    console.error(`${p.id.padEnd(26)} ${String(tokenIds.length).padStart(5)} tokens`);
    return { id: p.id, source: p.source, text: p.text, ids: tokenIds };
  });
} finally {
  rmSync(scratch, { recursive: true, force: true });
}

const longest = Math.max(...entries.map((e) => e.ids.length));
if (longest <= 1000) {
  console.error(`no prompt exceeds 1000 tokens (longest ${longest})`);
  process.exit(1);
}

writeFileSync(
  out,
  JSON.stringify(
    {
      note:
        "Tokenizer round-trip fixtures for the Qwen4 vocabulary (reference/qwen4/tokenizer.json, " +
        "embedded in the binary). `ids` came from the oracle, one run per prompt: " +
        "`llama-tokenize -m <vocab.gguf> --ids --no-bos --stdin` on the reference/llama.cpp-qwen4 build, " +
        "against the GGUF's metadata shard with its split keys renamed. Special-token parsing is on, " +
        "the mode LagunaTokenizer::encode runs in. Nothing is prepended. " +
        "Regenerate with `bun scripts/qwen4-fixtures.ts`.",
      add_bos: false,
      vocab: 248320,
      oracle: "llama-tokenize -m <vocab.gguf> --ids --no-bos --stdin",
      prompts: entries,
    },
    null,
    2,
  ) + "\n",
);
console.error(`\nwrote ${out}: ${entries.length} prompts, longest ${longest} tokens`);
