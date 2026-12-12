# xwen

Pure-Rust, Metal-only inference engine for **Qwen3.8-Flash-Next** (the default),
**Qwen3.6-27B**, **Qwen3.6-35B-A3B** and **Qwen3.8-27B** (GGUF), optimized for a single
Apple Silicon machine (M5 Max). Manual fork of the
laguna/maxuna engine: candle-based, mmap no-copy weight loading, vendored Metal
kernels, speculative decoding, and an HTTP server speaking Anthropic Messages and
OpenAI Chat Completions.

**Status: runs, and matches upstream.** All four checkpoints generate correctly end to
end (greedy, chat template, thinking split, clean stops), and the 3.6 pair passes the
parity gate against upstream llama.cpp on identical GGUF weights (`docs/parity.md`) —
Qwen3.8-27B runs that same dense graph. Flash-Next has no harness of its own yet and was
verified by forced replay against llama.cpp (`docs/qwen4exp-port.md`). Decode rates are
in Speculative decoding below and, in full, in `docs/perf-state.md`. See `TODO.md` for
the open ledger and `docs/log.md` for the timeline. A fifth architecture, dense Qwen3-4B
in HF safetensors, runs on every surface too (Models, below); its encoder path passes
its own reference gate at cosine 0.99999449. Flint, a non-Qwen MoE GGUF, joined on
2026-10-25 and passes its own parity gate against llama.cpp (Models, below).
Qwen4-35B-A3B joined on 2026-12-07 as a second checkpoint on Flash-Next's graph, at
Q8_0, and passes its own forced-replay gate against llama.cpp (Models, below).

**And since 2026-09-07 one thing here is not a language model.** `xwen image` renders a
prompt to a PNG through the Z-Image-Turbo diffusion pipeline, conditioned on that same
4B encoder in process. It produces coherent, prompt-faithful 1024x1024 images in about
22-25 s warm, and its transformer is graded against a diffusers fp32 dump at a step-0
velocity cosine of 0.999999 (Models, below).

## Docs

- `docs/perf-state.md`: the current figures, one row per checkpoint and surface
- `docs/benching.md`: how to measure anything on this machine, and what the instruments
  can and cannot see
- `docs/decisions.md`: an index of every deliberate choice and refuted direction, by
  topic, under `docs/decisions/`
- `docs/log.md`: the dated timeline, newest first, with the full arc write-ups it points
  into under `docs/records/`
- `docs/parity.md`: the verification runbook (vs upstream llama.cpp)
- `docs/qwen3-dense.md`: the dense Qwen3-4B architecture, its config and its verification
  bars; `docs/zimage.md` is the whole Z-Image-Turbo pipeline, the text-encoder role it
  came in for and the diffusion transformer, VAE and scheduler beside it
- `AGENTS.md`: agent context, meaning ground truth, architecture cheat sheet, hazards,
  and the map of these files
- `TODO.md`: the open ledger; items close by moving verbatim to `docs/ledger-archive.md`

## Build

System Rust toolchain, system Apple CLT SDK (the nix shell deliberately provides no
SDK — see flake.nix). `cargo build --release`. Ops tests need a Metal device.

The desktop image client lives in [`image-studio/`](image-studio/README.md), with
its own Bun and Tauri build. It supports image generation, img2img, mask painting,
ControlNet, LoRAs and parameter batches through a local or remote xwen server.
First launch asks for a workspace and server URL; settings live in
`~/.config/xwen/image-studio.json`. Every session saves PNGs with YAML generation
records and input snapshots inside its workspace.
The gallery can delete images or whole sessions with confirmation. New jobs append
to a running or paused queue. The prompt generator and assistant chat prefer the
uncensored 35B when the server lists it, falling back to the regular 35B.
Generated prompts can be edited before use.
Source and ControlNet fields accept dropped PNG/JPEG files. Server settings can
reveal the application log, which includes Rust and frontend errors.

## Models

Five GGUF checkpoints, Q4_K_M except Flash-Next's UD-Q4_K_XL, resolved through the HF
cache:

| Full name | Repo | `--model` | Drafter |
| --- | --- | --- | --- |
| `Qwen3.8-Flash-Next` **(experimental)** | `unsloth/Qwen3.8-Flash-Next-GGUF`, UD-Q4_K_XL, 4 shards | `flash-next` / `3.8-flash-next` (default) | none |
| `Qwen3.6-27B` | `ggml-org/Qwen3.6-27B-GGUF` | `27b` | DFlash block drafter, 3.5 GB |
| `Qwen3.6-35B-A3B` | `ggml-org/Qwen3.6-35B-A3B-GGUF` | `35b` | DFlash block drafter, 0.8 GB, off by default |
| `Qwen3.6-35B-A3B-uncensored` | `HauhauCS/Qwen3.5-35B-A3B-Uncensored-HauhauCS-Aggressive` | `35b-uncensored` | none |
| `Qwen3.8-27B` | `ggml-org/Qwen3.8-27B-GGUF` | `3.8-27b` | MTP head, 3.2 GB |

`Qwen3.6-35B-A3B-uncensored` is an API alias for HauhauCS's **Qwen3.5** fine-tune,
not a Qwen3.6 release. It uses the existing 35B graph and tokenizer. Its Q4_K_M file
is 21.2 GB, with Q5_K QKV projections and some Q6_K expert down projections.
It appears in `/v1/models` and is accepted by the chat APIs only when available
on the server's disk. Requests never download it. Fetch it explicitly:

```bash
xwen fetch-model Qwen3.6-35B-A3B-uncensored
xwen generate --model 35b-uncensored --prompt "Hello" --no-think
```

`fetch-model <model>` accepts any registry full name or CLI alias and downloads
the model's files through the same Hugging Face cache downloader as `fetch-lora`.
It fetches no drafter; `fetch --model <alias>` retains its model-and-drafter behavior.

**Flash-Next is the default (2026-08-30), so a zero-flag first run downloads 111 GB**
across four shards — the notice naming the size prints before the fetch starts, and it
resumes in place. `xwen fetch` prefetches it; `bun scripts/hf-fetch.ts
unsloth/Qwen3.8-Flash-Next-GGUF <shard>... --jobs 2` does the same with parallel,
verified, resumable downloads. Pass `--model 35b` (or `27b`, `3.8-27b`) for a
~20 GB checkpoint instead.

**CLI and server surfaces default to Flash-Next as of 2026-08-30**, `xwen serve` and `xwen batch`
included. Both move a whole cache state around on their ordinary path — the server
snapshots, rewinds and pages conversations out, and a batch prefills the items' shared
prefix once and replays that snapshot per item — and as of P4 a cache image carries
everything this checkpoint needs, so neither refuses it and neither falls back. What did
not change is the fetch rule: the server never downloads 111 GB inside a request, so
Flash-Next is listed by `/v1/models` and selectable by name only while its shards are
already in the HF cache; an uncached one is a 400 pointing at `xwen fetch`.

**Qwen3.8-Flash-Next is EXPERIMENTAL (P3, 2026-08-29; servable since P4, 2026-08-30)** —
unlike Qwen3.8-27B this one is a whole second architecture rather than a registry entry
over an existing graph: sparse attention, hyper-connections and a 51B n-gram embedding table on
top of the familiar gated DeltaNet and MoE. It loads, generates and stops correctly, and
its graph agrees with upstream llama.cpp (185/192 forced-replay steps at 0261e17,
186/192 after the P3 kernel pass, 189/192 before it, zero hard mismatches at any of them
— every divergence a rank-2-or-3 near-tie, margins down to 0.0002 logit;
`docs/qwen4exp-parity-2026-08-29.md`). It now runs on every surface:
snapshots, rewind, page-out and the on-disk tier carry its QSA indexer rows and its PLE
conv window and n-gram history, so `serve` and `batch` treat it like any other
checkpoint. It is still not finished: there is no drafter for its graph (so it decodes
plain, and `--draft` is refused rather than ignored), it is not auto-fetched, and it has
no parity harness or perplexity floor of its own. It is, however, fast: after the P3 kernel
pass it runs **prefill 795.7 tok/s, and decode 46.5-46.7 tok/s since the beta|alpha fold
of 2026-08-30 (44.4-45.8 before it, 43.1 before the PLE row prefetch)** where llama.cpp on
the same file in the same hour as the prefill arm runs 789 and 41.4 — plain,
no drafter, 530-token prompt, interleaved rounds,
medians, `powermode 0` with no high-power claim. Take those from unprofiled runs: the
per-step profilers (`XWEN_STACK_PROFILE`, `XWEN_GDN_PROFILE`) sync-bracket each step, so
they rank steps and do not price them. Since 2026-09-05, batching PLE's decode
readbacks adds **+2.7–3.0% decode** in a separate, tightly interleaved 3677-token
sweep (44.8 → 46.1 tok/s, `powermode 0`); prefill keeps its existing path. Results
and verification are in [the log](docs/log.md#2026-09-05--ple-batches-its-three-device-to-host-readbacks).
The same day, `XWEN_PLE_DEVICE=1` moved the PLE gate and conv onto the GPU for
multi-token prefill: **+12.8% prefill at 3851 tokens (1010 → 1140 tok/s) and +12.9% at
880**, decode unchanged; it is the default, `XWEN_PLE_TAIL_CLASSIC=1` restores the host
tail (decisions.md "PLE gate and conv run on device").
See `docs/qwen4exp-port.md` for the architecture port.
A ceiling diagnosis the same day (log.md "Ceiling diagnosis") measured this machine's
achievable bandwidth at 537-565 GB/s and put the bytes-only Flash-Next decode ceiling at
81-86 tok/s (75-80 at today's plane sizes); a decode token reads 6.33 GB of weights, and
the rest of it is ~1740 dispatches in a dependent chain. The first lever pulled from that
budget, the fused hyper-connection decode gate (three dispatches per gate instead of
seven, `XWEN_HC_GATE_CLASSIC` restores the old path), took plain decode from 47.0 to
51.2 tok/s at 596 tokens, and +57-76% on 2-8 token forwards. The second lever, the
fused MoE shared expert (five dispatches per layer become one, with the down projection
folded into the block epilogue; `XWEN_MOE_SHEXP_CLASSIC` restores the chain), is worth
**+1.6% on the 35B-A3B, 113.2 to 115.0 tok/s** and +0.6% on Flash-Next, and the gap
between those and the +3.5-4% the launch budget predicted is the finding: those launches
were bandwidth-bound, so only launches carrying under ~2 MB on the dependent chain are
worth the budget's price (decisions.md "Ceilings"). The third lever came from outside that
budget entirely: the MoE router projection ran candle's mlx gemv on 8 threadgroups over a
5.24 MB f32 plane, and a vendored 256-threadgroup gemv (`XWEN_ROUTER_MV_CLASSIC` restores
candle's) is worth **+10.3% on the 35B-A3B, 115.1 to 127.0 tok/s** and +4.8% on
Flash-Next, which makes low occupancy a third class of decode cost that neither the byte
budget nor the probe can see. Prefill stages are priced
in situ
by the duplicate-dispatch probe (`XWEN_DUP_STAGE`, log.md "Duplicate-dispatch probe"): at
3851 tokens the expert gemms are 28-32% of wall, MoE glue 11.5%, the hyper-connection
gates 11%, GDN kernels 7%.

**Two vocabularies, deliberately.** The CLI takes the short aliases above (and the full
names); the HTTP APIs take the **full names only**. Qwen3.8-27B (added 2026-08-14) runs
the same graph as Qwen3.6-27B — its config is byte-identical — so it needs no model math
of its own. It ships no DFlash sidecar, but it does ship a first-party MTP head, which is
a different drafter shape and became a second drafter implementation (2026-08-15); all
three qwen35 checkpoints speculate. Flash-Next does not (below).

Three more are dense Qwen3-4B in HF BF16 safetensors rather than GGUF, a second
architecture and a second vocabulary (2026-09-07):

| Full name | Repo | `--model` | Role |
| --- | --- | --- | --- |
| `Qwen3-4B` | `Qwen/Qwen3-4B` | `qwen3-4b` / `4b` | full LM, hybrid thinking |
| `Qwen3-4B-Instruct-2507` | `Qwen/Qwen3-4B-Instruct-2507` | `qwen3-4b-instruct-2507` / `4b-instruct` | full LM, no thinking mode |
| `Z-Image-Turbo-text-encoder` | `Tongyi-MAI/Z-Image-Turbo`, `text_encoder/` | `zimage-turbo-encoder` / `z-image-turbo-encoder` | encode-only, never an LM |

8.06 GB each, three shards plus config, index and tokenizer. **Every surface runs the two
language models** - `generate`, `chat`, `serve`, `batch` and `encode-text` - and both are
listed by `/v1/models` and selectable by full name. One server holds both vocabularies at
once (248320 and 151936) and resolves the tokenizer and the grammar trie per request,
so a Qwen3-4B request and a Qwen3.6-35B-A3B request can follow each other on the same
process. The wire batch route is `POST /xwen/v1/batch`, as for every other checkpoint.

**The encoder entry runs `encode-text` and nothing else**, and every other surface
refuses it with one sentence saying why: its copy of the weights has a corrupted
last-layer MLP, which the hidden state Z-Image reads never touches and generation would
run straight through. Pass `--model qwen3-4b` for the faithful copy if you want the
4B as a language model.

None of the three is auto-fetched, so `xwen fetch` is what puts one in the cache and an
uncached one is a 400 rather than an 8 GB download inside a request. There is no drafter
for this architecture. Plain decode measures 63.1 tok/s short-context and 55.9 at a
3890-token context, prefill 3416-3433 tok/s at 3890, both near their ceilings; it is a
correctness target rather than a throughput one, and the figures and their conditions are
in `docs/perf-state.md`.

```
xwen encode-text --model zimage-turbo-encoder --prompt "a cat on a windowsill" \
  --output /tmp/enc.safetensors --verbose
```

writes `hidden [T, 2560]` bf16 and `input_ids`, rendering the prompt through the
checkpoint's own chat template and truncating at the entry's 512 tokens. `--layer`
defaults to the recorded hidden-state index, 35 for Z-Image, and is refused above the
corrupt plane. The library entry point is `XwenModel::encode`, which is what the
diffusion pipelines call in process. `docs/qwen3-dense.md` has the architecture and
the measured verification numbers, `docs/zimage.md` has the encoder role and the
corruption.

**Flint** (2026-10-25) is a sixth GGUF checkpoint and the first language model here that
is not Qwen: Recursive's 40B-A2.5B coding-agent MoE, with its own vocabulary and chat
template.

| Full name | Repo | `--model` | Drafter |
| --- | --- | --- | --- |
| `Flint` | `ggml-org/Flint-GGUF`, Q4_K_M, 23.4 GB | `flint` | none |

```bash
xwen fetch --model flint
xwen chat --model flint
```

It is not auto-fetched, so `xwen fetch` puts it in the cache, and serve lists it and
selects it by full name only while it is cached. It passes a parity gate against
llama.cpp (`docs/parity.md`, "The Flint track"). Its attention and MoE glue run on Metal
kernels as of 2026-10-26, and a prompt is limited by `--max-ctx`, not memory. On serve a request with `tools` is a 400 until a parser
for Flint's tool-call format lands; the CLI renders tools in the prompt. The model always
decides for itself whether to think, so `--no-think` and `enable_thinking: false` do
nothing on it, and a `developer` message renders as Flint's own developer turn.

**Qwen4-35B-A3B** (2026-12-07) is a seventh GGUF checkpoint and the first here at Q8_0:
Qwen's 35B MoE with about 3B active, Apache-2.0. It runs on Flash-Next's graph, scaled
down, with its own tokenizer rules and its own chat template.

| Full name | Repo | `--model` | Drafter |
| --- | --- | --- | --- |
| `Qwen4-35B-A3B` | `ggml-org/Qwen4-35B-A3B-GGUF`, Q8_0, 3 shards, 49.0 GB | `qwen4-35b` / `qwen4-35b-a3b` | MTP head, 2.0 GB, off by default |

```bash
xwen fetch --model qwen4-35b
xwen chat --model qwen4-35b
```

The file is 49 GB and not 35 because Q8_0 is 8.5 bits a weight and an 11.5 GB n-gram
table rides along; 34.9 GB of weights are resident and the table is read from disk. It is
not auto-fetched, so `xwen fetch` puts it in the cache, and serve lists it and selects
it by full name only while it is cached. It passes a forced-replay gate against
llama.cpp, and its per-position logits on prompts up to 3851 tokens sit inside
llama.cpp's own Metal-against-CPU spread (`docs/parity.md`, "The Qwen4 track"). The
model trains to 1,048,576 tokens and is capped at 262,144 here, because nothing longer
has been checked against the reference; `--max-ctx` above that is an error, and serve
clamps `--context-length` with a warning. A GGUF of this model under another name is
recognized by its `tokenizer.ggml.pre` key (`qwen4`), and a file whose name and key
disagree does not load. Every prompt carries a reasoning-effort line, and
`--reasoning-effort` takes `low`, `high` (the default) or `xhigh` on it. Naming a level
turns thinking on; `--no-think` turns it off and cannot be combined with a level.
It decodes plain by default. ggml-org's MTP head is wired since 2026-12-12 and
`--draft official` attaches it ("Speculative decoding" below). Plain decode is 87.9
tok/s at a 596-token context and 82.8 at 3851, and prefill 3853 tok/s at 3851 tokens.
Drafted and greedy (`--temp 0`) it reads 98.8 on a short code prompt and 107.0 on a
short chat prompt, +10.6% and +19.6% over plain in the same rounds. At the default
sampling it pays on code with thinking off (+12 to +29% on four short prompts) and
reads below plain on most thinking prompts (twelve of seventeen, -14.5% at the lowest),
which is why it is not the default (2026-12-12, `pmset -g` reading `lowpowermode 2`;
`docs/perf-state.md` has the rest).

**One entry is not a language model at all** (2026-09-07): the Z-Image-Turbo diffusion
pipeline, which is what `xwen image` runs. Qwen-Image 2.1 joined it on 2026-09-21, on the
CLI and on the images routes (its section is below).

| Full name | Repo | `--model` | Role |
| --- | --- | --- | --- |
| `Z-Image-Turbo` | `Tongyi-MAI/Z-Image-Turbo`, whole repo | `zimage-turbo` / `z-image-turbo` | text-to-image, `xwen image` and the images route |
| `Qwen-Image-2.1` | `Qwen/Qwen-Image-2.1`, whole repo | `qwen-image-2.1` | text-to-image, `xwen image` and the images routes |
| `Qwen-Image-2.1-text-encoder` | `Qwen/Qwen-Image-2.1`, `text_encoder/` | `qwen-image-2.1-encoder` | encode-only, `xwen encode-text` |

Fifteen files, **32.9 GB** in total: the transformer is 24.6 GB of fp32 safetensors in
three shards, cast to bf16 at load so it is 12.3 GB resident; the VAE is 168 MB; the text
encoder is the 8.06 GB set above, listed on this entry too so one fetch leaves nothing to
download. It is not auto-fetched, and it is not a language model: `generate`, `chat`,
`batch` and the chat routes of `serve` refuse it with one sentence saying it is a
text-to-image pipeline, and it is never listed by `/v1/models`. What serves it is `POST
/v1/images/generations` (below, under Serve).

```
xwen fetch --model zimage-turbo
xwen image --prompt "a red bicycle against a white brick wall, golden hour" -o out.png
xwen fetch-lora midnight888/nsfwzimageturbo
```

`xwen fetch-lora` downloads one LoRA into `$XWEN_LORA_DIR` (default
`~/.local/share/xwen/loras`). Its source can be a direct HTTPS URL ending in
`.safetensors` or a Hugging Face `owner/repository` containing exactly one
root-level `.safetensors` file. Existing adapters are validated and reused;
downloads use a temporary file and are installed atomically. The resulting
filename can be passed directly to `xwen image --lora`.

`--width` and `--height` default to 1024, `--steps` to 8, and `--seed` is drawn and
printed when omitted. `--latents <file.safetensors>` injects a fixed latent for reference
comparisons: the file is read and its shape checked before anything loads, and the result
line then reports the latent instead of a seed, there being no seed to report.
`--cap-feats <file.safetensors>` injects the caption features too, and then the text
encoder is not loaded and the prompt is ignored; `--dump <dir>` writes the step-0 velocity
and the final latent beside the PNG, which is how a run is graded against the reference
dump by hand (docs/parity.md). Sizes must
be multiples of 16, with an image token count `(w/16) * (h/16)` that is a multiple of 32
and neither side past 8192 px. Memory admission additionally caps the area at
1,048,576 pixels: 1024x1024, 1024x768 and 512x512 are accepted; 1536x1024 is refused.
Larger areas need peak-memory measurements before this limit can be raised.

One image at 1024x1024 takes 22-25 s warm, of which 14-16 s is the eight transformer steps
and 1.4 s the VAE decode, the rest being load; 512x512 takes 8.1 s. A 1024x1024 step reads
1.35 s first and rises to 2.0-2.1 s by the eighth, after two days of work: 2026-09-07 moved
the transformer's linears onto xwen's Metal-4 tensor gemm (5.0-5.25 s to 3.6 s), and
2026-09-08 fused the rope, the modulation scale and the gated residual (to 2.15 s), then
put attention on the tensor units and the VAE on a direct conv kernel (the decode 5.2 s to
1.4 s). The ramp is quoted with the step because it is now larger than the plateau's gain,
which docs/perf-state.md explains. `XWEN_ZIMAGE_ATTN` selects the attention arm, `tensor`
(the default, xwen's Metal-4 kernel) or `flash` (the vendored steel copy, the previous
default) or `fused` (candle's SDPA) or `basic`; `XWEN_ZIMAGE_VAE=candle` runs the VAE on the
vendored conv chain instead of the direct kernel; `XWEN_ZIMAGE_LINEAR=candle` runs the
previous gemm path as a bisect arm; `XWEN_ZIMAGE_PROFILE=1` prints per-stage times for a
run. A non-default arm is named in the startup log and the default is silent. The
transformer is graded against a diffusers fp32 dump (`tests/zimage_parity.rs`,
docs/parity.md).
`docs/zimage.md` is the architecture and the traps, `docs/records/zimage-pipeline.md` the
arcs, `docs/perf-state.md` the timings and their conditions.

`xwen image --model qwen-image-2.1` runs Qwen-Image 2.1, a 7.12 B single-stream
transformer with a Qwen3-VL-8B text encoder and an RGBA VAE. The weights are under the
Qwen Research License, which is non-commercial and binds the weights, not the images made
with them. xwen fetches them from the hub and redistributes nothing.

```
xwen fetch --model qwen-image-2.1
xwen image --model qwen-image-2.1 --prompt "a fisherman mending nets at golden hour" -o out.png
```

The fetch is 15 files and **33.1 GB**: 14.2 GB of bf16 transformer in two shards, a 1.35 GB
f32 VAE, and the 17.5 GB text encoder, which ships as the whole vision-language model
though only its text stack is read. `--steps` defaults to 40 here, which is what the
reference pipeline samples with, against 8 on Z-Image. Both sides must be multiples of 32
and the default is 1024x1024. Memory admission caps the area at 1,048,576 pixels as it
does for Z-Image. The model is native at 2048x2048, and the cap stays until the peak of a
larger run has been measured. The encoder is loaded, run once and released before the
transformer loads, so the two are never resident together. `--latents`, `--cap-feats` and
`--dump` work as they do for Z-Image, with a `[1, 64, H/16, W/16]` latent and `[T, 4096]`
caption features. `--init`, `--mask`, `--control` and `--lora` are Z-Image mechanisms and
are refused for this model before anything loads. Reference images and editing are not
wired yet. `xwen serve` renders it when a request names it (below, under Serve).

The decoder draws an alpha plane. The PNG is RGBA when at least 10 pixels are clear
(alpha 8 or under), which is what the model card's transparency prompt produces ("This is
an RGBA image with transparency. ... The image has alpha channel and the background is
transparent."). Any other image is written as RGB: an ordinary prompt leaves the alpha
plane at 250-255, close to opaque and not worth handing to a viewer as translucency. The
run prints the lowest alpha and the clear-pixel count so the choice is visible.

The transformer, the VAE and the encoder are graded against diffusers fp32 dumps
(`tests/qwen_image_parity.rs`, `tests/qwen_image_encoder.rs`). No timing is published yet.
`XWEN_QWEN_IMAGE_ATTN=basic`, `XWEN_QWEN_IMAGE_LINEAR=candle`,
`XWEN_QWEN_IMAGE_CACHE=off` and `XWEN_QWEN_IMAGE_VAE=candle` are the bisect arms. The VAE
decodes on xwen's direct conv kernel by default (`xwen`), which builds no im2col buffer;
`candle` is the slower arm it is checked against, and it peaks about twice as high at
1024x1024.

Image controls use the same pipeline and image-engine queue. An init image selects
img2img; adding a white-repaint mask selects inpainting. Strength defaults to 0.6
without a mask and 1.0 with one. Source dimensions are used when size is omitted,
snapped to the existing size rule. Eight steps at strength 0.6 starts at index 3
and runs five forwards; the result reports that index. Strength zero preserves
the source image. Mask blur is Gaussian sigma in output pixels, and pixels
outside the mask are preserved after decode.

```bash
xwen image --prompt "a watercolour landscape" --init source.png --strength 0.6 -o variation.png
xwen image --prompt "a red bicycle" --init source.png --mask repaint.png --mask-blur 8 -o edit.png
xwen image --prompt "Pixel art style. A harbour" --lora /path/style.safetensors:0.8 -o styled.png
xwen image --prompt "a stone house" --control photo.png --control-type canny --control-scale 0.75 --control-window 0:0.8 -o controlled.png
```

`--lora name[:weight]` is repeatable. A name is a local file or a file under
`$XWEN_LORA_DIR` (default `~/.local/share/xwen/loras`), with `.safetensors` optional
in that directory. Transformer adapters are merged at load, including attention
Q/K/V and embedder/refiner projections. Changing the adapter set reloads the
pipeline from the base weights. Unknown targets and unsupported adapter formats
are errors.

`GET /v1/images/loras` lists the top-level `.safetensors` files in that LoRA directory.
Every request scans the directory again, so adding, replacing, renaming or removing a
file needs no server restart. The response uses `Cache-Control: no-store`:

```json
{"object":"list","data":[{"name":"portrait.safetensors","path":"/srv/loras/portrait.safetensors","size_bytes":170000000}]}
```

Use `name` for display and pass the absolute `path` as `loras[].name` in a render
request. This selects the listed file even if the server's working directory contains
another adapter with the same name. Results are sorted by name and include symlinks
to files. A missing directory returns an empty list; an
unreadable directory or a path that is not a directory returns an error. Listing reads
file metadata, not adapter weights; compatibility is checked when rendering. It uses
the image API's authentication policy and does not load models or wait for a render.

`POST /v1/images/render` is the native JSON endpoint. `model` is a pipeline's full name
as on the OpenAI routes, and absent means Z-Image-Turbo; with `Qwen-Image-2.1` the
request is a prompt, a size, `steps`, `seed` and `n`, and `init_image`, `strength`,
`mask`, `mask_blur`, `control` and a non-empty `loras` are each a 400 naming the field
(`"loras": []` is accepted). Image strings accept local
server paths, plain base64 or image data URLs. Unknown fields, including nested
fields, return 400. The response has a `data` array with `b64_json`, `seed`,
`start_step` and, for control requests, `control_map`. `n` can request up to four
images; successive seeds increment by one.

```json
{
  "prompt": "a stone house at dusk", "n": 2, "seed": 4711,
  "init_image": "/path/source.png", "strength": 0.6,
  "mask": "/path/repaint.png", "mask_blur": 8,
  "loras": [{"name": "style", "weight": 0.8}],
  "control": {"image": "/path/photo.png", "preprocess": "canny", "scale": 0.75, "start": 0.0, "end": 0.8}
}
```

`POST /v1/images/preprocess` takes `{"image":"...","type":"canny"}`;
`pose` and `depth` are also supported. It returns the map before generation so
it can be inspected or edited. `--control-type` accepts those three types and
`none`, which uses a prepared map unchanged. Pose uses DWPose whole-body keypoints;
depth uses Depth Anything V2 Small. Both run locally and require cached weights.

ControlNet is optional and uses the Fun Union 8-step full or lite files. Set
`XWEN_CONTROLNET_FILE` to an official file path, or cache the recommended lite
file with:

```bash
bun scripts/hf-fetch.ts alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1 Z-Image-Turbo-Fun-Controlnet-Union-2.1-lite-2602-8steps.safetensors
bun scripts/hf-fetch.ts yzd-v/DWPose yolox_l.onnx dw-ll_ucoco_384.onnx
bun scripts/hf-fetch.ts jeroenvlek/depth-anything-v2-safetensors depth_anything_v2_vits.safetensors
```

The first file is ~2 GB; full is ~6.7 GB. Pose weights total ~351 MB and depth
~99 MB. Requests never download them. Control scale defaults to 0.75 and its
window to `[0, 0.8)`, measured over the full schedule. Init image plus mask plus
control selects trained inpainting. Guidance and negative prompts remain
unsupported on Turbo.

The OpenAI compatibility surface also accepts multipart
`POST /v1/images/edits` and `/v1/images/variations`. Its mask uses OpenAI's
transparent-repaint convention; the native endpoint and CLI use white-repaint
masks. Edits use strength 1.0 with a mask and 0.6 without one; variations use
0.6. Both routes are Z-Image's image-to-image, so `model: Qwen-Image-2.1` on either is
a 400: editing from reference images is a separate path that is not wired yet. The GUI
and CFG phase remain outside this implementation.

**`--model` is the one flag that names a checkpoint (2026-09-21)**, on every
subcommand: a registry alias or full name (`--model 27b`, `--model Qwen3.6-27B`), or a
path. A value is read as a name first and a path second, so a file or directory named
like an alias is reachable as `./27b`, and a value that is neither fails saying so for
both readings. A path may be a GGUF or a safetensors directory (a directory, a
`config.json` inside one or a `*.safetensors` inside one all resolve to the same set),
and then the file decides which checkpoint it is. Nothing on the command line can say
otherwise. `serve.toml`'s `model` key takes the same values.

## Thinking, effort and sampling

Thinking is on by default everywhere except batch: the prompt ends inside an open
`<think>` block and the reply's reasoning is split from its answer. `xwen generate` and
`xwen chat` take `--no-think` (the prompt closes an empty think block; the reply is all
answer) and `--reasoning-effort <low|medium|xhigh>` — a Qwen 3.8 chat-template parameter
that renders a system-preamble instruction (`xhigh` is the template's own default;
`medium` renders nothing). Qwen4-35B-A3B's template has the parameter too, with the
levels `low`, `high` (its default) and `xhigh`; a level the checkpoint's template lacks
is an error naming the ones it has. On a 3.6 checkpoint `--reasoning-effort` is a startup error:
that template has no such parameter, and inert flags are refused rather than ignored.
Both flags are also rejected with `--raw`, which never renders a template, and
`--no-think` rejects a nonzero `--min-think`/`--max-think` — both budgets govern the
`<think>` block a no-think prompt closes itself.

Each checkpoint renders under its own template dialect (`Model::chat_dialect`,
2026-08-19): besides the effort preamble, the 3.8 template defaults `preserve_thinking`
to true where 3.6 defaults it false, and no longer parses inline `<think>` blocks out of
assistant content. Details and evidence in decisions.md "Tokenization, chat, tool
calls".

**Sampling defaults are keyed to thinking mode**, per the official model cards and
identical across all four checkpoints: thinking temp 1.0 / top_p 0.95 / top_k 20,
non-thinking 0.7 / 0.80 / 20. Explicit flags, config keys and request fields always win;
a server-configured sampling value pins one number for both modes, unset lets each
request use its mode's own.

**`presence_penalty` is the one default that is also keyed to the checkpoint**, and it
is on. Every card asks for 1.5 without thinking; with thinking, only Qwen3.6-35B-A3B
does, and the other three ask for none. It subtracts that much from the logit of every
token the current reply has already produced, once per distinct token however many
times it appeared, before temperature and before any cut — vLLM's semantics — and it
applies in greedy mode too. The scope is the reply: the prompt and earlier turns are
outside it, reasoning tokens are inside it. Set it with `--presence-penalty` on
`generate`/`chat`/`serve`, `presence_penalty` under `[sampling]` in a serve config, the
OpenAI or native `presence_penalty` request field, or an item's `sampling` block in a
batch payload; `0` turns it off. Drafters propose unpenalized and only the target's
verify draw is penalized, so `--draft` and `--no-draft` still produce the same tokens
under the same seed. On the plain decode path the penalty is scattered into the logits
on the GPU, so a default-on run costs no measurable decode speed.

**`top_k` follows llama.cpp's spelling**: `0` means no top-k cut at all (the whole
vocabulary stays eligible and only `top_p` narrows it) and `1` is greedy.

On the serve side, requests pick thinking per dialect: Anthropic `thinking`, native
`thinking`, OpenAI `reasoning_effort` — which drives both the think-token budget
(none/minimal/low/medium/high/xhigh/max) and, on 3.8 and Qwen4-35B-A3B, the template
preamble (nearest-mapping the levels the template lacks). The OpenAI dialect also accepts
`chat_template_kwargs` with `enable_thinking`, `preserve_thinking` and
`reasoning_effort` (the official Qwen card's shape; strictly validated — an unknown key,
wrong type, or off-scale level is a 400, unlike the sampling params this dialect accepts
and drops). The native dialect takes `reasoning_effort` and `preserve_thinking`
directly. A request-level template effort — the kwarg or the native field — on a 3.6
target is a 400 naming the model, the same rule as the CLI flag; the top-level OpenAI
field stays accepted there (it carries budget semantics on every checkpoint). On a
Qwen4-35B-A3B target a request that names a level thinks at that level whatever the
server's thinking default, as the template does; a level beside an explicit thinking
off is a 400, and `"off"` is itself an accepted value there, in the kwarg and in the
native field. On that target the OpenAI route also reads `reasoning` when
`reasoning_content` is absent, joins the text parts of a content array without a
separator, and answers 400 to audio, video and unknown content parts and to a tool that
is not an object, all of which is what its template does.
`[thinking] effort` in a serve config, or `serve --reasoning-effort`, sets a
server-wide template-effort default (inert-but-legal on the 3.6 checkpoints, and mapped
to the nearest level the served checkpoint has, with a line in the startup log); the
Anthropic dialect has no per-request effort field, so that default is what its
requests get. Replayed reasoning is passed through to the renderer on every assistant
turn; each checkpoint's `preserve_thinking` rule decides what renders (3.6 drops
superseded reasoning, 3.8 keeps it).

## Speculative decoding

The three qwen35 checkpoints ship a drafter and speculate, in one of **two kinds**;
Flash-Next ships none and decodes plain, saying so in a startup line. Qwen4-35B-A3B
has an MTP head of its own since 2026-12-12, off by default (below). The Qwen 3.6
pair carry DFlash sidecars: block drafters that propose a whole block out of one forward,
so depth is nearly free (`--draft-max` defaults to 15, a structural ceiling rather than a
fitted number). Qwen3.8-27B carries a first-party MTP head, which is a different shape —
one extra transformer layer that chains a forward per step and feeds itself, so depth
costs linearly and is fitted rather than capped (4).

Drafting is **opt-out** as of 2026-07-29: a zero-flag run speculates with the
checkpoint's official sidecar where one exists (which the default checkpoint's does
not), `--no-draft` decodes plain, and `--draft <gguf>` swaps in
a custom drafter. Speculation is decided **per checkpoint, not per process**: a server
drafts for each checkpoint it loads with that checkpoint's own sidecar, and the
dashboard's `draft` cell reports what the LOADED checkpoint is doing rather than what was
configured. The default costs a sidecar load per run (3.5 GB on the 27B, 0.8 GB on the
35B-A3B, 3.2 GB on the 3.8-27B).

**On Qwen4-35B-A3B drafting is OFF by default**, and `--draft official` (or
`[draft] enabled = true` / `path = "official"` in a serve config) turns it on. The
drafter is ggml-org's `mtp-Qwen4-35B-A3B-Q8_0.gguf`, 2.0 GB: one extra trunk-style layer
that chains a forward per step, at `--draft-p-min` 0.5, `--draft-max` 3 and no
auto-pause. It was on by default for one commit on 2026-12-12 and reverted the same day.
Greedy, over twenty prompts of code and chat from 60 to 20,000 tokens, it read at or
above plain on every one with a steady plain pair, from +0.6% on short chat to +22% on
short code (two paired rounds, 256 tokens, `lowpowermode 2`, shared machine). But a run
without flags samples. At the default sampling with thinking on it reads below plain
on twelve of seventeen prompts, from -14.5% to +15.9%, with 48 to 79% of drafted tokens
accepted. With thinking off, code still pays (+11.9 to +29.2% on four short prompts)
and chat reads +3.0%, -7.9% and -9.7%. So it pays under greedy decoding and on code
without thinking. `--draft-pause-margin 1.0` holds the loss on the other
prompts to about 4% and costs 4 to 8 points where drafting pays. With the flag, the
CLI fetches the sidecar on first use, and `xwen serve` fetches it at startup when this
checkpoint is the served one and never inside a request. Its head keeps no cache image,
so on serve a conversation that rewinds or is paged out decodes plain from there until
it prefills from zero.

**On the 35B-A3B the default is OFF as of 2026-09-06**, and it is the only checkpoint
where opt-out and opt-in differ. Its drafted arm now reads below plain at every length
(-8% at 1k tokens deepening to -37% at 16k, and -4% on a 256-token code prompt) because
plain decode gained 10.3% from the router gemv while the table below was fitted against
the older level. The sidecar still ships and still works: `--draft official` on the CLI,
or `[draft] enabled = true` / `path = "official"` in a serve config, attaches it, and
either one also attaches it on every other checkpoint that server loads. A zero-flag run
says which it is doing in a startup line. The fitted floor and depth are deliberately
left where they are — a retune is what decides whether the default comes back.

Measured over plain decode on the same machine state (greedy, 128 tokens, warm, medians
of 3 reps, arms interleaved, `lowpowermode 0` on AC):

| Checkpoint | code | chat | acceptance | fitted |
| --- | --- | --- | --- | --- |
| `Qwen3.6-27B` | +46 to +52% | +46 to +52% | 78-86% | 2026-08-08 |
| `Qwen3.6-35B-A3B` | +26 to +28% | +15 to +17% | 68-74% | 2026-08-08, superseded 2026-09-06: below plain, off by default |
| `Qwen3.8-27B` | +44 to +45% | +37 to +38% | 78-80% | 2026-08-15 |

The 35B-A3B's PLAIN decode level moved on 2026-08-30 (105.1 → 114.4 tok/s, the
beta|alpha fold at 0261e17) and twice on 2026-09-06 (113.2 → 115.0, the fused MoE
shared expert; then 115.1 → 127.0, the router gemv); the gains in this table were fitted
against the oldest of those levels
and have not been re-swept, so read them as gains over their own sweep's plain arm.

Acceptance trades against draft length, so raising `--draft-p-min` buys acceptance and
loses tok/s. Ranges span the medians each shipped configuration was measured at; compare
a drafted number only against the plain arm of its OWN sweep, never against another
session's.

**Both defaults are per-checkpoint.** `--draft-p-min` is 0.5 on the 27B, 0.3 on the
35B-A3B, 0.7 on the 3.8-27B and 0.5 on Qwen4-35B-A3B (`Model::draft_p_min_default`);
`--draft-max` is 15 on the two block drafters, 4 on the 3.8-27B's MTP head and 3 on
Qwen4-35B-A3B's (`Model::draft_max_default`). The 27B's target forward is expensive, so it wants short confident drafts; the
35B-A3B's is cheap enough to profit from drafting deeper at lower acceptance. On the
3.8-27B depth is the knob that matters and the floor barely does — across a 3x3 sweep the
floor moved throughput by at most 1.8% at fixed depth where depth moved it 12%. Passing
either flag, or `draft.p_min` / `draft.max` in a serve config, overrides it — and since
one server loads whichever checkpoint a request names, an explicit value pins one setting
for every checkpoint it serves; leave them unset to give each its own.
`--draft-pause-margin` is per checkpoint as of 2026-12-12: 1.0, and 0 on Qwen4-35B-A3B,
where pausing measured slower than never pausing on greedy runs
(`Model::draft_pause_margin_default`). Under sampling 1.0 loses less where drafting
loses and gains less where it pays, and the registry value stays 0.
Unset, it resolves per checkpoint; a given value pins one margin for every checkpoint a
server loads. `--draft-ctx` defaults to 8192 positions, and to the whole usable context
on Qwen4-35B-A3B. `bun scripts/retune-draft.ts` re-fits
these and prints recommendations; it never edits a default. See docs/decisions.md
"Speculative decoding".

`--draft` should reproduce `--no-draft`; `bun scripts/spec-equivalence.ts` checks that on
the four drafting checkpoints (skipping, with a line, one that is not cached) in two
modes. **Greedy is the gate**, and it runs two arms. The exact arm
(`XWEN_VERIFY_ROWWISE=1`) verifies a draft as one-token decode steps, and its text must
be byte-identical to plain. The batch arm is what ships: its text must be identical too,
except that a fork is excused when plain decode held its pick there by less than 0.5
logit. The batched verify forward reassociates its f32 sums differently from the
single-token forward, so at a near tie the two can pick differently; on Qwen4-35B-A3B
the code prompt forks at token 37 on a tie plain held by 0.25. Sampled mode at a fixed
seed is a diagnostic and is not exact. See `docs/parity.md`, "The drafting equivalence
gate".

`generate --stats` on a drafted run prints, after the prefill and decode lines: the
plain, drafted and full-accept rounds each with their tok/s, the drafted-round speedup
and an estimated net gain, a `spec:` line with rounds, paused rounds, drafted, accepted
and rejected tokens, the verified positions with draft and verify time, the accept
shapes (full, partial, zero) and the deepest position, the head sync rows and their cost
for a chain head, and how many verify spans ran batched or as decode steps.

## Batch

`xwen batch` answers N chat items that share a prompt prefix: one JSON request on
stdin, one JSON response on stdout, progress lines on stderr. The shared prefix is
prefilled once and the KV cache snapshotted there; every item restores that snapshot
and prefills only its own tail, so nine questions about the same document cost one
prefill of it rather than nine. The checkpoint comes from the payload, not a flag — or
from `-m <gguf>`'s own identity when one is given, with the payload's name as the
cross-check. A payload naming nothing gets the default checkpoint, Flash-Next included:
those snapshots carry the qwen4exp recurrent state as of 2026-08-30, so this surface no
longer has a checkpoint it refuses.

```bash
xwen batch < request.json > response.json
```

```json
{
  "model": "Qwen3.6-35B-A3B",
  "defaults": { "max_tokens": 32 },
  "items": [
    {
      "id": "sentiment",
      "messages": [
        { "role": "system", "content": "You classify support email." },
        { "role": "user", "content": "<the email>\n\nOverall sentiment?" }
      ],
      "schema": {
        "type": "object",
        "properties": {
          "label": { "enum": ["positive", "mixed", "negative"], "include_score": true }
        },
        "required": ["label"],
        "additionalProperties": false
      }
    }
  ]
}
```

```json
{
  "model": "Qwen3.6-35B-A3B",
  "items": [
    {
      "id": "sentiment",
      "content": "{\"label\":\"mixed\"}",
      "text": "{\"label\":\"mixed\"}",
      "json": { "label": { "value": "mixed", "score": 0.5601 } },
      "finish_reason": "stop",
      "usage": { "prompt_tokens": 349, "cached_prefix_tokens": 317, "completion_tokens": 9 }
    }
  ],
  "stats": {
    "shared_prefix_tokens": 317,
    "snapshot_ms": 148.3,
    "items": 1,
    "prefill_tokens": 391,
    "prefill_ms": 361.0,
    "decode_tokens": 9,
    "decode_ms": 92.0,
    "load_ms": 3470.0,
    "total_ms": 1828.0
  }
}
```

An item takes `messages`, an optional JSON `schema` (constrained decode), `thinking`
(`false` / `true` / a string to inject), `reasoning_effort` (`"low"` / `"medium"` /
`"xhigh"` — the 3.8 template's levels, defaulting to the template's own `xhigh`;
Qwen4-35B-A3B takes `"low"` / `"high"` / `"xhigh"` and `"off"`, defaults to `high`, and
an item that names a level thinks at it; a level the checkpoint's template lacks fails
the whole batch before the model loads, and supplying one on a 3.6 checkpoint fails the
item, since that template has no such parameter), an assistant `prefill`, `max_tokens` and `sampling`; `defaults` sets any of
them batch-wide. Batch sampling is greedy and thinking is off unless a request says
otherwise — both differ from the chat surface on purpose (docs/decisions.md "Batch").

**`presence_penalty` is the exception to "batch has its own defaults", and it is on.**
It is not inert at temperature 0 (greedy takes the argmax of the penalized row), so it
does not get the treatment `top_k`/`top_p`/`seed` get; instead an item that names none
takes the checkpoint's card value for its OWN thinking mode, the way every other
surface resolves it. Thinking is off by default here and every card asks for 1.5
without thinking, so **an item that says nothing about sampling now decodes with
`presence_penalty` 1.5 where it used to decode unpenalized** — a visible change to what
a batch answers, though a batch stays as reproducible as it was, the penalty being a
function of what the reply has already emitted. Spell `"sampling": {"presence_penalty":
0}` on the item, or in `defaults` for the whole request, to get the old behaviour back.
An item that decodes under a `schema` takes 0 unless it names a value: under a grammar
mask the tokens a reply repeats are the document's own punctuation, and penalizing them
tilts a greedy pick between two structurally legal continuations. Scored fields
(`schema` with `include_score`) are drawn unpenalized whatever the item says: nothing is
emitted token by token there, so there is no history for a per-token penalty to be
measured over.

Per-item failures land as `error` on that item and the rest of the batch still runs.

**`shared_prefix`.** A request-level string prepended verbatim to every item's first
message content, so a large shared document is spelled once on the wire instead of once
per item. Purely a body-size measure: the prompts (and answers, and scores) are
byte-identical to writing the document into every item, and the one-prefill snapshot
above works the same either way.

**`include_score`.** Annotate an enum or boolean property with `include_score` and the
item leaves the grammar path: xwen writes the JSON skeleton itself and picks each
field's value by scoring every allowed option against the model, reporting
`{"value": …, "score": …}` instead of a bare value (`"all"` adds the full `scores`
table and the `escape`). `escape` is the probability the model would rather have
written something NO option opens, measured over the whole vocabulary at the field's
choice point with formatting factored out — whitespace-led spellings of an allowed
value count as that value, pure-whitespace layout tokens count as neither side
(2026-08-11; before that it was raw opener mass and read ≈1 on a document's first
bare-literal field). v1 accepts a flat all-required object of enum/boolean fields and
refuses anything else by name.

`XWEN_BATCH_NO_CACHE=1` runs every item from a reset cache — the A/B lever for what the
snapshot saves (35B demo: 1203 ms cached vs 1989 ms cold). The two arms decode the same
answers but not always the same bytes; see docs/decisions.md "Batch".

`bun scripts/classify-demo.ts` is the worked example: one support email classified along
nine taxonomies as nine batch items, with ground truth embedded, run on both checkpoints
through `POST /xwen/v1/batch` — against a server already running on the default port (or
`--url`), else one the script spawns and tears down itself. Running both checkpoints
through one server is a deliberate exercise of the checkpoint swap.

## Serve

`xwen serve` runs an HTTP server over the engine. Routes: `POST /v1/messages` (+
`/v1/messages/count_tokens`) in the Anthropic dialect, `POST /v1/chat/completions` and
`POST /v1/images/generations` in the OpenAI dialect, `POST /xwen/v1/generate` and
`POST /xwen/v1/batch` (the native surface), `GET /v1/models`, `GET /health`. `xwen serve
--init` writes a commented config template; every setting is also a flag.

**Images (2026-09-07).** `POST /v1/images/generations` renders through Z-Image-Turbo in
the OpenAI images shape, when the checkpoint is in the cache (`xwen fetch --model
zimage-turbo`; an uncached one is a 400 naming that command). The same handler answers
`/images/generations` and `/proxy/openai/images/generations`. It runs on its own thread
beside the language engine, loads on the first request and unloads after `idle_unload`
like a language model, one render at a time with four queued at most; `/health` reports
it as `image_model_loaded`. Fields: `prompt`, `size` (`WxH` or `auto`, default 1024x1024),
`n` (1 to 4), `seed`, `steps` (default 8), `response_format` (`b64_json` only); `model` is
a pipeline's full name or absent (next paragraph), and anything the ComfyUI dropdown says
on the proxy path. A negative prompt or a guidance scale is a 400, since Turbo runs without
guidance and would ignore them silently. `--image-steps <N>` (config `image.steps`, 1 to 50) sets the step
count for every request that names none, which is how a client with no step field of its
own renders at 4 or 6. 1024x1024 measured 49 s warm and 80 s cold with load included,
both taken before the four performance arcs of 2026-09-07 and 2026-09-08 cut the render
from about 47 s to 15.5-17.5 s; the route has not been re-timed since.

**Two image pipelines, one resident (2026-09-21).** `"model": "Qwen-Image-2.1"` on any of
the three generations paths, or on `/v1/images/render`, renders with Qwen-Image 2.1;
`Z-Image-Turbo` or no `model` renders with Z-Image-Turbo as before, and the response's
`model` names whichever did. Its defaults are its own: 40 steps (`--image-steps` is
Z-Image's eight-step figure and does not apply to it), both sides multiples of 32, the same
1,048,576-pixel cap. A non-blank negative prompt or a non-zero guidance scale is a 400 here
too, the route serving it without classifier-free guidance (a blank one and a scale of 0
pass, as they do for Z-Image); a prompt past 4096 tokens is a 400; an
uncached checkpoint is a 400 naming `xwen fetch --model qwen-image-2.1`. The PNG is RGBA
when the render has a transparent region, by the same rule as `xwen image`. Only one
pipeline is resident: a request for the other one unloads the resident one first, through
the same drain the idle unload uses, and `/health` names it in `image_model` beside
`image_model_loaded` (`null` when none is). Qwen-Image 2.1's text encoder is 15.7 GB
beside a pipeline of the same size, so it is loaded for each request, run once and
released, and only the transformer and VAE stay resident between requests.

`GET /v1/images/models` (also `/images/models` and `/proxy/openai/images/models`) lists
the image pipelines that are in the cache, which is every one a request can name without a
400. `/v1/models` lists language models only and none of these. One entry:

```json
{"id": "Qwen-Image-2.1", "object": "model", "default": false,
 "default_steps": 40, "max_steps": 50, "default_size": "1024x1024",
 "size_multiple": 32, "size_rule": "both sides multiples of 32",
 "max_pixels": 1048576, "max_references": 0,
 "controls": {"init_image": false, "mask": false, "control": false, "loras": false}}
```

`default` marks what a request without a `model` runs, `default_steps` is what a request
without a step count renders at (so Z-Image's follows `--image-steps`), `controls` says which inputs of
`/v1/images/render` the pipeline has a path for, and `max_references` is how many
reference images an edit may carry, zero until editing is wired.

**Memory ownership (2026-09-09).** Language and image engines take turns holding
models, including while idle. A waiting engine or another updated Xwen process
requests an unload; the active request finishes, then the model, host caches and
GPU buffers are released before the next load. This also covers `generate`, `chat`,
`batch`, `encode-text`, `image`, `logits-dump` and `spec-verify-bench`. An idle server
can yield to a CLI command. Older binaries and other inference applications do not
participate: stop older Xwen processes before using this build.

Admission checks estimated allocation peaks against current system use, with physical
RAM as the ceiling; when the kernel's pressure level is unreadable it reserves at least
16 GiB or 10% of RAM, whichever is larger. The pressure level itself is recorded and
never acted on (2026-09-14): a warning or critical reading cancels nothing, evicts
nothing and refuses nothing. An over-budget reading is polled for up to 10 s before it
is a refusal, because the counter lags a released model by up to seconds; on the serve
engines the wait ends early when the request is cancelled or the server shuts down, while
the loaders, KV growth and `xwen image` wait the full window. Image disconnects cancel queued and running work; a submitted GPU
command must still finish. Image memory refusals return 503 with `Retry-After: 5`;
unsupported image area returns 400. Switching engines discards warm conversation
caches, so the next language request may need a full prefill.

`~/.local/state/xwen/memory.jsonl` records pressure, process footprint, admission
estimates and allocation events without prompts. It keeps at most roughly 16 MiB,
clearing the file at that limit; collect it promptly after an incident. Metal
allocation counters appear at device events. These estimates are conservative
policies, not measured peak guarantees. [Design and verification](docs/records/memory-safety.md).

```
curl -sS http://127.0.0.1:8080/v1/images/generations \
  -H 'content-type: application/json' \
  -d '{"prompt":"a red bicycle against a white brick wall, golden hour","size":"1024x1024","seed":7}' \
  | jq -r '.data[0].b64_json' | base64 -d > out.png
```

ComfyUI on another machine needs nothing installed: start it with `--comfy-api-base
http://<this mac>:8080` and its stock OpenAI image node renders here (`docs/zimage.md`
"Serving"). Run without an `api_key` for that: the node sends none and would get a 403.

**One server serves every checkpoint (2026-08-11).** `--model` picks the
DEFAULT checkpoint; any request may name another one and the engine lazy-loads it,
imaging the live conversation out first (the same path an idle unload takes) — one
model resident at a time, always, and `idle_unload` applies to whichever is loaded.

`GET /health` says which one that is: `model_loaded` is the readiness bool it always
was, and `model` names the resident checkpoint the same way `/v1/models` does, or is
`null` before the first lazy load and after every unload. Both come from one read of one
cell, so the pair cannot disagree. The dashboard leads with the currently loaded
checkpoint, including Z-Image-Turbo, or `unloaded`. Its next line shows the current
language slot's used context and resolved limit; diffusion has no language slot.
Queue and history share five columns: time, API, model, outcome and inference
statistics. Text rows show cached/new/output counts and measured rates; image rows
show dimensions, completed images, executed steps and phase times. Batch rows show
counts and total duration. Statistics wrap on narrower terminals.

Prefill rates count only forwarded tokens and stop the timer after GPU completion.
Live prefill rates update at snapshot or prompt boundaries; progress ticks between
those boundaries carry no new throughput measurement. Image progress advances per
completed image. [Activity display and timing limits](docs/records/serve-activity.md).

**On the wire a checkpoint has exactly one name: its full name** (`Qwen3.6-27B`,
`Qwen3.6-35B-A3B`, `Qwen3.8-27B`, `Qwen3.8-Flash-Next`, since 2026-09-07 `Qwen3-4B`
and `Qwen3-4B-Instruct-2507`, and since 2026-12-07 `Qwen4-35B-A3B`) — 2026-08-14. The CLI's short
aliases are a CLI spelling and are refused by every API. Selection by surface:

- `GET /v1/models` lists each checkpoint once, the served one first, under exactly the
  string a `model` field selects it by — every listed id is selectable, which is the
  point of a listing. Flash-Next is listed only while its shards are in the HF cache,
  for the same reason: it is the one checkpoint a request may not download, so listing
  it uncached would list an id that is a 400, and the two Qwen3-4B language models are
  listed on the same rule. The Z-Image encoder is never listed at all: it is not a
  language model and every generating surface refuses it. A served GGUF that is none of
  the official checkpoints (a custom `--model` path) leads the list under its file name,
  which is then its only id, and a served safetensors directory does the same.
- The compat dialects, `/v1/messages/count_tokens` and `/xwen/v1/batch` all resolve
  `model` the same way: absent or empty means the served file, this server's own id
  means the served file, another checkpoint's full name selects that checkpoint out of
  its own hub file, and anything else is a 400 in that dialect's error format naming the
  valid ones. The response echoes the canonical name of what answered, not the client's
  string.
- `/xwen/v1/generate` carries no model field and always runs on the served file.

An SDK's own model id (`gpt-4o`, `claude-…`) is therefore a 400 rather than a silent
answer from whichever checkpoint happened to be the default; point the client at a full
name, or omit the field.

Anthropic usage splits the prompt into disjoint buckets: `input_tokens` is zero,
`cache_read_input_tokens` is the reused prefix, and `cache_creation_input_tokens` is
the remainder prefilled into xwen's KV cache. Add all three for the prompt size.
`/v1/messages/count_tokens` returns that full size directly. Streaming reports the
split before prefill finishes, so an interrupted request can overstate cache creation.

**A custom GGUF answers under its own id and no other.** If the served file is none of
the official checkpoints, it is served as its architecture's checkpoint (a startup line
says which) but reported and selected by its file name — and a request naming an
official checkpoint gets that checkpoint's real hub file, downloading it if need be,
rather than these weights under an official name.

Swapping costs a full model load (~3 s warm) plus losing the outgoing checkpoint's warm
KV slots, so interleaving checkpoints request-by-request is legal but slow. The on-disk
prefix cache stays bound to the default checkpoint; the other checkpoint runs without
it. A requested checkpoint (or its drafter) missing from the HF cache is downloaded
inside the request — a one-line notice in the server log; hf-hub's byte-level progress
bar goes to raw stderr, so under `--tui` it draws over the dashboard (TODO.md).
Flash-Next is the exception: 111 GB is not something a stranger's request gets to start,
so an uncached one is a 400 naming `xwen fetch` instead. Qwen4-35B-A3B follows the same
rule, for the model and, when a drafter was asked for, its sidecar: an uncached sidecar
is a line in the server log and plain decoding, never a download inside a request.

Warm conversations are bounded by host RAM, not by a count: `--cache-budget <GiB>` /
`[cache] budget_gib` (default 8) is what the warm images may add up to — every slot's
snapshots, full-attention image and drafter planes, the live slot's retained ones
included, a shared image counted once — and after every page-out the least recently used
cold conversations are dropped until they fit. Never the live one and never the one that
just left the GPU cache, so a single image larger than the budget is kept. A Flash-Next
image is 30 KiB per token plus a 113 MiB floor, so the default holds five or six agent
sessions of 15-60k tokens or one at the full context. `--cache-slots` / `[cache] slots`
(default 8) is only the hard cap on their number; 1 turns multi-conversation reuse off. A
budget of 0 means unbounded, and then the cap alone bounds the set: up to eight
full-context images, about 64 GiB on Flash-Next. `bun scripts/cache-hitrate.ts --model
Flash` reads the hit rate off the metrics log, by how many other sessions ran in between.

Request bodies are capped at 100 MB (real cost is judged in tokens by the queue and
`context_length`, not in bytes). `context_length` — default: the checkpoint's trained
256k window — is a ceiling, not an allocation: the KV cache starts at 8k positions and
grows on demand as a conversation lengthens, and an idle unload drops whatever it grew
to, so the next load starts small again. The one-shot CLI commands' `--max-ctx` works
the same way and defaults to 131072. Either way the ceiling is trimmed at load to the
context the file was actually converted with, with a line saying so — a blessed
checkpoint's 262144 leaves both defaults untouched, and one converted smaller is run
inside its own window rather than past its rope table.

`--prefill-chunk <tokens>` / `prefill_chunk` is how many prompt tokens go into one prefill
forward. Unset, the width follows the conversation: the architecture's fitted chunk (2048
on the MoE checkpoints, 512 on the dense ones) up to 49,152 tokens of context, halved for
each doubling past that, down to 512. Qwen4-35B-A3B alone starts wider, at 4096 while the
conversation holds at most 16,384 tokens, and takes the architecture's widths after. A forward's GPU transients are proportional to the
chunk times the cache length while the room left for them by the weights and the KV cache
is fixed, so a constant chunk is what runs out of working set deep in a long conversation.
Setting a value pins one width at every position, which is worth doing to measure
something and not much else; `XWEN_PREFILL_CHUNK` outranks it.

`queue_timeout` follows from `context_length` rather than being a flat number: the
default covers two maximal prefills at the slowest rate this machine has been measured
at, which is 2640 s at the default 262144 and never less than 300. It is said once at
startup. The point is that a request arriving behind one long prefill is not dropped for
saturation while the server is working normally — a 131072-token prompt was 567 s of
prefill on the default checkpoint before its own decode starts (288-307 s since the QSA
layers attend sparsely at prefill, 2026-09-06; the derivation keeps the slower floor), so the flat 300 s this replaced dropped queued requests while the server worked
normally. Naming
`queue_timeout` explicitly still wins, and a queued streaming request costs almost
nothing to hold.

The default bind is loopback because with no `api_key` the server accepts every request;
set `host = "0.0.0.0"` (or `--host`) together with an `api_key` to serve the LAN.

## Metrics

Every run appends one JSON line to `$HOME/.local/state/xwen/metrics.jsonl`: what it was,
what it cost, and who asked for it. `generate`, `chat`, `batch` and every served request
record themselves, on by default. `XWEN_METRICS_FILE=<path>` records somewhere else and
`XWEN_METRICS_FILE=off`, in any casing, records nothing; setting the variable to an
empty string is not setting it and the default path applies. `XWEN_METRICS_TAG=<name>`
marks the runs of that process as harness-driven rather than asked for and records them
to `metrics-<name>.jsonl` beside the default file, so a sweep is kept and the file a
person reads holds real use alone; the tag is stamped on the record too. A path named by
`XWEN_METRICS_FILE` wins over the tag and takes the runs whatever they are. A write that fails prints
one warning for the life of the process and never fails the run that produced it, and a
whole record goes out in a single append, so a server and a `generate` recording at the
same moment interleave records rather than fragments.

A record carries the schema version, the completion timestamp, the surface (`generate`,
`chat`, `batch`, `serve:anthropic`, `serve:openai`, `serve:native`, `serve:batch`), the
checkpoint name, prompt / cached / prefill / decode token counts with the seconds each
phase took, `ok`, and whatever else the surface knows: thinking tokens, drafted and
accepted positions, batch item count, the client, session and agent ids, and the tag.
Readers ignore fields they do not recognize, so an older xwen still reads a newer one's
history.

A failed run also carries `error`, the message the client was answered with, cut to 500
characters. It is the message and never any part of the prompt or the reply. It is absent
whenever there is nothing to name, which is not the same as `ok: false`: a run a client
walked away from, or one a deadline or a shutdown cut, reached no end and was told
nothing either, so grep for the key rather than filtering on `ok` to find the failures.

An absent optional means not measured, which is not the same as zero. `thinking_tokens`
is the one to know: serve always measures it and writes it, 0 included, while `generate`
and `chat` count thinking only when a think budget is in effect, so a thinking run with
no budget set records no thinking count at all. Summing the field therefore sums the
runs that measured it, not the runs that thought.

The checkpoint name is the official full name when the GGUF identifies as one and the
GGUF's own file stem when it identifies as nothing. Every surface spells it the same
way, `generate`, `chat` and `batch` included, so `--by model` never splits one file
across two names. A batch response's own `model` field answers a different question,
naming the checkpoint the run replies as, and is unchanged.

`xwen serve` also writes `$HOME/.local/state/xwen/serve.log`: every operational line it
reports — the same lines the dashboard's LOG pane shows — each with a UTC timestamp in
front of it and each on one row. It is what a failure loop can still be read out of once
the frame it was drawn in is gone. `XWEN_SERVE_LOG=<path>` writes somewhere else and
`XWEN_SERVE_LOG=off`, in any casing, writes nothing, the same way `XWEN_METRICS_FILE`
reads. Only `serve` writes it; a `generate` or `chat` run owns the terminal it printed
its lines to. Unlike the history it is bounded: at 16 MiB it starts again in the same
file, so a `tail -f` on it keeps reading, and collect it promptly after an incident. A
write that fails prints one warning for the life of the process and never fails a
request.

`xwen stats` reports over the file.
`--by day|week|month|model|surface|client|session|agent|all`
(default `day`), `--since 24h|7d|4w|YYYY-MM-DD` (a date means local midnight), `--model`
and `--surface` filter exactly, `--client` and `--session` by substring, `--json` prints
the rows instead of the table, and `--file` reads another history without ever recording
to it. The report covers real use because it reads `metrics.jsonl` and nothing else;
`--tag <name>` reads that harness's own file, and `--all-tags` reads `metrics.jsonl`
plus every `metrics-<name>.jsonl` in the directory as one history, its footer naming
the directory and how many files it found. Any file of that shape counts, so an
archived copy called `metrics-old.jsonl` is read back in as a harness called `old`;
name archives something that does not start with `metrics-`. An unreadable directory
is an error rather than an empty report. Tagged runs recorded before 2026-09-07 are
still inside `metrics.jsonl`, where `--all-tags` and `--file` reach them: the tag
filter still runs over whatever was read, so such a file reports real use and says in
the stderr footer how many tagged runs it left out. The scripts that drive the
binary set the tag themselves — `bench` for `bench.ts`, `retune-draft.ts`,
`spec-equivalence.ts`, `flashnext-replay.ts` and `longctx.ts`, `parity` for `parity-gate.ts`, `demo`
for the server `classify-demo.ts` spawns — so a sweep does not read as a day of
inference nobody did. A script that drives an ALREADY-RUNNING server cannot tag anything:
the record is written by the server process, so that server's own environment decides. A bad `--since` is an error before the file is opened, so a typo says so rather
than reporting an empty history. The label column is measured in display columns, so a
CJK or emoji label still lines up, and is cut to 48 with a trailing ellipsis; a raw
client id is the one thing long enough to need it.

```bash
xwen stats                                    # today and the days before it
xwen stats --by session --since 7d            # where the week went
xwen stats --by model --surface serve:openai --json
```

```
surface          runs  prompt  cached  hit%  prefill  pf tok/s  decode  dec tok/s  accept%
serve:batch         1  48,000  31,000  64.6   17,000      2636   1,200      120.0        -
chat                1   3,120       0   0.0    3,120       612     840       37.5        -
serve:anthropic     2   9,630   7,800  81.0    1,830       806     836       46.5        -
generate            1     925       0   0.0      925       701     512       37.6     77.1
serve:openai        1   7,606   6,144  80.8    1,462       860     301       46.3        -
---------------  ----  ------  ------  ----  -------  --------  ------  ---------  -------
total               6  69,281  44,944  64.9   24,337      1445   3,689       52.4     77.1
```

A rate is the bucket's tokens over the bucket's seconds, never a mean of per-run rates:
a hundred two-token replies would otherwise outweigh one long generation. `-` marks a
column nothing in the bucket measured. The table is the whole of stdout; the file, the
run count, any line that did not parse, and a note if the local offset could not be read
and the dates fell back to UTC all go to stderr. The history is read as bytes and
decoded one line at a time, so a torn or non-UTF-8 line is counted as unreadable and
costs only itself. `--since` on a date refuses a day its month does not have, leap years
included. A history that does not exist yet prints `no metrics recorded yet (<path>)`
and exits 0.

**`cached` means something slightly different on each surface.** Serve is the only one
with prefix reuse, so it is the only one whose cached count comes from a real cache
read. `generate` prefills from a reset cache and `chat` re-prefills the whole
conversation every turn, so both record zero by construction. A batch run is ONE record
covering all its items, and its counts are measured independently rather than derived
from each other. Cached is the sum of the items' own `cached_prefix_tokens` less the
shared prefix, which is prefilled once and read back for every item after the first, so
summing that column alone counts the prefix one time too many. Prefill is what the
engine really forwarded, shared prefix included: the runner opens its own prefill
accounting once the prefix is already resident, which is why the recorded seconds are
its prefill plus its snapshot time. The `/xwen/v1/batch` route folds both halves into
its summary the same way.

So `prompt = cached + prefill` holds for an ordinary run and is not an invariant. A
scored batch forwards more than its prompt, every teacher-forced trial being real work
against no prompt token, and a served job that was abandoned or failed forwards less.

**`ok` means the run reached its own end: an end-of-generation token or its token cap,
with no error.** Anything else is `ok` false, and the record is still written, because a
history that dropped its bad runs would show a quiet hour where there was a struggling
one. So a served job whose client disconnected or whose deadline killed it is `ok`
false, as is a chat turn cancelled with Ctrl-C mid-generation, alongside the outright
errors. What those records carry is whatever was really measured, which for an
interrupted run is the tokens it reached before it stopped. Zero counts mean zero
measurements, not a convention: a `generate` whose generation errored, say because the
prompt outgrew `--max-ctx`, a chat turn that died during prefill, a `batch` whose whole
payload failed, a served batch that never reached the runner.

A served batch that fails before producing a summary is still filed under `serve:batch`,
the surface coming from the job's own kind at pickup rather than from a summary it never
wrote. A batch where every item failed is a failed run; one that lost only some of its
items is not. A CLI `batch` failure records the model as `-`, most whole-request
failures happening before the payload has named a checkpoint. Every surface records its
own failures; the one thing that leaves nothing behind is a killed process. `generate`
installs no signal handler, so Ctrl-C on it writes no record, where a `chat` turn
cancelled inside the REPL does write one.

`ok` separates populations; it does not filter. Every record a query matches is summed
into its bucket, unfinished ones included, and the count of them comes back as
`unfinished` in the `--json` rows. The table has no column for it.

**`session` comes from a header, `client` from the body verbatim.** `session` is the
`x-claude-code-session-id` request header, Anthropic's documented per-session identifier
and one Claude Code sends on every request; the Anthropic and OpenAI routes read it, and
so does `/xwen/v1/batch`, whose payload carries no client id of its own. `client` is the
body's own id (Anthropic `metadata.user_id`, OpenAI `user`), stored unparsed because its
format is undocumented and has changed between Claude Code releases: one capture spells
it `user_…_session_…`, another embeds a JSON `session_id`. Both fields stay
accept-and-drop, held as raw JSON like `tool_choice`, so a wrongly-typed `metadata` or
`user` costs at most the client id and is never a 400. `--by session` takes the header
when there is one, otherwise reads past the last `session_` marker in the client string,
and labels whatever is left `-`. The `x-claude-code-agent-id` header is read the same
way and recorded as its own field: it rides subagent requests only, so `--by agent`
names the subagents that did the work and labels every other run `-`, while `--by
session` keeps one session one row whatever ran inside it. All three ids are cut to 256
characters, which is above the ~190 Claude Code's body id runs to; at 128 the cut landed
inside that blob's session id. The header's id does name the transcript `claude --resume`
lists: a row of `--by session` is a conversation on disk, under
`~/.claude/projects/<project>/<id>.jsonl`.

## Verifying a change

Any change to model math re-runs the parity gate. It compares our forward pass against
upstream llama.cpp on the identical GGUF, so it needs the oracle built once:

```bash
just init                                     # fetch the llama.cpp submodule (pinned)
bash scripts/build-llamacpp.sh
bun scripts/parity-gate.ts                    # 35B-A3B, all tiers
bun scripts/parity-gate.ts --model 27b        # 27b dense
```

`docs/parity.md` is the runbook: tiers, floors, tap mapping, and the pinned oracle
commit.
