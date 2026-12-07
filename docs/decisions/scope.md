# Scope

One topic of [docs/decisions.md](../decisions.md), the index of decisions by topic; moved
here verbatim on 2026-09-06. Dated paragraphs, newest additions appended within their topic.


**xwen is a fork of ../laguna (crate `maxuna`) adapted to Qwen 3.6, serving exactly two
checkpoints: Qwen3.6-27B (dense) and Qwen3.6-35B-A3B (MoE).** Same design target as the
parent: maximum tok/s on this one machine (M5 Max, Metal), batch 1, GGUF weights, no
portability hedging. The 35B-A3B is the bring-up model — 20.4 GB Q4_K_M, 3B active,
fastest iteration loop; the 27B dense follows as a variant (its FFN is a strict subset
of the MoE machinery) (2026-07-28).

**The dependency set is laguna's, verbatim, and is not relitigated.** The candle git pin
(rev 21cca0b) ships the quantized indexed MoE matmuls and the residency-set APIs the
mmap loader needs; the objc2 crates stay `=`-pinned to what that rev resolves or cargo
duplicates them and the ObjC types stop interoperating (2026-07-28).

**Text-only.** Qwen 3.6 is multimodal upstream, but the GGUF conversions are text-only
(no vision tensors in the qwen35/qwen35moe arch lists; mmproj is a separate CLIP file we
do not load). The chat template's vision content items are rejected, not rendered
(2026-07-28).

**Dense Qwen3-4B is a full checkpoint AND the conditioning encoder building block, and
it is not a tok/s target.** The design-target line in AGENTS.md names the three Qwen 3.6
and 3.8 GGUF checkpoints plus Flash-Next; `model_type: qwen3` joins the repo for two
reasons at once and neither of them is throughput. The user wants full inference on the
dense 4B (generate, chat, serve, batch), and the diffusion image transformers to be
implemented later need text conditioning, which for Z-Image-Turbo is exactly this model
called in-process for one hidden state. So the amendment is a scope amendment, not a
target amendment: the 4B is held to correctness bars and to not costing the shipped
checkpoints anything, and no arc of it is allowed to argue for a change to the hot path
on its behalf. The weight format follows from the role rather than from taste - the
encoder that a pipeline hands to a diffusion model is the HF BF16 safetensors set the
pipeline itself loads, so this is the first architecture here that is not GGUF
(2026-09-06).

**Diffusion image transformers are in scope, held to correctness bars first, and their
wall clock is a secondary figure that ranks nothing.** The design-target line in
AGENTS.md still names the Qwen 3.6 and 3.8 GGUF checkpoints and Flash-Next, and
Z-Image-Turbo joins the repo the way the dense 4B did: a scope amendment, not a target
amendment. The 4B rule extends unchanged, one architecture further out. An image arc is
graded against the reference pipeline, its time per image lands in
[docs/perf-state.md](../perf-state.md) so that it can be known, and no image arc is
allowed to argue for a change to the language models' hot path on its behalf. The reason
it is in scope at all is that the pipeline already needs this repo's encoder in process,
called for one hidden state; the reason it is not a tok/s target is that a denoising step
is prefill-shaped compute where none of the shipped checkpoints' decode levers apply, so
a lever found here would not transfer and a lever found there is not owed to it. The
pipeline's own decisions are in [zimage.md](zimage.md) (2026-09-07).

**Flint is a tok/s target beside the Qwen checkpoints, by the owner's decision of
2026-10-25.** Unlike the dense 4B and the image pipelines this is a target amendment: Flint
is held to the same rule as the 35B-A3B, maximum tok/s on this machine at batch 1, and an
arc of it may argue for a hot-path change on its own behalf. It is the first target that is
not a Qwen model, with its own vocabulary and chat template. What was decided about it is
in [flint.md](flint.md) (2026-10-25).

**Qwen4-35B-A3B at Q8_0 is a tok/s target on the Qwen checkpoints' terms, by the owner's
decision of 2026-12-07.** He asked for the model to be supported at the official Q8 quant
and for its perf fruit to be picked. Like Flint's this is a target amendment: maximum
tok/s on this machine at batch 1, and an arc of it may argue for a hot-path change on its
own behalf. It runs on the `qwen4exp` graph Flash-Next already made a target, and it is
the first target whose file is Q8_0 and not a Q4 mix, so its expert and head planes read
about twice the bytes per token that the 3.6 35B-A3B's do. What was decided about it is in
[qwen4.md](qwen4.md) (2026-12-07).
