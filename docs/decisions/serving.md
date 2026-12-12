# Serving

One topic of [docs/decisions.md](../decisions.md), the index of decisions by topic; moved
here verbatim on 2026-09-06. Dated paragraphs, newest additions appended within their topic.


**The serve/ tree (Anthropic + OpenAI + native dialects, TUI, queue, prefix cache, disk
tier) is inherited as-is**; it is architecture-agnostic. The KV export/import and disk
tier must additionally carry the recurrent state for the 3-of-4 linear layers — KV cache
alone no longer reconstructs a prefix. Native endpoint moved `/maxuna/v1/*` →

**A mid-conversation system turn demotes to a user turn on the wire dialects
(2026-08-31).** Harnesses inject system-role messages past the head of the conversation
— Claude Code's token-budget reminders are the live case — and the Anthropic messages
spec does not even define a `system` role inside `messages`. The choice was demote
or relax: the official templates for every checkpoint hard-raise
`System message must be at the beginning.` in their message loop, so rendering a
mid-stream system block is formatting the checkpoint's template forbids (llama.cpp,
applying the template verbatim, 500s on the same request) — relaxing was refused on
that evidence alone. `push_turn` in both dialects demotes the turn to user in place,
merging into adjacent user text; position is preserved deliberately (the reminder's
meaning is positional, and this matches how Claude Code embeds `<system-reminder>`
blocks in user turns itself). The renderer stays template-faithful and chat.rs's
refusal remains as the backstop for the direct chat surface.

**Two cache slots and an opt-in disk tier (2026-08-30; were four and on-by-default).**
Superseded 2026-09-15 on the slot count: see "A host byte budget bounds the warm
conversations" below; the disk-tier half stands.
Both defaults were set when the default checkpoint's image was a few MB of DeltaNet
state plus 4 KiB/token. The default is now Flash-Next: 30 KiB/token (2 KV heads at 256
in f16 plus the QSA indexer's f32 key row, over 12 layers) and a 113 MiB DeltaNet floor,
so a conversation at the checkpoint's 262144 context is an ~8 GB image. Four slots is
~33 GB of host RAM beside the model; the disk tier writes that same image per
conversation, and SSD wear is the operator's cost, not the server's. Two slots keep one
host image beside the live conversation (the two-agents case); `--disk-cache` /
`disk_cache = true` turns the tier on for anyone who wants restarts to resume. The
`--cache-slots` / `[cache] slots` and `--no-disk-cache` surfaces are unchanged.
`/xwen/v1/*` (2026-07-28).

**A host byte budget bounds the warm conversations, and a sibling forks off a cold slot
instead of taking it over (2026-09-15; the count was 2).** The two-slot default was sized
for the ~8 GB full-context image; Orvar's agent sessions are 15-60k tokens, 0.5-1.8 GB
each, and he runs three to five at once. `scripts/cache-hitrate.ts` over
`metrics.jsonl` (646 Flash-Next rows, 309 scored) gives the hit rate by how many other
sessions were served between two turns of one session:

| other sessions between | requests | hit (≥50% of the previous turn) |
|---|---|---|
| 0 | 97 | 99% |
| 1 | 26 | 96% |
| 2 | 56 | 38% |
| 3 | 40 | 35% |
| 4+ | 90 | 1% |

Two slots serve two sessions and nothing more. The operative bound is now
`--cache-budget` / `[cache] budget_gib`, default 8 GiB: the least recently used cold slots
are emptied until the warm images fit, at two points — inside every page-out, and again at
the end of the dispatch for an image installed without one — and at both, never the live
slot, never the single most recently used cold one (a tie on the clock goes to the highest
index, so the trim can never find everything protected) and never the slot the dispatch is
paging in or forking off, the fork's source included after the fork has landed. So one
image larger than the budget is kept and the two-agents case always survives. The images are measured by allocation, not by slot: a fork and the
conversation it forked off share one `Arc` image and count once, and emptying one of them
frees only what the other does not still hold. The budget bounds what the slots hold, not
what the disk-tier writer may still retain in flight. `--cache-slots` stays as the hard cap
on the count, default 8 (was 2); with the budget at 0 it is the only bound, up to eight
full-context images. Second cause, fixed in the same change: the dispatch already forked a
sibling off the LIVE slot instead of rewinding over it, but a sibling matching a COLD slot
was served by a swap paging that slot in at the shared system block, which dropped
everything the slot held above it — a 40k conversation overwritten to reuse 2k tokens.
`SlotManager::fork_plan` now applies the same rule to both: whenever the history at stake
is at least `SNAPSHOT_MIN_GAIN` and a slot other than the source is free or evictable, the
arriving prompt gets a slot of its own sharing the source's image and pages in at the
fork, which is the same transfer the swap would have made. At the slot cap the fork
evicts the least recently used cold conversation whole to preserve the matched one, which
is the recency-correct choice and is what the byte budget makes rare. The host-cache
admission estimate is sized per request, from what THIS dispatch allocates: the snapshots
the incoming conversation may keep at its horizon, its whole image at that horizon only
when a disk tier is configured (a hydration reads a stored image into host RAM; on the
warm path the image is made by the later dispatch that pages it out, where it is the
outgoing term), plus, for every dispatch but a plain extension of the live conversation
with no disk tier, the outgoing image at the live conversation's own length with its tail
snapshot. On Flash-Next at 113-116 GiB resident that is the difference between clearing
the 128 GiB ceiling by about 11.5 GiB and by about 4. Neither the budget nor the slot cap enters it and nothing resident is
subtracted: a ceiling derived from the budget put a full-context Flash-Next request at
24.6 GiB beside the resident 113-116 GiB and had it refused after the 10 s wait, for an
allocation the dispatch never made.
The slot tests drive a helper that mirrors the dispatch arm by arm, so the production
wiring of the fork's spare through the two trims is pinned by reading, not by a test.
Known gap, pre-existing and not taken now: for the live slot `history_at_risk` discounts
the history a retained image already covers, so a conversation paged back in and grown
by fewer than `SNAPSHOT_MIN_GAIN` tokens is rewound over rather than forked off when a
sibling arrives; reopen on an observed loss of a warm conversation to a sibling in the
log. Reopen the count-only design if the trim is ever measured evicting a conversation
that came back within a minute: that is the signal the budget is too small, not that a
count would do better.

**One server serves both checkpoints; `--model` is only the default (2026-08-11).**
Every job (generation or batch) names the checkpoint it needs, and the engine's pickup
compares that against what is resident: a mismatch images the live conversation out
through the same path an idle unload takes, drops the state, and lazy-loads the named
checkpoint — one model resident at a time, by construction, which is this machine's
memory invariant, not a scheduling choice. The alternatives were refused deliberately:
keeping both models loaded risks GPU OOM (CLAUDE.md operational hazards), and a
temp-generator-per-foreign-batch would reload on every consecutive same-model batch
where the swap design keeps the second one warm. Which checkpoint the default GGUF is
comes from its `general.architecture` (`Arch::model()`), never from `--model-size` —
the flag and a `-m` path can disagree, the file cannot. The same rule now covers the
startup drafter resolution (review fix, same day): `run_serve` reads the served GGUF's
architecture before resolving the official sidecar, so a config-file `model` (or `-m`)
that disagrees with `--model-size` gets the sidecar for the model actually served
rather than a geometry error blaming the drafter. The one-shot CLI commands keep the
flag's old double duty deliberately — there the flag and the payload are the intent.
Selection strictness followed
each surface's existing character: the batch route 400s an unknown model (the field
exists to select), the compat dialects fall back to the default (SDKs send their own
model ids and must keep working), the native generate endpoint stays modelless.
SUPERSEDED in two places on 2026-08-14 — the architecture stopped identifying a
checkpoint (see "The GGUF names itself" below), and the compat dialects stopped falling
back (see "On the wire a checkpoint has exactly one name").

**On the wire a checkpoint has exactly one name — its full name — and an unknown one
is a 400 on every surface (2026-08-14).** Two bugs shared a root: the model vocabulary
was the CLI's. `/v1/models` listed the served file's basename AND every checkpoint's
short alias, so one model appeared under two ids (a live server listed
`Qwen3.6-35B-A3B-Q4_K_M`, `27b` and `35b` for two checkpoints), which is not a listing
a client can pick from; and the compat dialects' fall-back-to-default meant an SDK's
own id (`gpt-4o`) was answered by whatever checkpoint the server happened to default
to, indistinguishably from a correct request. Both are fixed by naming: the APIs accept
and echo `Model::full_name()` only — the string ggml-org names the repo with and the
GGUF carries as `general.name`, quant-independent — while `--model-size` keeps the
short aliases (and now also accepts full names, so a `/v1/models` id pastes into the
CLI). Absent or empty `model` still means the served checkpoint; anything unrecognized
is a 400 in the dialect's own error format, listing the valid names. The one real cost
is deliberate: a client that used to get an answer for `"model": "35b"` now gets a 400
telling it what to send, which is the SDK-default surprise turned into a message
instead of a silently wrong model. Quant is not part of the name — one server serves
one file per checkpoint, and the response's job is to say which MODEL answered.

**The GGUF names itself; the architecture is only a fallback (2026-08-14).** Adding
Qwen3.8-27B broke `Arch::model()`'s one-to-one claim: two releases now ship the dense
`qwen35` graph with byte-identical configs, so the architecture can no longer say which
checkpoint a file is. The identification chain is now explicit `--model-size` (the
operator naming a custom file), then `general.name` (both blessed files carry their
exact full name; a substring pass catches a re-quantized conversion), then the file
name, then `Arch::model()` as the last resort with a logged warning. `Arch::model()`
survives as exactly that fallback and its doc says so. It matters because the identity
picks the hub repo and the sidecar: guessing 3.6 for a 3.8 file would attach the wrong
drafter to a graph that accepts it, costing acceptance rather than failing.
SUPERSEDED in its ordering the same day (review round): `--model-size` is NOT the first
link and does not override the file — see "`--model-size` is a tie-break, not an
override" below. The rest of this paragraph stands.

`Model::identify` uses the architecture only to NARROW the candidates, never to answer —
including for the MoE graph, which one official checkpoint ships. Answering from the
arch there would have been safe for the engine and wrong for the API: any conversion
onto that graph would then be reported by `/v1/models` and every response under
`Qwen3.6-35B-A3B`, which is a claim about weights nobody checked. Unidentified files
therefore keep reporting under their own file name (unchanged behavior) while the engine
still runs them as the architecture's checkpoint — the identity and the id are two
questions, and only the first has a safe default.

Both name sources are read by ONE rule (review round, same day): an exact full name, or a
whole full name found inside the name, case-insensitively — which accepts the shapes real
files take (`Qwen3.8-27B-Q8_0`, `Qwen3.6-27B-Instruct`) while requiring that a complete
checkpoint name actually appear. `general.name` is consulted before the file name because
it is what the converter wrote INTO the file, but it earns no looser matching for it.
Matching a bare release series was tried and refused twice over: it identifies
`My-Qwen3.6-14B-finetune.gguf` as the official 27B, and — since `Arch::Moe` has exactly
one candidate, so no ambiguity check can save it — `MyMoE-3.6` as Qwen3.6-35B-A3B. Either
one answers an official name with weights nobody checked, which is the single thing this
function exists to prevent. A name matching more than one checkpoint identifies as none
rather than as whichever `MODELS` lists first. The blessed files are unaffected: their
`general.name` is the exact full name, verified on all three.

**`--model-size` is a tie-break, not an override (2026-08-14, review round).** It names
the checkpoint a file that says nothing about itself holds. Against a file that DOES say,
a contradicting flag is a startup error naming both sides, and it must agree with the
architecture too. It had silently won, which meant the server started clean and then
failed `EngineState::load`'s own arch/identity checks on every request — a 500 per
request for a mistake that was fully knowable at startup. Those load-time checks remain
as a backstop for the case they can still catch: a file replaced under a running server.

**`--model` is the one flag that names a checkpoint, and a path is no longer pinned to an
entry (2026-09-21).** This supersedes the paragraph above on every surface but `xwen
batch`. `--model-size` is removed. `--model` takes a registry alias or full name, or a
path, read in that order (`hub::ModelRef`): a directory named like an alias is `./27b`, and
a value that is neither fails with both readings and the alias list. `serve.toml`'s
`model` key reads the same way. The owner found two flags for one idea annoying, and had
believed the second was already gone. Three things the pair could do went with it. A GGUF
that identifies as nothing can no longer be told which checkpoint it is, so it runs as its
architecture's default under its own file name, with the startup line saying so. A copy
of the Z-Image text encoder outside the hub cache can no longer be given that entry's
zero-run allowlist, so it is refused for the corruption it has. And the three
disagreement errors (architecture, `general.name`, `rope_theta`) have no second opinion
to fire on. The evidence that this costs nothing today: every GGUF on the machine
identifies itself as an official checkpoint, there is no GGUF outside the Hugging Face
cache, and the encoder directories are all cached copies. What made dropping the
allowlist pin safe is that provenance now grants it: `CheckpointSource::open` gives a
directory that is an entry's own cached snapshot that entry's tokenizer path and its
allowlist, which is the same directory the alias resolves to, so `--model
<cached text_encoder dir>` opens as `--model zimage-turbo-encoder` does. Batch keeps the
cross-check, because there a name and a path still arrive together, the payload's
`"model"` beside `--model <path>`: `XwenConfig::identify` keeps its `selected` parameter
for that one caller, every other caller passes `None`, and a `--model <alias>` that
contradicts the payload is the same startup error. Reopen when a real file identifies as
nothing and has to run as a specific entry. The sketch is `--model 27b=/path/x.gguf`: one
flag still, the `alias=` prefix being the old cross-check, settling and allowlisting as
`--model-size` did. Not taken now: the provenance check canonicalizes the cache's own
`snapshots` directory, so someone who can write inside the Hugging Face cache could
symlink it outward and extend an entry's allowlist to a directory elsewhere. That is not
a boundary worth defending, because anyone who can write there can replace the weights
themselves. Reopen if the cache ever becomes shared or untrusted.

**A job names a FILE, not just a checkpoint (2026-08-14, review round).** `Target` is a
checkpoint plus "is this the served file". The distinction only exists on a server whose
GGUF identifies as none of the official checkpoints, and there it is the whole ballgame:
the official checkpoint of the same architecture is a DIFFERENT FILE that happens to size
its caches identically, so a bare `Model` could not say which was meant. With it: the
served file answers for its own advertised id (which the resolver now accepts — it was
400ing the one id `/v1/models` published), an official name resolves that checkpoint's
real hub file and swaps to it like any other checkpoint, and the batch document is
labeled with the id that answered rather than with the arch fallback's full name. Two
things fall out for free: `Target` equality is the engine's swap check (two files, two
targets), and the disk tier's binding is a `Target` comparison rather than a checkpoint
one — the tier is bound to `settings.model`, which is a file.

**The disk tier stays bound to the default checkpoint.** `DiskCache::open` scans and
binds at startup against `settings.model`, and `verify()` deliberately disables the
tier for the rest of the process if weights with a different checkpoint id load. Under
a non-default checkpoint every engine call site is therefore handed `None` instead of
the tier: feeding it foreign images would poison the store with bytes that claim the
default binding, and verifying it against foreign weights would permanently disable it.
The segment layout is already per-checkpoint directories, so a tier-per-checkpoint is a
straightforward lift when a workload wants it (TODO.md, 2026-08-11 arc).

**Speculation is decided per checkpoint, not per process (2026-08-14, review round).**
`ServeSettings.draft` was one resolved `Option<PathBuf>`, which was correct while
"official sidecar" named one file and became silently wrong when a checkpoint shipping
none arrived: a server whose DEFAULT checkpoint was Qwen3.8-27B ran every OTHER
checkpoint plain too, costing the 27B its measured +46 to +52% with nothing in the log
about it. It is now a `DraftMode` — `Off`, `Official`, or `Custom(path)` — and
`checkpoint_paths` resolves `Official` when a checkpoint loads, so each drafts with its
own sidecar and a sidecar-less one decodes plain with its own line. A `Custom` path still
belongs to the checkpoint it was validated against and never transfers (2026-08-11,
unchanged); any other checkpoint falls back to its official sidecar rather than borrowing
it. Startup validation follows the same split: a custom drafter is judged at startup as
before, an official sidecar when the checkpoint that owns it attaches it, and the served
checkpoint's sidecar is still PREFETCHED at startup so a first request does not stall
behind a 3.5 GB download. The dashboard's drafting cell tracks the loaded checkpoint
(`ModelLoaded` clears it, `DrafterLoaded` sets it) instead of the setting, for the same
reason the setting stopped being the answer.

**`draft.p_min` resolves at drafter attach, not in the config merge (2026-08-11).**
The merge used to bake `--model-size`'s per-checkpoint default into the settings, which
was correct while one process meant one checkpoint and silently wrong the moment it
did not — the fitted floor is a property of the loaded checkpoint. Unset now stays
`None` through the merge and each load applies `Model::draft_p_min_default()`; an
explicit value pins one floor for every checkpoint served, which is exactly what the
CLI flag means. A non-default checkpoint always speculates with its official sidecar —
a custom `draft.path` belongs to the default checkpoint alone, since sidecars never
transfer between checkpoints.

**`/xwen/v1/batch` is the CLI's document over HTTP, run as one queue job
(2026-08-11).** Same request JSON as `xwen batch` stdin, same response document as its
stdout — one surface, two transports; the core was written transport-agnostic for
exactly this. The job rides the ordinary `JobQueue` (so it serializes with chat
requests, honors shutdown, and can be swept when its client leaves) as a second `Job`
variant whose single terminal event carries the whole response. Scheduling and the
watchdog deadline use a bytes/3 token overestimate, which errs the right way twice:
small chat requests keep jumping ahead of a batch still in the queue (once picked, a
batch runs to completion — the batch=1 engine preempts nothing), and the deadline errs
loose. The
runner's stderr `eprintln!`s became a `BatchHooks` progress callback — the CLI prints
the same lines as before, the server routes them into its log — and the same hooks
carry cancellation: client-gone/deadline/shutdown fold into the job's cancel token,
polled between items and per decoded token, and items the cancellation reached report
it in their own `error` field so a deadline still yields a truthful partial document.
The batch marks the engine dirty up front and the live conversation is paged out before
it runs: the runner owns the whole cache, and the existing post-job reset machinery is
what puts the cache back.

**The request-body cap is an explicit 100 MB, replacing axum's implicit 2 MB
(2026-08-11).** The implicit cap was never a decision — nobody chose 2 MB, axum's
default arrived with the framework — and it bound first in practice: a real client
split one batch over a 377 KB story into 14 POSTs to fit under it, re-prefilling the
shared prefix each time. The wire is the wrong layer to police cost: the queue's
bytes/3 token estimates and max_ctx judge what a request actually costs, and both keep
doing so at any body size. 100 MB is far past any request the engine can serve while
still bounding a hostile stream; it covers every dialect on the API router (`/health`
carries no body). Two accepted edges, both recorded in the ledger: `Router::layer`
wraps only the routes registered before it, so a POST route added after that line
silently gets axum's 2 MB default back — the layer call carries the warning; and
bodies are buffered and parsed BEFORE the queue can answer 429, with no concurrency
bound on connections, which is acceptable exactly because the default bind is loopback
on a single-user machine (2026-08-11).

**One `reasoning_effort` field drives both the think budget and the 3.8 template
preamble, with off-scale levels nearest-mapped instead of raised (2026-08-19).** The
OpenAI dialect's field kept its budget mapping (none=off, minimal=1024, low=4096,
medium=16384, high/xhigh/max=uncapped — the budget scale is this server's own) and now
also selects the template level a 3.8 prompt renders: minimal→low, high/max→xhigh. One
knob rather than two because a client saying "low effort" means low effort, not "cap
the tokens but instruct the model to think hard" — the split-knob reading was the
"conflicting field" the 2026-08-14 ledger item worried about, and it dissolves once the
field drives both. The nearest-mapping is a deliberate divergence from llama.cpp, which
passes the raw string into the jinja and lets the template raise: `minimal`, `high` and
`max` are real levels of this API's vocabulary that the template happens not to define,
and answering them with the nearest defined level serves the request where upstream
turns it into a template error. The level is dropped whenever thinking resolves off, because the template
renders it only inside the thinking guard. Clients that want the raw template parameter
have it: `chat_template_kwargs.reasoning_effort` takes exactly the template's three
levels, and the top-level field wins over the kwarg — llama.cpp's precedence, kept so a
client speaking both shapes gets upstream's answer. The server-wide default
(`[thinking] effort` / serve `--reasoning-effort`) fills in when a request names
nothing, and `count_tokens` renders under the same default so a count matches the
generation it predicts. The native dialect exposes the raw parameter directly
(`reasoning_effort`, three levels only) plus `preserve_thinking`; the Anthropic dialect
exposes no per-request effort knob — its API has no natural field for it, so the
server-wide default applies (TODO.md).

**`chat_template_kwargs` is validated strictly — the one exception to the compat
dialects' accept-and-drop permissiveness (2026-08-19).** The OpenAI dialect accepts and
drops sampling parameters this engine has no equivalent for (penalties, logprobs,
`min_p`) because a client sending them still gets a correct completion, merely sampled
without them. Template kwargs are a different category: they steer the rendered prompt
itself, so a kwarg silently ignored means the client got a DIFFERENT PROMPT than it
believes it asked for, with nothing anywhere saying so. An unknown key, a wrong type,
or a `reasoning_effort` outside the template's three levels is therefore a 400 naming
the offender (the error for an off-scale level points at the top-level field, where the
wider none/minimal/high/max vocabulary belongs). The accepted keys are the three
parameters the vendored templates actually take — `enable_thinking`,
`preserve_thinking`, `reasoning_effort` — the official Qwen card's (and vLLM's) request
shape.

Extended 2026-08-19 (the arc's review pass): a request-level TEMPLATE effort on a 3.6
target is a 400 by the same argument. `chat_template_kwargs.reasoning_effort` (and the
native dialect's `reasoning_effort` field — the same raw parameter) name a parameter
only the 3.8 template defines; on a 3.6 checkpoint they would render nothing, which is
precisely the silently-different-prompt outcome strict validation exists to prevent,
and it contradicted the CLI, where `--reasoning-effort` on a 3.6 checkpoint had been a
startup error since the arc landed. llama.cpp would silently ignore an unused kwarg —
a deliberate divergence, consistent with this repo's cross-check-instead-of-shrug flag
policy. Both `prepare`s take the resolved `Target` and the error names the model. The
boundaries, each deliberate: the OpenAI TOP-LEVEL `reasoning_effort` field stays
accepted on 3.6 (it carries budget semantics on every checkpoint, and the error points
clients at it); kwargs `enable_thinking`/`preserve_thinking` stay accepted on 3.6
(real parameters of that template); and the server-wide `[thinking] effort` default
stays inert-but-legal on 3.6 — it is an operator setting covering whatever checkpoints
a server serves, not a request asking this model for a level.

Extended again 2026-08-19 (later still): the batch surface applies the same refusal
with the module's own failure shape. A `reasoning_effort` on a batch item or on the
request's `defaults` against a 3.6 checkpoint fails PER ITEM (message naming the
checkpoint and the 3.8-template provenance), not as a request-level error — batch
validation failures land on the item so the other N-1 keep their prefill, and a
defaults-level effort fails every item identically because the defaults reach the
renderer only through the items. Effort with thinking off (batch's default) stays
accepted and inert on 3.8, as everywhere else.

**Normalization passes assistant reasoning through in native tools mode; retention is
decided once, in the renderer, per dialect (2026-08-19, the arc's review pass).** Both
compat normalizers used to strip `reasoning` from every assistant turn before the
trailing assistant/tool run. That rule predates the dialect arc, when the renderer
dropped exactly those turns anyway (`preserve_thinking || index > last_query`, with
preserve always false), so the early strip was invisible. The 3.8 template made it a
bug: its `preserve_thinking` default is TRUE — the 3.8 card recommends preserved
thinking for agent workloads — so the dialect asked the renderer to keep reasoning the
normalizers had already destroyed, the OpenAI kwarg `preserve_thinking: true` was
defeated on every checkpoint, and the three dialects disagreed (native replayed
everything, the compat APIs didn't). Now native tools mode passes every turn's
reasoning through and the renderer's dialect rule is the single owner; the
`trailing_run_start` predicates are gone. The debug tools modes keep dropping
reasoning everywhere — they render the history as if tools had never existed, which is
their documented point. One nuance recorded so nobody "fixes" it back: Anthropic's
real Messages API strips non-trailing thinking blocks, and this dialect deliberately
does NOT emulate that — it is a wire-compatibility layer over Qwen checkpoints, and
what renders must follow the checkpoint's template, not the API vendor's serving
policy. A 3.6 request still renders without superseded reasoning, but because the 3.6
template says so, not because the API layer pre-judged it.

**Prefix reuse is quantized to snapshots, so a conversation resumes almost free and an
edited prompt does not (2026-08-30, from the first serve benchmark).** `PrefixCache::plan`
(src/serve/engine.rs:3727) takes the longest common prefix between the incoming prompt and
what the slot holds. At the cache's own end it extends; anywhere short of it, it must
rewind, and `rewind_to` (engine.rs:3701) quantizes DOWN to the nearest snapshot — the
anchor over the leading system block, a turn boundary, a fork point, or the tail a
page-out took (`plan_snapshot_stops`, engine.rs:2009) — returning `Cold` below the
shallowest one. The constraint is the state, not the bookkeeping: DeltaNet and PLE state
is recurrent, restorable only where it was captured, and no snapshot is ever taken inside
a message. The two consequences are both real and both measured on Flash-Next (log.md
2026-08-30 "serve on Flash-Next"): growing a conversation by one exchange resumes off the
turn boundary — 32k tokens took 67.5 s cold and 489 ms for the next turn, 7.6k took
10.5 s and 348 ms — while rewriting the last user message of a single-message prompt
lands under every snapshot and reports `cached_tokens: 0` with a full cold prefill.
Clients that edit prompts in place should expect that, and the fix, if it is ever worth
its cost, is mid-message snapshots (TODO.md), not a smarter matcher.

**Slots persisted without drafter planes decode plain, and that is accepted
(2026-09-06).** A cache slot written by a `--no-draft` run or by a pre-drafting build
carries no drafter planes, and with drafting on by default that is now the common
hydration, not a flag-change edge. Such a slot takes the `None => reset_drafter()` arm
(src/serve/engine.rs:2663) and can never resync: the drafter cache is fed by target-layer
taps during target forwards, so a drafter reset at a nonzero restore point has nothing to
catch up with — `drafter_span_rows` is 0 whenever `pos` is past what the drafter has
committed — and re-seeding it would mean re-running the target prefill the snapshot
exists to avoid. Output stays correct; what is lost is speculation, for the whole life of
that conversation, while the server still reports drafting ON. Of the three options the
ledger item «Serve slots persisted without drafter planes silently decode plain forever»
listed, (c) is taken: accept it and write it down here. (a) a per-conversation draft
status on the wire and (b) dropping the snapshot instead of hydrating it are both
affordable, and both were declined for the same reason — nobody has measured how often
real traffic hydrates plane-less slots, so neither the reporting cost nor the re-prefill
cost can be weighed against anything. Reopen when that measurement exists.

**Two operational constants that were sized at 8192 now follow from what the machine
measures (2026-09-06).** Both were flat numbers whose stated rationale no longer held
once the long-context envelope was measured (perf-state.md, "Long context").

`queue_timeout` is derived from `context_length`: two maximal prefills at the slowest
prefill rate this machine has been measured at, rounded up to a whole minute, never
below the 300 s floor the old flat default was. The floor rate is 200 tok/s, rounded
down from the 230.8 the DEFAULT checkpoint reads at a 131072-token prompt — Flash-Next
is the slow one here, where the 35B-A3B reads 668 — and rounded down because prefill
cost per token keeps climbing past the length that was measured. At the default 262144
that is 2640 s. The old 300 was not conservative, it was wrong in the dangerous
direction: one 131072-token prefill on the default checkpoint is 565 s measured (655 at
the 200 tok/s floor), so a request
arriving behind a long prompt was dropped for saturation while the server was working
normally. Two prefills rather than one because the case worth surviving is a queue, not
a single arrival. Rounded UP to the minute rather than down: two 131072-token prefills
at the floor are 1310 s, which rounds up to 1320 and down to 1260, and the timeout must
outlast the pair (2026-09-06 review fix; the first draft of this paragraph had the
arithmetic wrong). Naming `queue_timeout`
explicitly still wins, the value is logged once at startup, and holding a queued
streaming request costs almost nothing — the asymmetry that makes erring long correct.

The disk tier's shutdown flush waits for the bytes it actually has queued rather than a
fixed 25 s: `disk_flush_budget(pending)` is `pending / 700 MB/s`, floored at the old
`DISK_FLUSH_GRACE`, which keeps its name as the floor. The 25 s was sized on ONE ~4.2
GiB image at ~5 s (~860 MB/s); a 131072-token Flash-Next conversation images several
times that, and a shutdown that also splits a stored segment queues more than one image
at once. 700 MB/s is that same measurement rounded down; the write rate was NOT
re-measured in this arc, so it is the weakest number here and the one to replace with a
real page-out timing (the small-image line `113 MiB in 1229 ms` is fixed cost, not rate,
which is exactly why the shape is a floor plus a rate rather than either alone).
(A 96k-token Flash-Next serve session later the same day logged slot page-outs of
1.8-2.9 GiB in 318-693 ms; those are device-to-HOST image copies, the disk tier being
opt-in and off in that session, so they say nothing about the disk write rate. The 700
MB/s floor is still the un-re-measured number.) The
wait stays bounded and its expiry stays reported rather than retried: an image that does
not land costs the next server a re-prefill, while a shutdown that hangs costs the
operator a `kill -9`. The shutdown watchdog uses the same budget (2026-09-06 review
fix): its grace is `SHUTDOWN_GRACE` (30 s) or the flush budget plus a 5 s margin,
whichever is larger, re-derived every 250 ms while the engine queues the live
conversation's image after the signal, and the derived value is what the
"shutdown grace expired" line reports. Before the fix a budget past 30 s was cut off by
the flat watchdog, and pending bytes did not count a write already claimed; they do now.

**A safetensors directory identifies by provenance first, then by `rope_theta`, and
never by a bare name (2026-09-06).** The GGUF rule above is "the file names itself, the
architecture is only a fallback". A safetensors set has no `general.name` to read, so
the name passes are unreachable for `Arch::Qwen3` and something else has to carry the
weight. Provenance does: a directory is `Official` only when it IS that registry entry's
own cached HF snapshot, compared after canonicalizing the DIRECTORY and never a file
inside it, because hub cache files are symlinks into a shared blob store and
canonicalizing `config.json` would compare `blobs/` against itself for every entry.
Anything else is `Assumed` under its own directory name, with `rope_theta` choosing the
release - 5e6 is Instruct-2507, 1e6 is the base model, which wins the tie it shares with
the byte-identical Z-Image config. `--model-size` keeps the meaning it has everywhere
else, a cross-check rather than an override: naming a release whose theta disagrees with
the directory is a startup error, which is what stops `--model-size
qwen3-4b-instruct-2507` from being silently accepted on a base-model directory by the
existing "the file said nothing, so the flag settles it" branch. `--model <dir>` is
therefore a real surface on every one-shot subcommand, not just serve, and a directory,
a `config.json` inside one or a `*.safetensors` inside one all resolve to the same set.
One seam made that affordable: `CheckpointSource` is now the single place a checkpoint
gets opened, and `Generator::load`, `XwenModel::load`, `serve::read_config`, the disk
tier's checkpoint id, serve startup, `one_shot_checkpoint` and `inspect` all route
through it. The drafter open stays GGUF, there being no safetensors drafter to open
(2026-09-06).

**The Z-Image encoder is an encode-only entry, and every qwen3 entry stays unlisted
until the surface that would run it works.** `servable()` exists as the seam a
half-ported architecture says no through, and this is what it was kept for: all three
qwen3 entries register with `servable()` and `auto_fetch()` false in the arc that adds
them, and each gate flips in the arc whose surface makes it true. Nothing is listed by
`/v1/models`, selectable on the wire, or downloadable by a zero-flag run before it can
answer. `ZImageTurboEncoder` is the one that never flips: its weights are a corrupted
copy of Qwen3-4B base (docs/zimage.md), harmless for the hidden state Z-Image reads and
disqualifying for anything that evaluates the last layer, so the LM surfaces are refused
on it by construction rather than by documentation. Pointing xwen at
`Qwen/Qwen3-4B` is the supported way to run that model as an LM. The cost of this
policy is one honest wart: `serve::unknown_model_message` enumerates every registry
entry, so a 400 can name a checkpoint that a request cannot then select. That was
already true of an uncached Flash-Next and the unservable entries make it
unconditional; it is a message bug with a one-line fix, recorded rather than
improvised into an unrelated arc (2026-09-06).

**The tokenizer and the grammar trie follow the request's target, and a family without
one is an error rather than a fallback (2026-09-06 decided, 2026-09-07 shipped).** Serve
used to encode every request with the one tokenizer it loaded at startup and build every
grammar from a process-wide factory over the embedded bytes, which was correct exactly
while every checkpoint shared a vocabulary. Qwen3 is a second one, 151936 against 248320,
so the two are now per `VocabFamily`: `src/serve/vocab.rs` holds one `Vocabulary` per
family, tokenizer and trie built together, cached lazily behind a mutex that is never held
across a build, and every reader in serve resolves from the target. Three things about the
shape are deliberate. It is keyed by FAMILY and not by checkpoint, a family being exactly
the set of checkpoints for which those two objects are the same object. The trie is built
from the file the tokenizer was parsed from, `LagunaTokenizer` having gained a source path
and `constrain::for_tokenizer` asking it, rather than from a path the caller carries
alongside: a trie and a tokenizer from different files agree about nothing and the symptom
is wrong output, never an error, so the question is asked of the object that knows. And a
family with no tokenizer anywhere on the machine is a 400 naming the fetch, with NO
fallback to the embedded copy, which is the one outcome worse than refusing: it would
build, run and answer fluently in another vocabulary's tokens. The lookup order is the
embedded copy for Qwen 3.6 with no search (it IS that family's vocabulary), then the
served file's own, then any cached registry checkpoint of the family, then the error. The
mask width is a registry constant rather than a property of an open file, for the same
reason `CacheGeometry` is: it is asked before anything is open (2026-09-07).

**The two Qwen3 language models are servable; `auto_fetch` stays false, and the encoder
is refused on every surface including `generate` and `chat`.** `not_servable_reason()` is
the single source of `servable()` and of the sentence the CLI and the HTTP 400 both print,
so nothing can be refused without saying why. The two questions the gates answer are kept
apart on purpose: "can this checkpoint run at all" is now yes for the language models,
while "may a request download 8 GB" is still no, so an uncached checkpoint is a 400 naming
`xwen fetch` rather than a download inside a request, exactly as Flash-Next has been since
2026-08-30. The encoder answers no to the first question forever, and the arc that shipped
this found the gate missing from `generate` and `chat`, where loading it SUCCEEDS: its
weights parse and its config is a language model's, so those two surfaces would have
generated fluent-looking garbage out of the zero-filled layer 35 rather than failing. The
gate runs on all four surfaces now, before the fetch, and the shared sentence says "cannot
be run" because that is what it now means. **Prompt admission asks the REQUEST TARGET
what fits, not the served checkpoint** (d48a3f4, same day). The check had used
`AppState.max_ctx`, which is the served checkpoint's window, so a base-default server
clamped Instruct-2507's trained 262144 to the base model's 40960 and refused prompts the
target would have taken. It was pre-existing across the GGUF checkpoints, where every
window is the same and nothing could show it; one family holding two windows six times
apart is what made it visible, and being visible is what got it fixed rather than
recorded. `Model::trained_context()` is a registry constant read off the cached files,
capped by the configured limit, and the refusal names the checkpoint it applies to. The
engine still re-derives its own limit at load, which stays authoritative for what runs
(2026-09-07). Amended 2026-12-07: admission now reads `Model::usable_context()`, which is
the trained context on every checkpoint but Qwen4-35B-A3B, capped at 262,144 of its
1,048,576 (qwen4.md "Usable context is capped at 262,144"); the refusal appends the cap's
sentence when the cap is what bound.


**Resident memory ownership spans engines and processes (2026-09-09).**
The reported Flash-Next/image overlap exhausted responsiveness on the 128 GB machine.
The kernel panic was a Centauri wireless-controller termination timeout; memory
pressure as its cause remains unproven. The application gap was established:
independent engines retained both models, an explicitly deferred hazard. All updated
Xwen inference commands now share one resident ownership slot per user, with OS file
locks for processes and a waiter signal for idle owners. Active requests finish on
ordinary contention; critical pressure cancels them. Transfer drops models and host
caches without taking a new disk snapshot, drains GPU work, then releases ownership.
A compute-only mutex was rejected because it leaves idle weights resident. The initial
policy serializes smaller checkpoints too; allowing coexistence again requires measured
combined peaks and a reservation design. Admission preserves max(16 GiB, 15% RAM),
uses system anonymous/wired/compressor usage, and gives no credit for subtracting the
process footprint because those ledgers have different meanings. Image area is capped
at 1,048,576 pixels. These are conservative policies; they do not establish the cause
of the wireless-driver panic. [Record](../records/memory-safety.md).

**Normal pressure permits Flash-Next above the fallback reserve (2026-09-09).**
The fixed reserve refused a Flash-Next request at 114.9 GiB projected system use on
128 GiB RAM while macOS pressure was normal. Its load had succeeded; the subsequent
host-cache admission failed, and the runtime cutoff would have stopped it too.
Normal native pressure now uses physical RAM as the admission and runtime ceiling.
Unknown pressure retains max(16 GiB, 10% RAM), the fallback implemented before this
change (the initial paragraph above recorded 15%). Warning and critical pressure still
refuse new allocations; critical pressure cancels active work, and warning retains
the runtime reserve cutoff. This changes the policy, not the memory accounting:
no process-footprint credit or assumed reclaimable GGUF weight bytes are subtracted.
Exclusive model ownership and image allowances remain required.
[Evidence and regression](../records/memory-safety.md#normal-pressure-flash-next-regression).

**Memory pressure is telemetry, never a trigger (2026-09-14).** The warning-pressure
admission stop and the critical/headroom runtime cutoff above are refuted. On 2026-09-14 a
single resident Flash-Next serving a 68,347-token prompt pushed system use to 120.4 GiB
of 128 GiB (94%, physical RAM never reached) and the kernel reported warning; the
112 GiB warning-reserve cutoff abandoned the prefill at
51,144 tokens, dropped the model, and the client retried eleven times into the same wall,
each retry a fresh 111 GB load and an 83-second prefill. That is an ordinary large prompt
on this machine, which ran a 131k-token prefill on 2026-09-06 without incident. The
kernel level is recorded in `memory.jsonl` on every transition and consulted by nothing;
only an unreadable level keeps the 16 GiB/10% reserve. Ownership, physical-RAM admission
arithmetic and the image reservations stay, because the September 9 hazard was two models
resident at once and those are what prevent it. Reopen if a measured incident shows the
kernel pressure level preceding a hang with a single model resident.
[Evidence](../records/memory-safety.md#2026-09-14-pressure-is-telemetry-not-a-trigger).

**Admission is a bounded wait, not a snapshot refusal (2026-09-15).** The host counter
admission reads lags a release: on 2026-09-15 the image engine dropped a 35.6 GB pipeline
to switch LoRA sets and 15 ms later saw system use unchanged at 81.6 GiB while its own
footprint was falling 2 GB per sample, so a 48 GiB image admission was refused ten times
in 138 ms and four clients got 503s for memory the process had already returned. An
over-budget reading now polls every 50 ms for up to 10 s and only then refuses with the
wait named in the error. On the two serve engines the wait also ends on the request's own
cancellation (client gone, shutdown, the job deadline, the ownership wait timeout); the
model loaders, KV growth and the CLI image admission have no cancel and wait the full
window. Unreadable counters, and a projection larger than the whole budget, which no
release can heal, still refuse at once. The
arithmetic and the ceiling are unchanged; what changed is that a refusal must survive
the settle window. Reopen if a measured release takes longer than 10 s to be reflected in
the counters. [Evidence](../records/memory-safety.md#2026-09-15-admission-waits-for-released-memory).

**Anthropic prompt usage uses disjoint cache buckets (2026-09-10).**
The Messages API adds `input_tokens`, `cache_read_input_tokens` and
`cache_creation_input_tokens` to obtain the full prompt count
([Anthropic's definition](https://platform.claude.com/docs/en/build-with-claude/prompt-caching#tracking-cache-performance)).
Reporting the full prompt in `input_tokens` as well as its cache split doubled that
sum. Both response modes now report zero in `input_tokens`, the reused prefix in
cache reads, and the remainder in cache creation: xwen prefills that remainder into
its local KV cache. Internal prompt totals, OpenAI usage and the token-count endpoint
retain their existing meanings. Streaming announces the split before prefill, so
interrupted requests can still report planned creation rather than completed work.
That existing limitation needs measured completion counts if interrupted-request
accounting becomes a client requirement. Cold, partial and full cache-hit regressions
cover both response modes; the new sum assertion failed with 200 against 100 before
the fix.

**The dashboard reports resident state and completed inference work (2026-09-10).**
The configured default does not identify the model currently held by either worker.
The header therefore names residency first, with current language-slot context and
the context limit reported on every load. Queue and history use five shared columns
with statistics specific to text, batches, image rendering or preprocessing.
Language prefill timing drains at existing snapshot/prompt boundaries so queued GPU
work cannot spill into a later phase's clock; chunks remain pipelined within each
span. Live throughput uses those completed measurements. Batch phase rates remain
unreliable under shared generator accounting, so the table shows counts and total
duration. Image events track accepted and rejected submissions through terminal
cleanup, with phase times from completed runs. [Scope and limits](../records/serve-activity.md).

**A checkpoint that left the cache is a 400, and a served Qwen4-35B-A3B prefetches its sidecar at startup (2026-12-12).**
A checkpoint that is not auto-fetched is listed and selectable only while cached. One
that leaves the cache between the listing and the load used to surface as a 500, the
backstop in `checkpoint_paths` refusing with an untyped error. It is a typed refusal now
and the client gets the usual 400 naming `xwen fetch`. Since Qwen4-35B-A3B drafts by
default, `xwen serve` fetches its sidecar at startup when it is the served checkpoint, as
it does for the 27B pair, and a fetch that fails there is a line and plain decoding.
Inside a request nothing is downloaded for it: a cached sidecar attaches, and an uncached
one is a logged line naming `xwen fetch`. On this checkpoint a rewind below what the head
holds, or a page-out and page-in, ends drafting for that conversation, the head writing
no cache image ([4b8ed35](https://github.com/0rvar/xwen/commit/4b8ed35), [2b1e634](https://github.com/0rvar/xwen/commit/2b1e634), [5083d9c](https://github.com/0rvar/xwen/commit/5083d9c);
decisions.md "A drafter never costs a request").

Amended 2026-12-12, the same day: the startup prefetch for a served Qwen4-35B-A3B went
with the default ([236807c](https://github.com/0rvar/xwen/commit/236807c)). A server prefetches that sidecar only when its config
or `--draft official` asks for the official drafter; in silence the checkpoint decodes
plain and the load says so. The 400 and the in-request rule are unchanged.
