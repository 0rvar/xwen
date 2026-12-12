//! `xwen serve` — local HTTP server exposing the Anthropic Messages API, the
//! OpenAI Chat Completions API and this engine's own native generate endpoint
//! ([`native`]) over one model process.
//!
//! Every API is a thin translation over the same job protocol ([`types`]): a
//! handler normalizes its request into a [`JobRequest`], hands it to the single
//! inference thread over the bounded, scheduled [`queue::JobQueue`], and renders the resulting
//! [`EngineEvent`] stream in its own dialect. Everything in this module is the
//! part neither dialect owns — state, routing, auth, and the two ways a handler
//! consumes an event stream (buffered into one response, or forwarded as SSE).

pub mod anthropic;
pub(crate) mod batch;
pub mod config;
pub mod disk_cache;
mod disk_tier;
pub mod engine;
mod image_control;
pub mod images;
pub mod log;
pub(crate) mod logfile;
pub(crate) mod native;
pub mod openai;
pub mod queue;
pub mod tui;
pub mod types;
pub mod vocab;

use std::collections::VecDeque;
use std::convert::Infallible;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::task::{Context, Poll};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context as _, Result};
use axum::Router;
use axum::extract::{Request, State};
use axum::http::{HeaderMap, Method, StatusCode, Uri};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_stream::Stream;

use crate::chat::{self, ChatOptions, Message};
use crate::sampler::SamplerOptions;
use crate::tokenizer::LagunaTokenizer;
use config::ServeSettings;
use log::{ServeLog, ServeLogger};
use queue::{JobQueue, Queued, SchedulePolicy};
use types::{
    Cancel, CancelGuard, CancelReason, ClientId, Dialect, EngineEvent, GenerationJob,
    RequestOrigin, StopKind,
};

/// The header Claude Code sets on every request, and the documented way to tell
/// one session from another. The body's own id is undocumented and has changed
/// shape between releases, so this is what a session-keyed report is built on.
pub(crate) const SESSION_HEADER: &str = "x-claude-code-session-id";

/// The session a request declares, or `None` when it declares none or spells it
/// in bytes that are not text. An empty value is normalized away by
/// [`ClientId::new`], which owns that rule for both identity fields.
pub(crate) fn session_header(headers: &HeaderMap) -> Option<String> {
    read_header(headers, SESSION_HEADER)
}

/// The header Claude Code sets on requests a subagent makes. It rides those and
/// nothing else, so most requests of a session carry none — which is why it is
/// recorded beside the session id rather than mixed into it.
pub(crate) const AGENT_HEADER: &str = "x-claude-code-agent-id";

/// The agent a request declares, read exactly as [`session_header`] reads its
/// own: `None` when unset or not text, and an empty value normalized away by
/// [`ClientId::new`].
pub(crate) fn agent_header(headers: &HeaderMap) -> Option<String> {
    read_header(headers, AGENT_HEADER)
}

fn read_header(headers: &HeaderMap, name: &str) -> Option<String> {
    headers
        .get(name)
        .and_then(|value| value.to_str().ok())
        .map(str::to_string)
}

/// Per-job event channel depth. The engine blocks once a slow client falls this
/// far behind, which throttles generation to the reader rather than buffering
/// an unbounded transcript.
const EVENT_CHANNEL_CAPACITY: usize = 128;

/// Request body cap, replacing axum's implicit 2 MB. Batch requests carry whole
/// documents inline — per item, until `shared_prefix` collapses the repetition —
/// so the wire cap must comfortably exceed any request the engine could
/// actually serve, and 100 MB does: real cost is judged in tokens by the queue
/// and max_ctx, not in body bytes.
const MAX_BODY_BYTES: usize = 100 * 1024 * 1024;

/// Comment-line heartbeat, well under the idle timeouts proxies and SDK clients
/// apply to a stream that has produced nothing yet (a long prefill looks
/// exactly like that).
const KEEP_ALIVE_INTERVAL: Duration = Duration::from_secs(15);

/// How long a graceful shutdown may wait for connections to close before the
/// process leaves on its own. A FLOOR, not the whole answer: see
/// [`shutdown_grace`].
const SHUTDOWN_GRACE: Duration = Duration::from_secs(30);

/// What the watchdog allows on top of the disk tier's own flush budget.
///
/// The two waits do not start together: the engine only reaches its flush after
/// it has drained the accepted jobs and imaged the live conversation, while this
/// clock starts at the signal. The margin covers that head start, and being
/// generous costs a shutdown seconds it will not use.
const SHUTDOWN_FLUSH_MARGIN: Duration = Duration::from_secs(5);

/// How often the watchdog re-reads what the disk tier owes. The image that
/// dominates the wait is the LIVE conversation's, and the engine queues it after
/// the signal — a grace fixed at the signal would be sized on an empty queue.
const SHUTDOWN_POLL: Duration = Duration::from_millis(250);

/// How long the watchdog waits before exiting the process out from under
/// whatever is still running.
///
/// Connections are one half and the disk tier is the other. The engine gives the
/// writer `engine::disk_flush_budget(pending)` — bytes at the measured write
/// floor, since one long conversation images several gigabytes — so a watchdog
/// on a flat 30 s would kill a flush the engine had legitimately allowed 40 s
/// for, mid-write, and cost the next server the re-prefill the image existed to
/// avoid. Same budget function, plus the margin, and never below the connection
/// floor.
fn shutdown_grace(pending: u64) -> Duration {
    SHUTDOWN_GRACE.max(engine::disk_flush_budget(pending) + SHUTDOWN_FLUSH_MARGIN)
}

/// Everything a handler needs, cloned per request. `Clone + Send + Sync` is a
/// hard requirement of axum's `State`, which the queue's mutex satisfies.
#[derive(Clone)]
pub struct AppState {
    pub jobs: Arc<JobQueue>,
    /// Every vocabulary this server can speak, keyed by family and built on
    /// first use. Not one tokenizer: two checkpoints on this registry disagree
    /// about what an id means, so the tokenizer and the grammar trie a request
    /// gets follow its [`types::Target`] rather than the process.
    pub vocab: Arc<vocab::Vocabularies>,
    pub settings: Arc<ServeSettings>,
    /// Which checkpoint the engine is holding, stamped by the engine at load
    /// and cleared on every unload. `/health` reads it, and so does the
    /// dashboard's header once a frame.
    pub resident: Arc<types::ResidentModel>,
    /// The process-wide shutdown token. Cancelled by `shutdown_signal`, polled by
    /// the engine, so the running generation aborts and the process exits through
    /// its destructors instead of the shutdown watchdog.
    pub shutdown: Arc<Cancel>,
    /// Reported as the model id by `/v1/models`, and echoed by a request that
    /// names no model of its own.
    pub model_id: String,
    /// What the served GGUF is — the target a request that names nothing, or
    /// names this server's own model id, runs on. A request naming one of the
    /// other official checkpoints runs on that one instead, out of its own hub
    /// file.
    pub default_target: crate::serve::types::Target,
    /// The resolved context length: what the config asks for, capped at what the
    /// checkpoint was converted with. Serves the handler-side "does the prompt
    /// fit" check; the engine re-derives its own copy at load time, which stays
    /// authoritative for engine-side arithmetic.
    pub max_ctx: usize,
    /// The next request id [`submit`] hands out. Ids exist to correlate the
    /// events one request produces — they are never sent to a client and never
    /// appear in a log line — so a plain counter is all they have to be.
    pub next_request_id: Arc<AtomicU64>,
    /// The image engine: its queue and its residency flag. Always present;
    /// the thread loads nothing until the first images request.
    pub images: Arc<images::Handle>,
}

/// A request for a graceful shutdown from something that is not a signal.
///
/// The dashboard's `q` and Ctrl-C go through it — raw mode generates no SIGINT,
/// so a keypress has to reach [`shutdown_signal`] some other way — and by waking
/// that same future they take exactly the path a signal does, watchdog included.
/// A request that arrives before anything is waiting is held rather than lost.
#[derive(Clone, Default)]
pub struct QuitSignal(Arc<tokio::sync::Notify>);

impl QuitSignal {
    pub fn request(&self) {
        self.0.notify_one();
    }

    async fn requested(&self) {
        self.0.notified().await;
    }
}

/// Assemble the runtime, the router and the inference worker, and serve until
/// shutdown.
pub fn run(settings: ServeSettings) -> Result<()> {
    // Read before anything is built: the checkpoint's identity decides the model
    // id every dialect echoes, which the dashboard is constructed around.
    let cfg = engine::read_startup_config(&settings)?;
    let (default_target, unidentified) = engine::identify_checkpoint(&settings, &cfg)?;
    let model_id = model_id(&settings, &default_target);
    let quit = QuitSignal::default();
    // Built before the logger: the dashboard's header reads this cell once a
    // frame rather than being told about loads, so the TUI has to be handed it
    // at construction. Nothing is resident yet — the load is lazy, and the
    // first request is what pays for it.
    let resident = Arc::new(types::ResidentModel::new());
    let image_resident = Arc::new(AtomicBool::new(false));
    let image_model = Arc::<images::ResidentModel>::default();
    // The sink outlives everything that logs: it is started before the first
    // line the server can produce, and the handle's `Drop` stops and joins it on
    // every way out of this function, error paths included. Which sink is the
    // only thing `--tui` decides; every site logs the same events either way.
    let (logger, _sink) = if settings.tui {
        log::spawn_tui_sink(
            tui::Vitals::new(
                model_id.clone(),
                &settings,
                default_target.model,
                Arc::clone(&resident),
                Arc::clone(&image_resident),
                Arc::clone(&image_model),
            ),
            quit.clone(),
        )
    } else {
        log::spawn_stderr_sink()
    };
    log::set_global(logger.clone());
    // The persistent log is opened here and nowhere else: a server outlives the
    // frame its lines were drawn in, and every other surface owns the terminal
    // it printed them to. A log that cannot be opened is one line and not a
    // startup error — a server that serves is worth more than its log.
    if let Some(warning) = logfile::install() {
        logger.log(ServeLog::HostLine(warning));
    }

    // Pinned before the first load, the width being read by every forward from
    // then on. A pin says the same thing at every position, so it is worth one
    // line: it opts out of the tapering that keeps a deep prefill's transients
    // inside the GPU working set.
    if let Some(chunk) = settings.prefill_chunk {
        let effective = crate::ops::set_prefill_chunk(chunk);
        match effective {
            Some(effective) if effective != chunk => logger.log(ServeLog::HostLine(format!(
                "xwen serve: XWEN_PREFILL_CHUNK={effective} outranks prefill_chunk {chunk}; \
                 prefilling {effective} tokens per forward at every position"
            ))),
            _ => logger.log(ServeLog::HostLine(format!(
                "xwen serve: prefilling {chunk} tokens per forward at every position, \
                 instead of narrowing the chunk as the context grows"
            ))),
        }
    }

    // Before binding anything: a bad model path or an unreadable tokenizer is a
    // startup error, not a surprise on the first request.
    if let Some(warning) = unidentified {
        logger.log(warning);
    }
    let (vocabularies, max_ctx) = engine::validate_model(&settings, &cfg, default_target, &logger)?;

    if let Some(line) = remapped_effort_line(
        settings.reasoning_effort,
        default_target.model.chat_dialect(),
        default_target.model.full_name(),
    ) {
        logger.log(ServeLog::HostLine(line));
    }
    if draft_ctx_applies(&settings.draft, default_target.model)
        && let Some(line) = capped_draft_ctx_line(
            settings.draft_ctx,
            default_target.model.draft_ctx_default().min(max_ctx),
            default_target.model.full_name(),
        )
    {
        logger.log(ServeLog::HostLine(line));
    }

    // The queue timeout is DERIVED from the context length unless it was named,
    // so it is not a number anyone can read off the config file. Said once here,
    // where an operator wondering why a request waited nine minutes can find it.
    let derived_timeout = config::default_queue_timeout_secs(settings.context_length);
    if settings.queue_timeout.as_secs() == derived_timeout
        && derived_timeout != config::DEFAULT_QUEUE_TIMEOUT_SECS
    {
        logger.log(ServeLog::HostLine(format!(
            "xwen serve: queue_timeout {derived_timeout}s, sized to cover two maximal \
             prefills at context_length {}",
            settings.context_length,
        )));
    }

    let shutdown = Arc::new(Cancel::default());
    // Filled by the engine thread once it has opened the disk tier, and read only
    // by the shutdown watchdog (`shutdown_grace`).
    let disk_pending: disk_tier::PendingSlot = Arc::default();
    let jobs = Arc::new(JobQueue::new(
        settings.queue_capacity,
        SchedulePolicy {
            schedule: settings.schedule,
            queue_timeout: settings.queue_timeout,
            age_limit: settings.schedule_age_limit,
        },
        logger.clone(),
    ));
    let engine = engine::spawn_engine(
        settings.clone(),
        default_target,
        Arc::clone(&jobs),
        Arc::clone(&resident),
        Arc::clone(&shutdown),
        Arc::clone(&disk_pending),
        logger.clone(),
    );
    let (image_handle, image_engine) = images::spawn(
        &settings,
        Arc::clone(&shutdown),
        logger.clone(),
        image_resident,
        image_model,
    );

    let address = format!("{}:{}", settings.host, settings.port);
    let state = AppState {
        jobs: Arc::clone(&jobs),
        vocab: vocabularies,
        settings: Arc::new(settings),
        resident,
        shutdown: Arc::clone(&shutdown),
        model_id,
        default_target,
        max_ctx,
        next_request_id: Arc::new(AtomicU64::new(1)),
        images: Arc::new(image_handle),
    };

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("building the serve runtime")?;

    let served = runtime.block_on(async {
        let listener = tokio::net::TcpListener::bind(&address)
            .await
            .with_context(|| format!("binding {address}"))?;
        let bound = listener
            .local_addr()
            .unwrap_or_else(|_| ([0, 0, 0, 0], 0).into());
        logger.log(ServeLog::Listening {
            address: bound.to_string(),
            anthropic: state.settings.anthropic,
            openai: state.settings.openai,
        });
        logger.log(ServeLog::ServingModel {
            path: state.settings.model.clone(),
        });

        axum::serve(listener, router(state))
            .with_graceful_shutdown(shutdown_signal(
                Arc::clone(&shutdown),
                Arc::clone(&jobs),
                Arc::clone(&disk_pending),
                logger.clone(),
                quit,
            ))
            .await
            .context("serving")
    });
    // Whatever ended the serve — the graceful shutdown or an error — the engine
    // comes down before any error propagates: cancelling the shutdown token
    // aborts a running generation within one poll, closing the queue unblocks a
    // `take`, and the join runs the engine's destructors (the model's mmap
    // unregisters from the residency set there) on the error path too.
    shutdown.cancel(CancelReason::Shutdown);
    jobs.close();
    logger.log(ServeLog::ShuttingDown);
    let engine_panicked = engine.join().is_err();
    // The image engine exits once the router, and with it the last handle to
    // its queue, is gone; a render in flight finishes first.
    let image_engine_panicked = image_engine.join().is_err();
    served?;
    if engine_panicked {
        anyhow::bail!("the inference thread panicked");
    }
    if image_engine_panicked {
        anyhow::bail!("the image engine thread panicked");
    }
    Ok(())
}

/// What the APIs call the served checkpoint: its full name when the file is one
/// of the official checkpoints (`Qwen3.6-35B-A3B`), quant and file name alike
/// left out of it. A checkpoint that is none of them has no name but its own, so
/// it keeps reporting its basename without the extension, e.g.
/// `laguna-s-2.1-Q4_K_M`.
///
/// That basename comes from [`crate::checkpoint::label_for`], which is also
/// where `xwen generate`, `chat` and `batch` get theirs — one rule, so a file
/// cannot answer to one name on the wire and another in the metrics history.
pub(crate) fn model_id(settings: &ServeSettings, served: &crate::serve::types::Target) -> String {
    if !served.served_file {
        return served.model.full_name().to_string();
    }
    crate::checkpoint::label_for(&settings.model)
}

/// Whether a request on this server may select `model`.
///
/// Two conditions, and they refuse for different reasons.
///
/// [`crate::hub::Model::servable`] is about the engine: a checkpoint whose state
/// no cache image carries would fail nearly every request on a server that
/// snapshots, rewinds and pages conversations out on its ordinary path. Every
/// registry checkpoint answers true today; the condition stays because it is
/// what the next half-ported architecture is refused by.
///
/// [`crate::hub::Model::auto_fetch`] is about the download: a checkpoint whose
/// fetch is over 100 GB is not started in the middle of a request that then
/// blocks on it, so one of those is selectable only once it is really cached.
///
/// The same predicate governs the listing and the resolver on purpose: every id
/// `/v1/models` shows must be one a request can select, and every id it hides
/// must be one a request is refused. Splitting them is how a listing starts
/// advertising something unusable.
pub(crate) fn checkpoint_selectable(model: crate::hub::Model) -> bool {
    model.servable() && (model.auto_fetch() || crate::hub::cached_model(model).is_some())
}

/// The ids `/v1/models` lists: every selectable checkpoint by full name, led by
/// whatever this server is serving. `served` is already a full name when the
/// served GGUF is one of them, which is what keeps it from being listed twice —
/// under its own name and again in the roster.
///
/// The served file leads unconditionally, whatever [`checkpoint_selectable`]
/// says about its checkpoint: it is open on disk, so the download half of the
/// predicate does not apply to it — and the engine half was settled at startup,
/// which refuses to serve a file this build cannot move the cache state of.
fn listed_models(served: &str) -> Vec<String> {
    listed_models_with(served, &checkpoint_selectable)
}

fn listed_models_with(served: &str, selectable: &dyn Fn(crate::hub::Model) -> bool) -> Vec<String> {
    let mut ids = vec![served.to_string()];
    ids.extend(
        crate::hub::MODELS
            .iter()
            .filter(|model| selectable(**model))
            .map(|model| model.full_name().to_string())
            .filter(|name| name != served),
    );
    ids
}

/// The context a prompt for `target` is admitted against.
///
/// NOT the server's own `max_ctx`, which is the SERVED checkpoint's trained
/// context clamped by the configured `context_length` and is measured once at
/// startup. A request naming another checkpoint runs on that one's cache, and
/// the two disagree: `Qwen/Qwen3-4B` trains to 40960 where every other entry
/// here trains to 262144. Judging every request by the served checkpoint's
/// number is wrong in both directions, and both are live on a mixed server:
///
/// - too SMALL, and a 50k prompt to a cached Instruct-2507 on a Qwen3-4B server
///   is a 400 for a conversation that checkpoint would have answered.
/// - too LARGE, and an oversized base-model prompt on an Instruct server is
///   admitted, streams a 200, and fails in the engine — after the client has
///   already been told the request was accepted.
///
/// The served target keeps the startup measurement, which is authoritative for
/// it: its file's own config was read, and for a custom checkpoint that is a
/// fact about the file rather than about the checkpoint it runs as. Every other
/// target is the registry's [`crate::hub::Model::trained_context`] under the
/// same configured cap, which is exactly what `EngineState::load` will resolve
/// when it loads that checkpoint.
pub(crate) fn admission_context(state: &AppState, target: types::Target) -> usize {
    if target == state.default_target {
        return state.max_ctx;
    }
    state
        .settings
        .context_length
        .min(target.model.usable_context())
}
/// The target a request runs on, with the name its response echoes — or the
/// message for the 400 it gets instead.
///
/// One rule for every surface. Absent or empty means the served file. This
/// server's own model id — a checkpoint's full name, or a custom GGUF's file
/// name — means the served file too: it is the id `/v1/models` advertises, so
/// refusing it would advertise something unusable. Any other checkpoint's full
/// name selects that checkpoint, out of its own hub file. Everything else is
/// refused: falling back to the default for an unrecognized name is how an SDK's
/// own model id used to be answered by a model the client never asked for,
/// indistinguishably from a correct request.
///
/// Resolve BEFORE each dialect's `prepare`, which substitutes the served id for
/// an absent field: a file someone named `35b.gguf` must not route model-less
/// requests by its name.
///
/// A correctly spelled checkpoint that this server may not fetch on demand and
/// does not have cached is refused too, with a message saying how to get it
/// ([`checkpoint_selectable`]). That is a 400 rather than a 60-minute download
/// nobody asked for.
pub(crate) fn resolve_requested_model(
    requested: Option<&str>,
    served: crate::serve::types::Target,
    served_id: &str,
) -> Result<(crate::serve::types::Target, String), String> {
    resolve_requested_model_with(requested, served, served_id, &checkpoint_selectable)
}

fn resolve_requested_model_with(
    requested: Option<&str>,
    served: crate::serve::types::Target,
    served_id: &str,
    selectable: &dyn Fn(crate::hub::Model) -> bool,
) -> Result<(crate::serve::types::Target, String), String> {
    let name = match requested.map(str::trim) {
        None | Some("") => return Ok((served, served_id.to_string())),
        Some(name) => name,
    };
    if name.eq_ignore_ascii_case(served_id) {
        return Ok((served, served_id.to_string()));
    }
    let model =
        crate::hub::Model::from_api_name(name).ok_or_else(|| unknown_model_message(name))?;
    if !selectable(model) {
        return Err(unselectable_model_message(model));
    }
    Ok((
        crate::serve::types::Target::official(model),
        model.full_name().to_string(),
    ))
}

/// The 400 for asking a checkpoint whose chat template has no reasoning mode
/// to reason.
///
/// Explicit REQUESTS only. A server-wide thinking_force is an operator default
/// that every dialect already lets a request override, and refusing every
/// request on this checkpoint because the config named a default would make the
/// checkpoint unusable for a reason the client cannot see. The same rule the
/// reasoning_effort gate follows.
///
/// The alternative is to drop the field, which is the silent prompt change the
/// strict-kwargs policy exists to prevent: a client that asked for reasoning and
/// got a bare answer has no way to tell that from a model that chose not to
/// reason.
pub(crate) fn thinking_unsupported_message(
    target: crate::serve::types::Target,
    field: &str,
) -> String {
    format!(
        "{field}: {} renders a chat template with no reasoning mode at all: it has no \
         thinking block to open, and nothing this server can do makes one appear. Drop \
         the field, or send this request to a checkpoint that reasons",
        target.model.full_name()
    )
}
/// The 400 for a checkpoint that IS one of ours and spelled correctly, but that
/// this server will not run.
///
/// Two kinds of reason, and the message says which, because the client's next
/// move differs. One is a `xwen fetch` away. The other is a property of the
/// checkpoint, and is itself per checkpoint rather than a fact about serving:
/// the Qwen3 language models are waiting on their layer stack, while the
/// Z-Image encoder is an encoder over weights with a zero-filled layer and is
/// never going to answer a chat request. A single sentence for both would send
/// one of them somewhere that does not exist.
pub(crate) fn unselectable_model_message(model: crate::hub::Model) -> String {
    if !model.servable() {
        // The same sentence `xwen serve` and `xwen batch` refuse with at
        // startup, because it is the same refusal for the same reason — and the
        // reason is per checkpoint, not a property of serving in general.
        return model.not_servable_message();
    }
    uncached_model_message(model)
}

/// The 400 for a checkpoint that is simply not on this disk — where fetching it
/// inside the request is the thing we will not do. It names the one command that
/// does fetch it, because "not available" without that is a dead end.
pub(crate) fn uncached_model_message(model: crate::hub::Model) -> String {
    format!(
        "model {:?} is not in the Hugging Face cache, and at {} it is not downloaded \
         to satisfy a request; fetch it first with `xwen fetch --model {model}`",
        model.full_name(),
        model.size(),
    )
}

/// The 400 an API answers a `model` it does not know with. Names every valid
/// one — which is exactly what `/v1/models` lists — because a client that sent
/// an alias or an SDK default needs to be told what to send instead.
///
/// SELECTABLE ones, not every entry in the registry. A list is only useful if
/// everything on it works: naming a checkpoint here that a request would then
/// be refused for turns one 400 into two, and the second one is worse because
/// the client did exactly what it was told. The predicate is
/// [`checkpoint_selectable`], the same one the listing uses, so the sentence
/// stays true as entries arrive and become runnable.
pub(crate) fn unknown_model_message(name: &str) -> String {
    unknown_model_message_with(name, &checkpoint_selectable)
}

fn unknown_model_message_with(
    name: &str,
    selectable: &dyn Fn(crate::hub::Model) -> bool,
) -> String {
    let known: Vec<&str> = crate::hub::MODELS
        .iter()
        .filter(|model| selectable(**model))
        .map(|model| model.full_name())
        .collect();
    // Every checkpoint can be unselectable at once — a machine with an empty
    // hub cache and a custom GGUF served from a path — and "this server serves
    // " with nothing after it reads as a bug rather than as the truth.
    if known.is_empty() {
        return format!(
            "unknown model {name:?}: this server serves only the checkpoint it was started \
             with, under the id GET /v1/models reports"
        );
    }
    format!(
        "unknown model {name:?}: this server serves {} (and whatever checkpoint it was started \
         with, under the id GET /v1/models reports)",
        known.join(", ")
    )
}

/// A disabled API's routes are simply never registered, so it 404s like any
/// unknown path — with a JSON body saying which, from the fallback below.
/// `/health` sits outside the auth layer: a readiness probe that needs a
/// credential is a readiness probe nobody wires up.
///
/// Both fallbacks are installed after `route_layer`, which is what keeps them
/// out from behind the auth middleware: a client that guessed the path wrong
/// should be told so, not asked for a key it would not have needed.
fn router(state: AppState) -> Router {
    let mut api = Router::new();
    if state.settings.anthropic {
        api = api
            .route("/v1/messages", post(anthropic::messages))
            .route("/v1/messages/count_tokens", post(anthropic::count_tokens));
    }
    if state.settings.openai {
        api = api
            .route("/v1/chat/completions", post(openai::chat_completions))
            // One handler on three paths; see `images` for why each exists.
            .route("/v1/images/generations", post(images::generations))
            .route("/v1/images/render", post(image_control::render))
            .route("/v1/images/loras", get(image_control::loras))
            .route("/v1/images/preprocess", post(image_control::preprocess))
            .route("/v1/images/edits", post(image_control::edits))
            .route("/v1/images/variations", post(image_control::variations))
            .route("/images/generations", post(images::generations))
            .route(
                "/proxy/openai/images/generations",
                post(images::generations),
            )
            // The image pipelines, which `/v1/models` does not list, on the
            // same three prefixes the generations handler answers on.
            .route("/v1/images/models", get(images::models))
            .route("/images/models", get(images::models))
            .route("/proxy/openai/images/models", get(images::models));
    }
    // The native surface is not a compatibility dialect and has no opt-out: it
    // is the only way to reach the engine capabilities the other two cannot
    // spell.
    api = api
        .route("/xwen/v1/generate", post(native::generate))
        .route("/xwen/v1/batch", post(batch::batch));
    let api = api
        .route("/v1/models", get(models))
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            require_api_key,
        ))
        // axum's implicit body cap is 2 MB, which a batch request over a large
        // shared document exceeds long before anything else does (a client was
        // splitting one batch into fourteen POSTs to fit under it, re-prefilling
        // the shared story each time). 100 MB is still far under anything the
        // engine could choke on — the queue's token estimates and max_ctx judge
        // the real cost — so the wire stops being the binding constraint.
        // NOTE: `layer` wraps only the routes registered ABOVE it; a body-taking
        // route added after this line silently falls back to the 2 MB default.
        .layer(axum::extract::DefaultBodyLimit::max(MAX_BODY_BYTES));

    api.route("/health", get(health))
        .method_not_allowed_fallback(method_not_allowed)
        .fallback(not_found)
        .with_state(state)
}

/// Register a terminating signal, or `None` when the process cannot.
///
/// A listener that fails to register costs this one way down, not the server:
/// Ctrl-C, the dashboard's `q` and an axum error all still reach the same
/// shutdown. Refusing to start over it would be the worse trade.
fn terminating_signal(
    kind: tokio::signal::unix::SignalKind,
    name: &'static str,
    logger: &ServeLogger,
) -> Option<tokio::signal::unix::Signal> {
    match tokio::signal::unix::signal(kind) {
        Ok(stream) => Some(stream),
        Err(e) => {
            logger.log(ServeLog::SignalUnavailable {
                signal: name,
                error: e.to_string(),
            });
            None
        }
    }
}

/// The line that says a server-wide reasoning effort renders as a different
/// level on the served checkpoint. A request naming a level its template lacks
/// is refused, while the operator's default is nearest-mapped so one config
/// file serves every checkpoint; that mapping is silent per request, so it is
/// said once here. `None` when the level is the template's own, or when the
/// template takes no effort at all.
fn remapped_effort_line(
    effort: Option<chat::ReasoningEffort>,
    dialect: chat::ChatDialect,
    label: &str,
) -> Option<String> {
    let effort = effort?;
    if !dialect.supports_reasoning_effort() {
        return None;
    }
    let rendered = dialect.nearest_reasoning_effort(effort);
    (rendered != effort).then(|| {
        format!(
            "xwen serve: reasoning effort {effort} is not a level of {label}'s chat template; \
             requests that name none render {rendered}"
        )
    })
}

/// Whether the served checkpoint would draft under `draft`, so that a drafter
/// context is something it runs into: it has a verify seam, drafting is not
/// off, and when nothing was said about drafting the checkpoint is one that
/// drafts unasked.
fn draft_ctx_applies(draft: &config::DraftMode, model: crate::hub::Model) -> bool {
    model.supports_drafting()
        && match draft {
            config::DraftMode::Off => false,
            config::DraftMode::Default => model.draft_default_on(),
            _ => true,
        }
}

/// The line that says a pinned drafter context stops the served checkpoint's
/// drafter short of where its own default would. `own` is that default, already
/// capped at the context the server runs at. One pinned value applies to every
/// checkpoint, and the kinds want values an order of magnitude apart: a number
/// that suits a block drafter ends a chain head's speculation a few thousand
/// tokens into a conversation it could have followed to the end, and nothing
/// else says so. `None` when nothing is pinned or the pin is not below the
/// default.
fn capped_draft_ctx_line(pinned: Option<usize>, own: usize, label: &str) -> Option<String> {
    let pinned = pinned?;
    (pinned < own).then(|| {
        format!(
            "xwen serve: draft ctx {pinned} is below {label}'s own default of {own}; its \
             drafter stops speculating past position {pinned} (remove `ctx` from [draft], or \
             drop --draft-ctx, to use each checkpoint's default)"
        )
    })
}

/// Wait for one of the registered signals, or forever for one that is not.
async fn signalled(stream: Option<&mut tokio::signal::unix::Signal>) {
    match stream {
        Some(stream) => {
            stream.recv().await;
        }
        None => std::future::pending().await,
    }
}

async fn shutdown_signal(
    shutdown: Arc<Cancel>,
    jobs: Arc<JobQueue>,
    disk_pending: disk_tier::PendingSlot,
    logger: ServeLogger,
    quit: QuitSignal,
) {
    // Every way a `xwen serve` is asked to stop — a signal, a keypress in the
    // dashboard — is the same request, and there is deliberately only one path
    // down from here. SIGTERM and SIGHUP matter as much as Ctrl-C does: a
    // `pkill` or a service manager stopping the server must take the graceful
    // path, which is what tears the dashboard's screen down before the watchdog
    // thread starts and leaves the operator's terminal usable.
    let mut terminate = terminating_signal(
        tokio::signal::unix::SignalKind::terminate(),
        "SIGTERM",
        &logger,
    );
    let mut hangup =
        terminating_signal(tokio::signal::unix::SignalKind::hangup(), "SIGHUP", &logger);
    tokio::select! {
        _ = tokio::signal::ctrl_c() => {}
        () = quit.requested() => {}
        () = signalled(terminate.as_mut()) => {}
        () = signalled(hangup.as_mut()) => {}
    }
    logger.log(ServeLog::ShutdownRequested);
    // The engine polls this token, so the running generation aborts within one
    // poll interval and the process normally exits through its destructors —
    // the model's mmap unregisters from the residency set on the way out.
    shutdown.cancel(CancelReason::Shutdown);
    // Closing the queue unblocks an engine parked in `take`, so it drains the
    // accepted jobs — each dropped unstarted by its own shutdown check — and
    // exits promptly instead of waiting out the watchdog below.
    jobs.close();
    // Graceful shutdown still waits for every open connection, and a stream whose
    // client stopped reading can hold one open indefinitely. The watchdog bounds
    // that wait. It exits the process outright, which runs no destructors; as a
    // last resort that is fine, since the OS reclaims the Metal buffers and the
    // model's mmap either way.
    // How long it bounds that wait is not a constant: the engine is on its way to
    // giving the disk writer a budget sized on the bytes it still owes, and cutting
    // that off mid-write throws away the image and costs the next server a
    // re-prefill. So the grace is re-derived from the same bytes as the engine's,
    // and it only ever grows — the biggest of those bytes, the live conversation's
    // image, is queued after this thread has already started counting.
    std::thread::spawn(move || {
        let owed = || disk_pending.get().map_or(0, disk_tier::PendingBytes::get);
        let start = Instant::now();
        let mut grace = shutdown_grace(owed());
        while let Some(left) = grace.checked_sub(start.elapsed()) {
            std::thread::sleep(left.min(SHUTDOWN_POLL));
            grace = grace.max(shutdown_grace(owed()));
        }
        logger.log(ServeLog::ShutdownGraceExpired { grace });
        // The exit runs no destructors, so the line has to be on its way out
        // before the process is.
        logger.flush();
        std::process::exit(0);
    });
}

/// `POST /v1/messages` on a server started with `--no-anthropic` is the case
/// this exists for: without a body a client sees a bare 404 and reports a
/// network problem, when the answer is a one-line config change.
fn missing_route_message(settings: &ServeSettings, method: &Method, path: &str) -> String {
    if is_anthropic_path(path) && !settings.anthropic {
        return "the Anthropic Messages API is disabled on this server (anthropic = false)"
            .to_string();
    }
    if path.starts_with("/v1/chat/completions") && !settings.openai {
        return "the OpenAI Chat Completions API is disabled on this server (openai = false)"
            .to_string();
    }
    format!("no route for {method} {path}")
}

/// Which dialect a path answers in. The Anthropic routes own `/v1/messages`;
/// the native API owns `/xwen`; every other path — including one that
/// matched nothing — answers in the OpenAI shape, which is what the rest of
/// the surface uses.
pub(crate) fn is_anthropic_path(path: &str) -> bool {
    path.starts_with("/v1/messages")
}

pub(crate) fn is_native_path(path: &str) -> bool {
    path.starts_with("/xwen")
}

/// An error for a request that never reached a handler, in the dialect its path
/// belongs to.
pub(crate) fn routing_error(
    path: &str,
    status: StatusCode,
    anthropic_kind: &str,
    openai_code: &str,
    message: String,
) -> ApiError {
    if is_anthropic_path(path) {
        anthropic::error(status, anthropic_kind, message)
    } else if is_native_path(path) {
        native::error(status, anthropic_kind, message)
    } else {
        openai::error(status, "invalid_request_error", Some(openai_code), message)
    }
}

async fn not_found(State(state): State<AppState>, method: Method, uri: Uri) -> Response {
    routing_error(
        uri.path(),
        StatusCode::NOT_FOUND,
        "not_found_error",
        "unknown_url",
        missing_route_message(&state.settings, &method, uri.path()),
    )
    .into_response()
}

/// A known path reached with the wrong verb. Axum answers this one with a bare
/// 405 by default, which is a body an SDK cannot parse; the `Allow` header it
/// attaches to the response says which method the path does take.
async fn method_not_allowed(method: Method, uri: Uri) -> Response {
    routing_error(
        uri.path(),
        StatusCode::METHOD_NOT_ALLOWED,
        "invalid_request_error",
        "method_not_supported",
        format!(
            "{method} is not allowed on {}: see the Allow header for the method it takes",
            uri.path()
        ),
    )
    .into_response()
}

/// `GET /health` — cheap enough to poll, and truthful about the lazy load.
async fn health(State(state): State<AppState>) -> Response {
    // One read answers both fields, so they cannot disagree: a `model` naming a
    // checkpoint beside `model_loaded: false` would be a stale name from an
    // unload, which is the one thing an operational probe must never report.
    // `model` is null before the first lazy load and after every unload; when
    // it is there it is the same string `/v1/models` lists and a request selects
    // the checkpoint by, which on a custom-GGUF server is the file's own id.
    let resident = state.resident.get();
    // The same rule for the image engine: the flag is derived from the name.
    let image_model = state.images.resident_model();
    axum::Json(json!({
        "status": "ok",
        "model_loaded": resident.is_some(),
        "model": resident.map(|target| model_id(&state.settings, &target)),
        "image_model_loaded": image_model.is_some(),
        "image_model": image_model,
    }))
    .into_response()
}

/// `GET /v1/models` — every checkpoint this server can load, by the full name a
/// request's `model` field selects it with, the default one first. Exactly one
/// entry per checkpoint: the ids here are the same strings the APIs accept, so
/// a checkpoint listed twice under two spellings is a client picking between
/// two names for one model. A GGUF that is none of the official checkpoints
/// leads the list under its own file name, which is what a request reaches it
/// by. Each entry carries both APIs' field names so either SDK's model list
/// parses it.
async fn models(State(state): State<AppState>) -> Response {
    let created = model_mtime(&state.settings);
    let entry = |id: &str| {
        json!({
            "id": id,
            "object": "model",
            "created": created,
            "owned_by": "xwen",
            "type": "model",
            "display_name": id,
            "created_at": rfc3339_utc(created),
        })
    };
    let ids = listed_models(&state.model_id);
    let data: Vec<Value> = ids.iter().map(|id| entry(id)).collect();
    axum::Json(json!({
        "object": "list",
        "data": data,
        "has_more": false,
        "first_id": ids.first(),
        "last_id": ids.last(),
    }))
    .into_response()
}

/// The checkpoint's mtime, which is the closest thing a local file has to a
/// release date. Falls back to now for a model on a filesystem without one.
fn model_mtime(settings: &ServeSettings) -> u64 {
    std::fs::metadata(&settings.model)
        .and_then(|meta| meta.modified())
        .ok()
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map(|since| since.as_secs())
        .unwrap_or_else(unix_now)
}

pub(crate) fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// UTC RFC 3339, via Howard Hinnant's civil-from-days. A date formatter is all
/// `/v1/models` needs from a calendar, which does not justify a date crate.
fn rfc3339_utc(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let time = secs % 86_400;

    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let day_of_era = z.rem_euclid(146_097);
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let year = year_of_era + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_prime = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_prime + 2) / 5 + 1;
    let month = if month_prime < 10 {
        month_prime + 3
    } else {
        month_prime - 9
    };
    let year = if month <= 2 { year + 1 } else { year };

    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        time / 3600,
        (time % 3600) / 60,
        time % 60
    )
}

/// Rejects a request whose credentials do not match `settings.api_key`, in the
/// dialect of the API it was aimed at. With no key configured every request
/// passes, credentials or not — which is why the default bind is loopback.
async fn require_api_key(State(state): State<AppState>, request: Request, next: Next) -> Response {
    let expected = state.settings.api_key.as_deref();
    let headers = request.headers();
    let presented = presented_key(
        headers.get("x-api-key").and_then(|v| v.to_str().ok()),
        headers
            .get(axum::http::header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok()),
    );
    if authorized(expected, presented) {
        return next.run(request).await;
    }

    let message = "invalid or missing API key: send it as x-api-key or Authorization: Bearer";
    let path = request.uri().path();
    if is_anthropic_path(path) {
        anthropic::error(StatusCode::UNAUTHORIZED, "authentication_error", message).into_response()
    } else if is_native_path(path) {
        native::error(StatusCode::UNAUTHORIZED, "authentication_error", message).into_response()
    } else if images::is_images_path(path) {
        // 403, not 401: ComfyUI's client turns a 401 into "please log in to
        // comfy.org" before it reads the body, and the body is the whole point.
        openai::error(
            StatusCode::FORBIDDEN,
            "invalid_request_error",
            Some("invalid_api_key"),
            message,
        )
        .into_response()
    } else {
        openai::error(
            StatusCode::UNAUTHORIZED,
            "invalid_request_error",
            Some("invalid_api_key"),
            message,
        )
        .into_response()
    }
}

/// The key a request presents. `x-api-key` (Anthropic's spelling) wins over
/// `Authorization: Bearer` (OpenAI's) when both are set; an Authorization
/// header with any other scheme presents nothing.
pub(crate) fn presented_key<'a>(
    x_api_key: Option<&'a str>,
    authorization: Option<&'a str>,
) -> Option<&'a str> {
    if let Some(key) = x_api_key {
        return Some(key);
    }
    let (scheme, value) = authorization?.split_once(' ')?;
    scheme.eq_ignore_ascii_case("bearer").then(|| value.trim())
}

/// No configured key accepts everything, including a request with no
/// credentials at all.
pub(crate) fn authorized(expected: Option<&str>, presented: Option<&str>) -> bool {
    match (expected, presented) {
        (None, _) => true,
        (Some(_), None) => false,
        (Some(expected), Some(presented)) => secrets_match(expected, presented),
    }
}

/// Compare two keys without an early exit, so how long the answer takes says
/// nothing about how many leading bytes were right. The lengths are folded in
/// the same way, and the loop runs over the longer of the two: a caller cannot
/// learn the expected key's length from the timing either.
fn secrets_match(expected: &str, presented: &str) -> bool {
    let (expected, presented) = (expected.as_bytes(), presented.as_bytes());
    let mut difference = expected.len() ^ presented.len();
    for index in 0..expected.len().max(presented.len()) {
        let a = expected.get(index).copied().unwrap_or(0);
        let b = presented.get(index).copied().unwrap_or(0);
        difference |= usize::from(a ^ b);
    }
    difference == 0
}

/// An error response in one API's envelope, built by that API's module.
#[derive(Debug)]
pub(crate) struct ApiError {
    pub status: StatusCode,
    pub body: Value,
    /// Extra response headers. `Retry-After` on the queue-full answer is the
    /// one user; almost every error carries none, which is why the builders
    /// default it empty and [`ApiError::with_header`] adds to it.
    pub headers: Vec<(&'static str, String)>,
}

impl ApiError {
    pub fn with_header(mut self, name: &'static str, value: impl Into<String>) -> Self {
        self.headers.push((name, value.into()));
        self
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let mut response = (self.status, axum::Json(self.body)).into_response();
        for (name, value) in self.headers {
            match axum::http::HeaderValue::from_str(&value) {
                Ok(value) => {
                    response.headers_mut().insert(name, value);
                }
                // The names and values are compile-time strings from the
                // builders; an unencodable one is a bug worth hearing about,
                // not worth failing the response over.
                // `into_response` is a trait method with no access to the
                // server's state, so this one site reports through the
                // process-wide logger instead of a threaded handle.
                Err(_) => log::log_global(ServeLog::InvalidHeaderDropped { name, value }),
            }
        }
        response
    }
}

/// A normalized request. The messages are still unrendered here; [`submit`]
/// renders and encodes them, so the engine only ever deals in token ids.
pub(crate) struct JobRequest {
    pub messages: Vec<Message>,
    pub enable_thinking: bool,
    /// Replay superseded turns' reasoning, or `None` for the checkpoint
    /// template's own default (3.6 drops it, 3.8 keeps it).
    pub preserve_thinking: Option<bool>,
    /// The template `reasoning_effort` level, or `None` for the template's own
    /// default. The dialects fold the server-wide `[thinking] effort` setting
    /// in before the job is built, so `None` here really is the template
    /// default. Rendered by the 3.8 template only; a REQUEST naming a level is
    /// a 400 on a 3.6 target, so on 3.6 only the server-wide default reaches
    /// this field, where it renders nothing.
    pub reasoning_effort: Option<chat::ReasoningEffort>,
    pub max_think: Option<usize>,
    pub max_tokens: usize,
    pub sampling: SamplerOptions,
    pub stop_sequences: Vec<String>,
    /// Tool definitions in the OpenAI object shape, or empty for a request that
    /// carries none (including one whose tools the server was told to drop).
    pub tools: Vec<Value>,
    /// Schema constraint compiled from `response_format` /
    /// `output_config.format`, or `None` for an unconstrained reply. Mutually
    /// exclusive with `tools` — the dialects reject the combination.
    pub grammar: Option<crate::constrain::Grammar>,
    /// The start of the turn to hand the model, written into the generation
    /// header. Only the native dialect can express one; the compat dialects
    /// always send `None`.
    pub continuation: Option<chat::Continuation>,
}

/// Why a job never reached the engine.
#[derive(Debug)]
pub(crate) enum SubmitError {
    /// The request cannot be served as written — a prompt that does not fit the
    /// context, an impossible parameter, a conversation the template cannot
    /// render. A 400 in either dialect.
    Invalid(String),
    /// The queue is full: too many requests are already waiting on the one
    /// model. Retryable, and both APIs say so with their "overloaded" status.
    Overloaded,
    /// The inference thread is gone, which no retry fixes.
    EngineGone,
}

/// A rendered conversation, encoded into the exact ids the engine prefills.
/// Built by [`encode_conversation`], the one render+encode implementation both
/// dialects' generation paths and `count_tokens` share — so a counted prompt is
/// byte-for-byte the prompt a generation would prefill.
pub(crate) struct EncodedPrompt {
    pub tokens: Vec<u32>,
    /// Length of the shared-context span; the generation header starts here.
    pub boundary: usize,
    /// Number of tokens up to and including the leading system block, when the
    /// conversation renders one. It is the deepest position a different
    /// conversation from the same client still agrees with, which is why the
    /// engine snapshots the KV cache there as well as at the boundary.
    pub anchor: Option<usize>,
    /// Where the generation header leaves the model with respect to its
    /// reasoning block: inside one it opened, in the answer, or waiting on an
    /// opener the model writes itself. See `chat::ThinkingEntry`.
    pub thinking_entry: chat::ThinkingEntry,
    /// Token count of the response prefix a continuation put at the end of the
    /// header, or 0 when the request supplied none. Those are the last
    /// `prefix_len` ids of `tokens`.
    pub prefix_len: usize,
}

/// Render a conversation and encode it, split at the generation header.
///
/// The two halves tokenize independently: the header opens with the added token
/// `<assistant>`, which BPE never merges into its neighbours, so
/// `encode(context) ++ encode(header) == encode(context ++ header)` —
/// `chat::tests::prompt_parts_split_on_a_token_boundary` guards exactly this.
/// No special tokens are added; the template already wrote the BOS into the
/// context half.
///
/// The context is encoded with the client-content byte ranges, so an added-token
/// string inside a message body — a user quoting `<tool_call>` — encodes as
/// plain text instead of a control token the parser would act on. The header is
/// encoded the same way: it is template-emitted apart from a continuation's
/// injected reasoning and response prefix, and with no continuation the ranges
/// are empty, which encodes exactly as plain `encode` does.
///
/// The context is itself encoded in two spans, split at the end of the leading
/// system block, so the anchor position is counted rather than guessed. That
/// split is a token boundary as well (see [`chat::PromptParts::system_end`]);
/// `tests::the_system_block_ends_on_a_token_boundary` pins the whole three-span
/// encoding against a single-shot one. A rendered response prefix splits the
/// header in the same way, so its token count is counted rather than guessed;
/// the seam there is the added token `</think>`.
pub(crate) fn encode_conversation(
    tokenizer: &LagunaTokenizer,
    messages: &[Message],
    dialect: chat::ChatDialect,
    enable_thinking: bool,
    preserve_thinking: Option<bool>,
    reasoning_effort: Option<chat::ReasoningEffort>,
    tools: Vec<Value>,
    continuation: Option<&chat::Continuation>,
) -> Result<EncodedPrompt> {
    // The checkpoint's template supplies every option the request left open:
    // `None` for preserve or effort means that template's own default.
    let mut opts = ChatOptions::for_dialect(dialect);
    opts.enable_thinking = enable_thinking;
    opts.tools = tools;
    if let Some(preserve) = preserve_thinking {
        opts.preserve_thinking = preserve;
    }
    if let Some(effort) = reasoning_effort {
        opts.reasoning_effort = effort;
    }
    let chat::PromptParts {
        context,
        header,
        content_ranges,
        header_content_ranges,
        header_prefix_start,
        thinking_entry,
        system_end,
    } = chat::build_prompt_parts_with_spans_continued(messages, &opts, continuation)?;
    let (mut tokens, anchor) = match system_end {
        Some(split) => {
            let (system_ranges, body_ranges) = split_content_ranges(&content_ranges, split);
            let mut tokens = tokenizer.encode_prompt(&context[..split], &system_ranges)?;
            let anchor = tokens.len();
            tokens.extend(tokenizer.encode_prompt(&context[split..], &body_ranges)?);
            (tokens, Some(anchor))
        }
        None => (tokenizer.encode_prompt(&context, &content_ranges)?, None),
    };
    let boundary = tokens.len();
    let prefix_len = match header_prefix_start {
        Some(split) => {
            let (head_ranges, prefix_ranges) = split_content_ranges(&header_content_ranges, split);
            tokens.extend(tokenizer.encode_prompt(&header[..split], &head_ranges)?);
            let prefix = tokenizer.encode_prompt(&header[split..], &prefix_ranges)?;
            let prefix_len = prefix.len();
            tokens.extend(prefix);
            prefix_len
        }
        None => {
            tokens.extend(tokenizer.encode_prompt(&header, &header_content_ranges)?);
            0
        }
    };
    Ok(EncodedPrompt {
        tokens,
        boundary,
        anchor,
        thinking_entry,
        prefix_len,
    })
}

/// Divide client-content byte ranges at `at` into the ranges of the text before
/// it and the ranges of the text after, the latter rebased onto that half.
///
/// A range is clipped rather than assigned to one side, so a range spanning the
/// split would keep both of its halves marked as client content. None does: the
/// split falls between two template-emitted pushes and every range covers one
/// client string.
fn split_content_ranges(
    ranges: &[std::ops::Range<usize>],
    at: usize,
) -> (Vec<std::ops::Range<usize>>, Vec<std::ops::Range<usize>>) {
    let head = ranges
        .iter()
        .map(|r| r.start.min(at)..r.end.min(at))
        .filter(|r| !r.is_empty())
        .collect();
    let tail = ranges
        .iter()
        .map(|r| r.start.max(at) - at..r.end.max(at) - at)
        .filter(|r| !r.is_empty())
        .collect();
    (head, tail)
}

/// Render, encode and hand a job to the inference thread, returning the channel
/// its events will arrive on and the guard that cancels the job when the
/// response it feeds is dropped. Never blocks on the queue: a full one is
/// reported, not waited on.
///
/// Everything that can be judged from the request alone is judged here, before
/// the queue, so the engine only ever sees a prompt that fits and a rejected
/// request costs it nothing.
///
/// `dialect`, `streaming` and `who` are the caller's own facts about the
/// request, and only a handler knows them; they travel with the job as its
/// [`RequestOrigin`] so the events one request produces can be told from
/// another's.
pub(crate) fn submit(
    state: &AppState,
    request: JobRequest,
    dialect: Dialect,
    streaming: bool,
    model: crate::serve::types::Target,
    who: ClientId,
) -> std::result::Result<(mpsc::Receiver<EngineEvent>, CancelGuard), SubmitError> {
    if request.max_tokens == 0 {
        return Err(SubmitError::Invalid(
            "max_tokens must be at least 1".to_string(),
        ));
    }
    // Flint's tool-call format renders (`chat::ChatDialect::supports_tools`),
    // but the engine's call parser reads the Qwen 3.6 `<function=…>` form only,
    // so a call the model writes would come back as text. Refused until the
    // GLM-style `<arg_key>`/`<arg_value>` parser exists.
    if !request.tools.is_empty() && model.model.chat_dialect() == crate::chat::ChatDialect::Flint {
        return Err(SubmitError::Invalid(format!(
            "{} cannot take tools on this server yet: its tool-call format is rendered but \
             not parsed back out of a reply; send the request without tools",
            model.model.full_name()
        )));
    }
    // The vocabulary follows the TARGET, never the process: a request naming
    // the other family is encoded with that family's ids, and one naming a
    // family this machine holds no tokenizer for is refused here rather than
    // silently encoded with the wrong one.
    let vocab = state
        .vocab
        .for_target(model)
        .map_err(|e| SubmitError::Invalid(format!("{e:#}")))?;
    let prompt = encode_conversation(
        vocab.tokenizer(),
        &request.messages,
        model.model.chat_dialect(),
        request.enable_thinking,
        request.preserve_thinking,
        request.reasoning_effort,
        request.tools.clone(),
        request.continuation.as_ref(),
    )
    .map_err(|e| SubmitError::Invalid(format!("rendering the prompt failed: {e:#}")))?;
    // Against the CHECKPOINT THAT WILL ANSWER, not against the one this server
    // was started on: see `admission_context`.
    let max_ctx = admission_context(state, model);
    if prompt.tokens.len() >= max_ctx {
        // A context held below the trained one says why, so the refusal reads
        // as unverified here and not as the model's own limit.
        let capped = model
            .model
            .context_cap_reason()
            .filter(|_| max_ctx == model.model.usable_context())
            .map(|reason| format!(" ({reason})"))
            .unwrap_or_default();
        return Err(SubmitError::Invalid(format!(
            "the prompt is {} tokens, which leaves no room to reply inside {}'s \
             {max_ctx}-token context{capped}: shorten the conversation, raise context_length, \
             or send it to a checkpoint with a longer one",
            prompt.tokens.len(),
            model.model.full_name(),
        )));
    }

    // Armed with the prompt's own thinking state: a header that opens `<think>`
    // keeps the grammar dormant until `</think>` commits. A response prefix the
    // header already wrote is fed in ahead of the first draw, so the mask
    // continues that document instead of starting a second one.
    // The marker ids the grammar watches for come from the tokenizer the
    // request was encoded with, so the arming edge is that vocabulary's own.
    let specials = *vocab.tokenizer().specials();
    let grammar = match request.grammar {
        None => None,
        Some(grammar) => {
            let mut state = grammar.into_state(prompt.thinking_entry, specials);
            if prompt.prefix_len > 0 {
                debug_assert!(
                    !prompt.thinking_entry.starts_in_thinking(),
                    "a prefix is only renderable past the closing </think>"
                );
                let prefix = &prompt.tokens[prompt.tokens.len() - prompt.prefix_len..];
                state.consume_prefix(prefix).map_err(|e| {
                    SubmitError::Invalid(format!(
                        "response prefix rejected by the output schema: {e:#}"
                    ))
                })?;
            }
            Some(state)
        }
    };

    let (events, receiver) = mpsc::channel(EVENT_CHANNEL_CAPACITY);
    let cancel = Arc::new(Cancel::default());
    let prompt_tokens = prompt.tokens.len();
    let job = GenerationJob {
        origin: RequestOrigin {
            id: state.next_request_id.fetch_add(1, Ordering::Relaxed),
            dialect,
            streaming,
            client: who.client,
            session: who.session,
            agent: who.agent,
        },
        model,
        prompt: prompt.tokens,
        boundary: prompt.boundary,
        anchor: prompt.anchor,
        thinking_entry: prompt.thinking_entry,
        // A thinking budget governs an OPEN reasoning span. When the header
        // already closed one (a native continuation), an armed ThinkBudget
        // would wait forever for a decoded </think> and eventually force its
        // wrap-up into the answer — the budget must die with the span.
        // A budget paces a reasoning block, so it survives only where the
        // reply can hold one — including a Qwen3 prompt whose block the MODEL
        // opens, where the decode loop holds the schedule until it does.
        max_think: request
            .max_think
            .filter(|_| prompt.thinking_entry.may_think()),
        max_tokens: request.max_tokens,
        sampling: request.sampling,
        stop_sequences: request.stop_sequences,
        tools: request.tools,
        grammar,
        cancel: Arc::clone(&cancel),
        deadline: None,
        events,
    };
    state
        .jobs
        .push(Queued {
            job: types::Job::Generation(Box::new(job)),
            submitted: Instant::now(),
            prompt_tokens,
        })
        .map(|()| (receiver, CancelGuard::new(cancel)))
}

/// One generation, buffered — what a non-streaming request answers with.
pub(crate) struct Completion {
    pub input_tokens: usize,
    pub cached_tokens: usize,
    pub thinking: String,
    pub text: String,
    /// In the order the model wrote them.
    pub tool_calls: Vec<CompletedToolCall>,
    pub stop: StopKind,
    pub output_tokens: usize,
    pub thinking_tokens: usize,
}

/// A tool call with its argument deltas already joined. The engine guarantees
/// `arguments` is one complete JSON object, so a handler that has to parse it —
/// Anthropic's `input` field does — never has to cope with a fragment.
pub(crate) struct CompletedToolCall {
    pub name: String,
    pub arguments: String,
}

/// How a generation failed after the job was accepted.
pub(crate) enum EngineFailure {
    /// The engine reported this message. `request_fault` is the engine's own
    /// classification: true when the request could not have been served as
    /// written, false when the server failed to serve a valid one.
    Reported {
        message: String,
        request_fault: bool,
    },
    /// The engine dropped the channel without a terminal event.
    Hangup,
}

/// Drain a job's events into a single completion.
pub(crate) async fn collect_completion(
    events: &mut mpsc::Receiver<EngineEvent>,
) -> std::result::Result<Completion, EngineFailure> {
    let mut completion = Completion {
        input_tokens: 0,
        cached_tokens: 0,
        thinking: String::new(),
        text: String::new(),
        tool_calls: Vec::new(),
        stop: StopKind::EndTurn,
        output_tokens: 0,
        thinking_tokens: 0,
    };
    while let Some(event) = events.recv().await {
        match event {
            EngineEvent::Start {
                input_tokens,
                cached_tokens,
            } => {
                completion.input_tokens = input_tokens;
                completion.cached_tokens = cached_tokens;
            }
            EngineEvent::Thinking(delta) => completion.thinking.push_str(&delta),
            EngineEvent::Text(delta) => completion.text.push_str(&delta),
            EngineEvent::ToolCallStart { name } => completion.tool_calls.push(CompletedToolCall {
                name,
                arguments: String::new(),
            }),
            // Deltas belong to the call the engine most recently started; it never
            // interleaves calls, and never sends a delta before a start.
            EngineEvent::ToolCallDelta(delta) => {
                if let Some(call) = completion.tool_calls.last_mut() {
                    call.arguments.push_str(&delta);
                }
            }
            EngineEvent::ToolCallEnd => {}
            EngineEvent::Done {
                stop,
                output_tokens,
                thinking_tokens,
            } => {
                completion.stop = stop;
                completion.output_tokens = output_tokens;
                completion.thinking_tokens = thinking_tokens;
                return Ok(completion);
            }
            EngineEvent::Error {
                message,
                request_fault,
            } => {
                return Err(EngineFailure::Reported {
                    message,
                    request_fault,
                });
            }
            // A generation's channel never carries a batch document; one here is
            // a protocol bug, reported as the server fault it is.
            EngineEvent::BatchDone(_) => {
                return Err(EngineFailure::Reported {
                    message: "the engine answered a generation with a batch response".to_string(),
                    request_fault: false,
                });
            }
        }
    }
    Err(EngineFailure::Hangup)
}

/// One server-sent event, still in wire form. Keeping the name and the payload
/// as plain strings until the last moment is what makes an API's event sequence
/// assertable: axum's `Event` is write-only.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SseFrame {
    /// The `event:` line, or `None` for an unnamed event (OpenAI's dialect).
    pub name: Option<&'static str>,
    pub data: String,
}

impl SseFrame {
    pub fn named(name: &'static str, data: Value) -> Self {
        Self {
            name: Some(name),
            data: data.to_string(),
        }
    }

    pub fn unnamed(data: Value) -> Self {
        Self {
            name: None,
            data: data.to_string(),
        }
    }

    /// Named events write `event:` before `data:`. Both orders are legal SSE,
    /// but the Messages API documents this one and parsers written against its
    /// transcripts dispatch on the name before they have read the payload.
    /// Axum's `Event` appends each field as it is set, so the call order here is
    /// the wire order.
    fn into_event(self) -> Event {
        match self.name {
            Some(name) => Event::default().event(name).data(self.data),
            None => Event::default().data(self.data),
        }
    }
}

/// Renders the engine's events in one API's dialect. Encoders are stateful
/// because both dialects decide what to emit from what came before — the
/// Anthropic one cannot even assign a block index until it knows whether the
/// turn produced any thinking text.
pub(crate) trait SseEncoder: Unpin + Send + 'static {
    /// Append the frames for one engine event. Returns true once the stream is
    /// complete, after which the engine's channel is not polled again.
    fn on_event(&mut self, event: EngineEvent, out: &mut VecDeque<SseFrame>) -> bool;
    /// Append the frames for the engine hanging up without a terminal event.
    fn on_hangup(&mut self, out: &mut VecDeque<SseFrame>);
}

/// The engine's event channel, rendered as SSE. The receiver and the cancel
/// guard both live inside the stream, so a client that disconnects drops the
/// response body and with it cancels the generation nobody is listening to.
struct EventStream<E> {
    events: mpsc::Receiver<EngineEvent>,
    /// Fires `ClientGone` when the response body is dropped — before the engine
    /// would have noticed the closed channel at its next send.
    _guard: CancelGuard,
    encoder: E,
    pending: VecDeque<SseFrame>,
    finished: bool,
}

impl<E: SseEncoder> Stream for EventStream<E> {
    type Item = std::result::Result<Event, Infallible>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        loop {
            if let Some(frame) = this.pending.pop_front() {
                return Poll::Ready(Some(Ok(frame.into_event())));
            }
            if this.finished {
                return Poll::Ready(None);
            }
            match this.events.poll_recv(cx) {
                Poll::Ready(Some(event)) => {
                    this.finished = this.encoder.on_event(event, &mut this.pending);
                }
                Poll::Ready(None) => {
                    this.encoder.on_hangup(&mut this.pending);
                    this.finished = true;
                }
                Poll::Pending => return Poll::Pending,
            }
        }
    }
}

/// Wrap a job's events in an SSE response, heartbeat included. The guard rides
/// along so the generation is cancelled the moment the body is dropped.
pub(crate) fn sse_response<E: SseEncoder>(
    events: mpsc::Receiver<EngineEvent>,
    guard: CancelGuard,
    encoder: E,
) -> Response {
    let stream = EventStream {
        events,
        _guard: guard,
        encoder,
        pending: VecDeque::new(),
        finished: false,
    };
    Sse::new(stream)
        .keep_alive(
            KeepAlive::new()
                .interval(KEEP_ALIVE_INTERVAL)
                .text("keep-alive"),
        )
        .into_response()
}

/// A random request id, in the `<prefix><suffix>` shape both APIs use.
pub(crate) fn random_id(prefix: &str) -> String {
    use rand::Rng;
    const ALPHABET: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    let mut rng = rand::rng();
    let mut id = String::with_capacity(prefix.len() + 24);
    id.push_str(prefix);
    for _ in 0..24 {
        id.push(ALPHABET[rng.random_range(0..ALPHABET.len())] as char);
    }
    id
}

#[cfg(test)]
pub(crate) mod testutil {
    use super::*;
    use std::path::PathBuf;

    /// The embedded vocabulary, built once for the whole suite.
    ///
    /// Every dialect's `prepare` needs one, because the trie a schema compiles
    /// against is the target's. Shared through a `OnceLock` because building it
    /// costs ~150 ms and the tests that ask for it are the ones that do not care
    /// which vocabulary it is: the Qwen 3.6 family's is what a `laguna-s-2.1`
    /// fixture target speaks.
    pub(crate) fn vocab() -> Arc<vocab::Vocabulary> {
        static VOCAB: std::sync::OnceLock<Arc<vocab::Vocabulary>> = std::sync::OnceLock::new();
        Arc::clone(VOCAB.get_or_init(|| {
            vocab::Vocabularies::hub_only()
                .for_family(crate::hub::VocabFamily::Qwen36)
                .expect("the embedded vocabulary builds")
        }))
    }

    /// A minimal job request: one user turn, no thinking, no schema, no tools.
    /// The dialect tests that go through `submit` build on this rather than on
    /// their own literal, so a new `JobRequest` field lands in one place.
    pub(crate) fn plain_request(max_tokens: usize) -> JobRequest {
        JobRequest {
            messages: vec![chat::Message::User("Hi".into())],
            enable_thinking: false,
            preserve_thinking: None,
            reasoning_effort: None,
            max_think: None,
            max_tokens,
            sampling: crate::sampler::SamplerOptions::default(),
            stop_sequences: Vec::new(),
            tools: Vec::new(),
            grammar: None,
            continuation: None,
        }
    }

    /// Every vocabulary a test server can reach, with no served file to prefer:
    /// the embedded one, plus whatever the hub cache holds for the other family.
    pub(crate) fn vocabularies() -> Arc<vocab::Vocabularies> {
        Arc::new(vocab::Vocabularies::hub_only())
    }

    /// Settings with the documented defaults, for the request-preparation
    /// tests: they exercise the "request said nothing, fall back to the server"
    /// half of every mapping. One deliberate exception: `draft` is pinned to
    /// `None` where production zero-flag resolves to `Some("official")` —
    /// these tests never load a model, so a drafter path would be dead weight,
    /// but it means nothing routed through this helper exercises
    /// draft-enabled defaults.
    pub(crate) fn settings() -> ServeSettings {
        ServeSettings {
            model: PathBuf::from("/models/laguna-s-2.1-Q4_K_M.gguf"),
            host: config::DEFAULT_HOST.to_string(),
            port: config::DEFAULT_PORT,
            context_length: config::DEFAULT_CONTEXT_LENGTH,
            prefill_chunk: None,
            idle_unload: Some(Duration::from_secs(300)),
            anthropic: true,
            openai: true,
            api_key: None,
            tools_mode: config::DEFAULT_TOOLS_MODE,
            queue_capacity: config::DEFAULT_QUEUE_CAPACITY,
            queue_timeout: Duration::from_secs(config::DEFAULT_QUEUE_TIMEOUT_SECS),
            request_prefill_rate: config::DEFAULT_REQUEST_PREFILL_RATE,
            request_decode_rate: config::DEFAULT_REQUEST_DECODE_RATE,
            request_slack: Duration::from_secs(config::DEFAULT_REQUEST_SLACK_SECS),
            schedule: config::DEFAULT_SCHEDULE,
            schedule_age_limit: Duration::from_secs(config::DEFAULT_SCHEDULE_AGE_LIMIT_SECS),
            tui: config::DEFAULT_TUI,
            thinking_force: config::DEFAULT_THINKING_FORCE,
            thinking_budget: None,
            reasoning_effort: None,
            temperature: None,
            top_k: None,
            top_p: None,
            presence_penalty: None,
            cache_snapshots: config::DEFAULT_CACHE_SNAPSHOTS,
            cache_slots: config::DEFAULT_CACHE_SLOTS,
            cache_budget_gib: config::DEFAULT_CACHE_BUDGET_GIB,
            // No disk tier for a handler test: nothing here reaches the engine, and
            // a test that touched the owner's real cache directory would be a bug.
            cache_dir: None,
            disk_cache: false,
            disk_max_gib: config::DEFAULT_DISK_MAX_GIB,
            disk_min_tokens: config::DEFAULT_DISK_MIN_TOKENS,
            draft: config::DraftMode::Off,
            draft_max: None,
            draft_p_min: None,
            draft_pause_margin: None,
            draft_ctx: None,
            // Absent, so the images route renders at the pipeline's own count.
            image_steps: None,
        }
    }

    /// Render a prepared job's conversation the way [`encode_conversation`]
    /// would under `dialect` — the render half of the encode path, mirroring
    /// its option assembly — for asserting what a checkpoint's template keeps
    /// or drops from the history a dialect normalized.
    pub(crate) fn render(job: &JobRequest, dialect: chat::ChatDialect) -> String {
        let mut opts = ChatOptions::for_dialect(dialect);
        opts.enable_thinking = job.enable_thinking;
        opts.tools = job.tools.clone();
        if let Some(preserve) = job.preserve_thinking {
            opts.preserve_thinking = preserve;
        }
        if let Some(effort) = job.reasoning_effort {
            opts.reasoning_effort = effort;
        }
        chat::build_prompt(&job.messages, &opts).expect("the conversation renders")
    }

    /// A conversation as `role:text` lines. `chat::Message` has no `PartialEq`,
    /// and the rendered shape is what the assertions are actually about.
    pub(crate) fn shape(messages: &[Message]) -> Vec<String> {
        messages
            .iter()
            .map(|message| match message {
                Message::System(text) => format!("system:{text}"),
                Message::Developer(text) => format!("developer:{text}"),
                Message::User(text) => format!("user:{text}"),
                Message::Assistant {
                    content, reasoning, ..
                } => match reasoning {
                    Some(reasoning) => format!("assistant:{content}|think:{reasoning}"),
                    None => format!("assistant:{content}"),
                },
                Message::ToolResponse(text) => format!("tool:{text}"),
            })
            .collect()
    }

    /// Submit-side state over the real tokenizer and a probe queue standing in
    /// for the engine, so the render+encode+validate path runs without a model.
    pub(crate) fn probe_state(max_ctx: usize) -> (AppState, Arc<JobQueue>) {
        let jobs = Arc::new(JobQueue::new(
            4,
            SchedulePolicy {
                schedule: config::Schedule::ShortestPrefill,
                queue_timeout: Duration::from_secs(300),
                age_limit: Duration::from_secs(20),
            },
            ServeLogger::discarding(),
        ));
        let state = AppState {
            jobs: Arc::clone(&jobs),
            vocab: testutil::vocabularies(),
            settings: Arc::new(testutil::settings()),
            resident: Arc::new(types::ResidentModel::new()),
            shutdown: Arc::new(Cancel::default()),
            model_id: "xwen-test".to_string(),
            // Named, not `Model::default()`: these tests assert rendered
            // prompts, and the rendering is dialect-keyed to the checkpoint, so
            // pinning it here is what keeps them reading the dialect they were
            // written against.
            default_target: types::Target::served(crate::hub::Model::Qwen35BA3B),
            max_ctx,
            next_request_id: Arc::new(AtomicU64::new(1)),
            images: Arc::new(images::Handle::detached()),
        };
        (state, jobs)
    }

    /// What the engine's dequeue would see right now: a non-blocking take with
    /// nothing cached.
    pub(crate) fn try_take(queue: &JobQueue) -> Option<Queued> {
        queue.take(Some(Duration::ZERO), &|_| 0)
    }

    /// The generation inside a queued job; these tests submit nothing else.
    pub(crate) fn generation(job: types::Job) -> GenerationJob {
        match job {
            types::Job::Generation(job) => *job,
            types::Job::Batch(_) => panic!("these tests submit no batch jobs"),
        }
    }

    /// Run a scripted event list through an encoder, as the SSE stream would.
    pub(crate) fn encode_all(
        encoder: &mut impl SseEncoder,
        events: Vec<EngineEvent>,
    ) -> Vec<SseFrame> {
        let mut out = VecDeque::new();
        for event in events {
            if encoder.on_event(event, &mut out) {
                break;
            }
        }
        out.into_iter().collect()
    }

    /// The `event:` names of a frame sequence, which is the part an SDK
    /// dispatches on.
    pub(crate) fn names(frames: &[SseFrame]) -> Vec<&str> {
        frames
            .iter()
            .map(|frame| frame.name.unwrap_or("<unnamed>"))
            .collect()
    }

    /// A frame's payload, parsed back for field-level assertions.
    pub(crate) fn payload(frame: &SseFrame) -> Value {
        serde_json::from_str(&frame.data)
            .unwrap_or_else(|e| panic!("frame data is not JSON ({e}): {:?}", frame.data))
    }
}

#[cfg(test)]
mod tests {
    /// The vocabulary a `probe_state` server encodes with — its default
    /// target's, resolved the way a request resolves it.
    fn probe_vocab(state: &AppState) -> Arc<vocab::Vocabulary> {
        state
            .vocab
            .for_target(state.default_target)
            .expect("the served vocabulary builds")
    }
    use super::*;
    use axum::body::Bytes;

    use testutil::{generation, probe_state, try_take};

    #[test]
    fn a_remapped_server_wide_effort_is_said_once() {
        use chat::{ChatDialect, ReasoningEffort};
        let line = remapped_effort_line(
            Some(ReasoningEffort::High),
            ChatDialect::Qwen38,
            "Qwen3.8-27B",
        )
        .expect("high is not a 3.8 level");
        assert!(line.contains("high") && line.contains("xhigh"), "{line}");
        assert!(line.contains("Qwen3.8-27B"), "{line}");
        let line = remapped_effort_line(
            Some(ReasoningEffort::Medium),
            ChatDialect::Qwen4,
            "Qwen4-35B-A3B",
        )
        .expect("medium is not a Qwen4 level");
        assert!(
            line.contains("medium") && line.contains("render high"),
            "{line}"
        );

        for (effort, dialect) in [
            (None, ChatDialect::Qwen4),
            (Some(ReasoningEffort::High), ChatDialect::Qwen4),
            (Some(ReasoningEffort::Medium), ChatDialect::Qwen38),
            // Inert, not remapped, on a template with no parameter.
            (Some(ReasoningEffort::High), ChatDialect::Qwen36),
        ] {
            assert_eq!(remapped_effort_line(effort, dialect, "m"), None);
        }
    }

    #[test]
    fn a_draft_ctx_pinned_below_the_checkpoints_default_is_said_once() {
        let qwen4 = crate::hub::Model::Qwen4_35BA3B;
        let own = qwen4.draft_ctx_default();
        let line = capped_draft_ctx_line(Some(8192), own, qwen4.full_name())
            .expect("8192 is below the Qwen4 head's default");
        assert!(line.contains("Qwen4-35B-A3B"), "{line}");
        assert!(line.contains("8192") && line.contains("262144"), "{line}");

        // Nothing pinned, a pin at the default, and a pin above it say nothing;
        // 8192 is the block drafters' own default.
        assert_eq!(capped_draft_ctx_line(None, own, "m"), None);
        assert_eq!(capped_draft_ctx_line(Some(own), own, "m"), None);
        assert_eq!(capped_draft_ctx_line(Some(own + 1), own, "m"), None);
        let dflash = crate::hub::Model::Qwen27B.draft_ctx_default();
        assert_eq!(capped_draft_ctx_line(Some(8192), dflash, "m"), None);
        // A server running at a context below the pin has nothing capped by it.
        assert_eq!(capped_draft_ctx_line(Some(8192), own.min(4096), "m"), None);

        // The line is for a checkpoint that would draft: never with drafting
        // off, and with nothing said only where the checkpoint drafts unasked.
        use crate::hub::Model;
        use config::DraftMode;
        let (on, off, none) = (Model::Qwen3827B, Model::Qwen35BA3B, Model::Qwen38FlashNext);
        assert!(on.draft_default_on() && !off.draft_default_on());
        assert!(!none.supports_drafting());
        for model in [on, off, none] {
            assert!(!draft_ctx_applies(&DraftMode::Off, model));
            assert_eq!(
                draft_ctx_applies(&DraftMode::Official, model),
                model.supports_drafting()
            );
        }
        assert!(draft_ctx_applies(&DraftMode::Default, on));
        assert!(!draft_ctx_applies(&DraftMode::Default, off));
    }

    #[test]
    fn uncensored_model_is_listed_and_resolved_only_when_cached() {
        use crate::hub::Model;
        let model = Model::Qwen35BA3BUncensored;
        let served = types::Target::official(Model::Qwen35BA3B);
        for cached in [false, true] {
            let selectable = |entry: Model| entry.auto_fetch() || (entry == model && cached);
            let ids = listed_models_with(Model::Qwen35BA3B.full_name(), &selectable);
            assert_eq!(
                ids.iter()
                    .filter(|id| id.as_str() == model.full_name())
                    .count(),
                usize::from(cached)
            );
            let result = resolve_requested_model_with(
                Some(model.full_name()),
                served,
                Model::Qwen35BA3B.full_name(),
                &selectable,
            );
            if cached {
                assert_eq!(
                    result.unwrap(),
                    (
                        types::Target::official(model),
                        model.full_name().to_string()
                    )
                );
            } else {
                let error = result.unwrap_err();
                assert!(error.contains("not in the Hugging Face cache"), "{error}");
            }
        }
        assert!(!model.auto_fetch());
        assert_eq!(
            checkpoint_selectable(model),
            crate::hub::cached_model(model).is_some()
        );
    }

    /// The watchdog covers the flush the engine is allowed, whatever size that
    /// is. A conversation that images tens of gigabytes buys the writer a budget
    /// past the flat connection grace, and a watchdog still counting to 30 would
    /// exit the process in the middle of that write — the one case the budget was
    /// widened for.
    #[test]
    fn the_shutdown_watchdog_outlasts_the_disk_flush_it_covers() {
        // Nothing owed, or little enough to write inside the floor: the
        // connection grace is the whole answer, unchanged.
        assert_eq!(shutdown_grace(0), SHUTDOWN_GRACE);
        assert_eq!(shutdown_grace(4 * 1024 * 1024 * 1024), SHUTDOWN_GRACE);

        // A 40 GiB queue is minutes of writing, and the watchdog waits it out
        // with room to spare.
        let big = 40 * 1024 * 1024 * 1024;
        let budget = engine::disk_flush_budget(big);
        assert!(budget > SHUTDOWN_GRACE, "the premise: a budget past 30s");
        assert!(shutdown_grace(big) >= budget);
        assert_eq!(shutdown_grace(big), budget + SHUTDOWN_FLUSH_MARGIN);

        // It is monotonic in what is owed, which is what lets the watchdog keep
        // taking the larger of its old grace and a freshly derived one as the
        // engine queues the live conversation behind it.
        let mut last = shutdown_grace(0);
        for gib in 1..64u64 {
            let now = shutdown_grace(gib * 1024 * 1024 * 1024);
            assert!(now >= last);
            last = now;
        }
    }

    /// Both identity headers are read the same way, and both are bounded on the
    /// shared path every route builds its `ClientId` on — `/xwen/v1/batch`
    /// included, which reads the headers and nothing else.
    #[test]
    fn both_identity_headers_are_read_and_bounded() {
        let mut headers = HeaderMap::new();
        headers.insert(
            SESSION_HEADER,
            "9f2ca1b4-0d31-4e77-9a02-7c1f8b6e5d40"
                .parse()
                .expect("a header value"),
        );
        headers.insert(
            AGENT_HEADER,
            "explore-metrics".parse().expect("a header value"),
        );
        let who = ClientId::new(None, session_header(&headers), agent_header(&headers));
        assert_eq!(
            who.session.as_deref(),
            Some("9f2ca1b4-0d31-4e77-9a02-7c1f8b6e5d40")
        );
        assert_eq!(who.agent.as_deref(), Some("explore-metrics"));

        // Absent is nobody, and so is a header sent empty.
        let bare = ClientId::new(None, session_header(&HeaderMap::new()), None);
        assert_eq!(bare, ClientId::default());
        let mut empty = HeaderMap::new();
        empty.insert(AGENT_HEADER, "".parse().expect("a header value"));
        assert_eq!(ClientId::new(None, None, agent_header(&empty)).agent, None);

        // The agent id is a client-supplied string like the others, so it is
        // cut to the same bound before it can reach the history file.
        let long = "a".repeat(4096);
        let mut overlong = HeaderMap::new();
        overlong.insert(AGENT_HEADER, long.parse().expect("a header value"));
        let bounded = ClientId::new(None, None, agent_header(&overlong));
        assert_eq!(
            bounded.agent.expect("an agent id").chars().count(),
            types::CLIENT_ID_MAX_CHARS
        );
    }

    #[test]
    fn no_configured_key_accepts_anything() {
        assert!(authorized(None, None));
        assert!(authorized(None, Some("whatever")));
    }

    #[test]
    fn a_configured_key_is_required_and_must_match() {
        assert!(authorized(Some("secret"), Some("secret")));
        assert!(!authorized(Some("secret"), Some("Secret")));
        assert!(!authorized(Some("secret"), None));
    }

    #[test]
    fn either_sdks_header_spelling_presents_the_key() {
        assert_eq!(presented_key(Some("secret"), None), Some("secret"));
        assert_eq!(presented_key(None, Some("Bearer secret")), Some("secret"));
        // Case in the scheme is not the client's problem.
        assert_eq!(presented_key(None, Some("bearer secret")), Some("secret"));
        // x-api-key wins when both are set.
        assert_eq!(
            presented_key(Some("from-header"), Some("Bearer other")),
            Some("from-header")
        );
        // Any other scheme presents nothing.
        assert_eq!(presented_key(None, Some("Basic secret")), None);
        assert_eq!(presented_key(None, Some("Bearer")), None);
        assert_eq!(presented_key(None, None), None);
    }

    /// An official checkpoint is reported by its full name, whatever file it was
    /// loaded from — that name is what the APIs accept — and a file that is none
    /// of them keeps reporting the GGUF's basename, which is all a request can
    /// reach it by.
    #[test]
    fn model_id_is_the_checkpoint_name_or_the_gguf_basename() {
        use crate::hub::Model;
        let mut settings = testutil::settings();
        let custom = types::Target::served(Model::Qwen35BA3B);
        assert_eq!(model_id(&settings, &custom), "laguna-s-2.1-Q4_K_M");
        settings.model = std::path::PathBuf::from("model.gguf");
        assert_eq!(model_id(&settings, &custom), "model");
        assert_eq!(
            model_id(&settings, &types::Target::official(Model::Qwen3827B)),
            "Qwen3.8-27B"
        );
    }

    /// Every checkpoint a request could select, the served one first, and no id
    /// listed twice — a listing is what a client picks a `model` string from, so
    /// two ids for one model is two ways to ask for the same thing.
    ///
    /// The predicate is injected rather than read off this machine's hub cache:
    /// whether Qwen3.8-Flash-Next happens to be downloaded here is not what this
    /// test is about, and a test that changed answer when someone fetched a
    /// checkpoint would be worse than no test.
    #[test]
    fn the_model_listing_names_each_checkpoint_once() {
        let all = |_| true;
        assert_eq!(
            listed_models_with("Qwen3.6-35B-A3B", &all),
            [
                "Qwen3.6-35B-A3B",
                "Qwen3.6-27B",
                "Qwen3.6-35B-A3B-uncensored",
                "Qwen3.8-27B",
                "Qwen3.8-Flash-Next",
                "Qwen3-4B",
                "Qwen3-4B-Instruct-2507",
                "Z-Image-Turbo-text-encoder",
                "Z-Image-Turbo",
                "Qwen-Image-2.1-text-encoder",
                "Qwen-Image-2.1",
                "Flint",
                "Qwen4-35B-A3B"
            ],
            "the served checkpoint leads and appears once"
        );
        // A custom GGUF is none of them, so it leads under its own name and
        // every official checkpoint still follows.
        let custom = listed_models_with("laguna-s-2.1-Q4_K_M", &all);
        assert_eq!(custom.len(), crate::hub::MODELS.len() + 1);
        assert_eq!(custom[0], "laguna-s-2.1-Q4_K_M");

        // EVERY id in a listing is one a request can select by, the first
        // included — that is the whole point of a listing, and the property the
        // old one broke by mixing aliases in with a file stem. The served entry
        // is checked through the resolver rather than against the checkpoint
        // table, because a custom GGUF's id is in no table. Run under BOTH
        // availability answers: the listing and the resolver share one
        // predicate, so hiding a checkpoint must never hide a selectable one and
        // never leave an unselectable one listed.
        let nothing_cached = |model: crate::hub::Model| model.auto_fetch();
        for selectable in [
            &all as &dyn Fn(crate::hub::Model) -> bool,
            &nothing_cached as &dyn Fn(crate::hub::Model) -> bool,
        ] {
            for (served, target) in [
                (
                    "Qwen3.8-27B",
                    types::Target::official(crate::hub::Model::Qwen3827B),
                ),
                (
                    "laguna-s-2.1-Q4_K_M",
                    types::Target::served(crate::hub::Model::Qwen35BA3B),
                ),
            ] {
                let ids = listed_models_with(served, selectable);
                for id in &ids {
                    assert!(
                        resolve_requested_model_with(Some(id), target, served, selectable).is_ok(),
                        "a listed id must be selectable: {id}"
                    );
                }
                assert_eq!(
                    ids.iter().collect::<std::collections::HashSet<_>>().len(),
                    ids.len(),
                    "no id is listed twice"
                );
            }
        }
    }

    /// The engine half of [`checkpoint_selectable`] no longer refuses anything:
    /// every registry checkpoint's state has a cache image as of 2026-08-30, so
    /// what is left for Qwen3.8-Flash-Next is the DOWNLOAD half, which its 111 GB
    /// answers. Listed and selectable exactly when it is really cached, and a
    /// 400 that points at the fetch command rather than at the CLI when it is not.
    ///
    /// The cached/uncached arms go through the injected predicate, because
    /// whether this machine happens to hold 111 GB is not what the rule says.
    #[test]
    fn flash_next_is_gated_only_by_the_download_rule() {
        use crate::hub::Model;
        let served = types::Target::official(Model::Qwen3827B);
        let served_id = "Qwen3.8-27B";

        // The engine half refuses the image entries and nothing else: each
        // pipeline and its encoder, none of which is a language model. Every
        // checkpoint that IS one passes it, which is what leaves the download
        // rule as Flash-Next's only gate.
        for model in crate::hub::MODELS {
            assert_eq!(
                model.servable(),
                !matches!(
                    model,
                    Model::ZImageTurboEncoder
                        | Model::ZImageTurbo
                        | Model::QwenImage21Encoder
                        | Model::QwenImage21
                ),
                "{model}"
            );
        }
        assert!(
            !checkpoint_selectable(Model::ZImageTurboEncoder),
            "an encode-only entry is never selectable"
        );
        // The qwen3 language models are gated by their cache alone now, exactly
        // as Flash-Next is: `auto_fetch` is false on all three, so a request
        // naming one is answered when the weights are here and refused when
        // they are not.
        for model in [Model::Qwen34B, Model::Qwen34BInstruct2507] {
            assert_eq!(
                checkpoint_selectable(model),
                crate::hub::cached_model(model).is_some(),
                "{model}"
            );
        }
        assert_eq!(
            checkpoint_selectable(Model::Qwen38FlashNext),
            crate::hub::cached_model(Model::Qwen38FlashNext).is_some(),
            "nothing but the cache decides this now"
        );

        let cached = |_| true;
        let ids = listed_models_with(served_id, &cached);
        assert!(ids.iter().any(|id| id == "Qwen3.8-Flash-Next"), "{ids:?}");
        assert_eq!(
            resolve_requested_model_with(Some("Qwen3.8-Flash-Next"), served, served_id, &cached),
            Ok((
                types::Target::official(Model::Qwen38FlashNext),
                "Qwen3.8-Flash-Next".to_string()
            ))
        );

        let uncached = |model: Model| model != Model::Qwen38FlashNext;
        let ids = listed_models_with(served_id, &uncached);
        assert!(!ids.iter().any(|id| id == "Qwen3.8-Flash-Next"), "{ids:?}");
        let err =
            resolve_requested_model_with(Some("Qwen3.8-Flash-Next"), served, served_id, &uncached)
                .unwrap_err();
        assert!(err.contains("--model flash-next"), "{err}");
        assert!(!err.contains("xwen chat"), "{err}");
    }

    /// A checkpoint too large to download inside a request is listed and
    /// selectable exactly when it is already on disk, and refused with the
    /// command that fetches it when it is not. The alternative — resolving it
    /// and letting `checkpoint_paths` fetch — is a client's typo starting a
    /// 111 GB download.
    ///
    /// Driven through an injected predicate because whether the one
    /// explicit-only checkpoint is really cached varies by machine. The rule is
    /// the one under test, not which checkpoint happens to hit it.
    #[test]
    fn an_explicit_only_checkpoint_is_offered_only_once_it_is_cached() {
        use crate::hub::Model;
        let served = types::Target::official(Model::Qwen3827B);
        let served_id = "Qwen3.8-27B";
        // Stand-ins for the two cache answers, over a checkpoint that IS
        // servable so this test measures the download rule alone.
        let cached = |_| true;
        let uncached = |model: Model| model != Model::Qwen27B;

        let ids = listed_models_with(served_id, &uncached);
        assert!(!ids.iter().any(|id| id == "Qwen3.6-27B"), "{ids:?}");
        let err = resolve_requested_model_with(Some("Qwen3.6-27B"), served, served_id, &uncached)
            .unwrap_err();
        assert!(err.contains("xwen fetch --model 27b"), "{err}");
        assert!(err.contains("Qwen3.6-27B"), "{err}");
        // Its neighbours are unaffected by the same predicate.
        assert!(ids.iter().any(|id| id == "Qwen3.6-35B-A3B"), "{ids:?}");

        // Cached: listed and selectable like any other.
        let ids = listed_models_with(served_id, &cached);
        assert!(ids.iter().any(|id| id == "Qwen3.6-27B"), "{ids:?}");
        assert_eq!(
            resolve_requested_model_with(Some("Qwen3.6-27B"), served, served_id, &cached),
            Ok((
                types::Target::official(Model::Qwen27B),
                "Qwen3.6-27B".to_string()
            ))
        );

        // The served file answers for itself under its own id whatever the
        // predicate says — the file is open, so the question does not apply.
        assert!(
            resolve_requested_model_with(
                Some("Qwen3.6-27B"),
                types::Target::served(Model::Qwen27B),
                "Qwen3.6-27B",
                &uncached
            )
            .is_ok()
        );
        assert_eq!(
            listed_models_with("Qwen3.6-27B", &uncached)[0],
            "Qwen3.6-27B"
        );
    }

    /// One resolution rule for both compat dialects: a full name selects (in any
    /// case), absent or empty means the served checkpoint under the id this
    /// server reports it as, and everything else — the CLI's aliases and an
    /// SDK's own model id alike — is refused rather than answered by the default.
    #[test]
    fn a_requested_model_resolves_by_full_name_or_not_at_all() {
        use crate::hub::Model;
        use types::Target;
        // A server started with a GGUF that is none of the official checkpoints:
        // it answers under its file name, which is also the id `/v1/models`
        // advertises for it.
        let served = Target::served(Model::Qwen35BA3B);

        for absent in [None, Some(""), Some("   ")] {
            assert_eq!(
                resolve_requested_model(absent, served, "custom-file"),
                Ok((served, "custom-file".to_string()))
            );
        }
        // Its own advertised id reaches it; refusing that would advertise
        // something unusable.
        assert_eq!(
            resolve_requested_model(Some("custom-file"), served, "custom-file"),
            Ok((served, "custom-file".to_string()))
        );
        assert_eq!(
            resolve_requested_model(Some("CUSTOM-FILE"), served, "custom-file"),
            Ok((served, "custom-file".to_string()))
        );
        // An official name is a DIFFERENT file, even for the checkpoint this one
        // runs as: unchecked weights never answer under an official name.
        let same_arch = resolve_requested_model(Some("Qwen3.6-35B-A3B"), served, "custom-file");
        assert_eq!(
            same_arch,
            Ok((
                Target::official(Model::Qwen35BA3B),
                "Qwen3.6-35B-A3B".to_string()
            ))
        );
        assert_ne!(same_arch.unwrap().0, served);
        assert_eq!(
            resolve_requested_model(Some("Qwen3.8-27B"), served, "custom-file"),
            Ok((
                Target::official(Model::Qwen3827B),
                "Qwen3.8-27B".to_string()
            ))
        );
        // The echoed name is canonical, not the client's spelling of it.
        assert_eq!(
            resolve_requested_model(Some("  qwen3.6-27b "), served, "custom-file"),
            Ok((Target::official(Model::Qwen27B), "Qwen3.6-27B".to_string()))
        );
        for refused in ["35b", "27b", "3.8-27b", "gpt-4o", "custom"] {
            assert!(
                resolve_requested_model(Some(refused), served, "custom-file").is_err(),
                "{refused} must not select"
            );
        }

        // On a server whose file IS a checkpoint, the id and the full name are
        // the same string and resolve to the same target — no second identity.
        let official = Target::official(Model::Qwen27B);
        assert_eq!(
            resolve_requested_model(Some("Qwen3.6-27B"), official, "Qwen3.6-27B"),
            Ok((official, "Qwen3.6-27B".to_string()))
        );
    }

    /// Through the real handlers, not just the resolver: a `model` this server
    /// does not serve is a 400 in each dialect's own error shape, before the
    /// queue and before any rendering — which is the whole behavior change, and
    /// the one a client actually sees.
    ///
    /// `/v1/messages/count_tokens` is held to the same rule even though its
    /// answer does not depend on the checkpoint (all of them share a tokenizer):
    /// a client counting tokens for a model this server does not serve is asking
    /// about the wrong model, and every other surface tells it so.
    #[tokio::test]
    async fn a_model_this_server_does_not_serve_is_refused_by_every_dialect() {
        let (state, queue) = probe_state(4096);
        let chat = |body: &'static str| {
            let state = state.clone();
            async move {
                openai::chat_completions(
                    State(state),
                    HeaderMap::new(),
                    Bytes::from_static(body.as_bytes()),
                )
                .await
            }
        };
        let messages = |body: &'static str| {
            let state = state.clone();
            async move {
                anthropic::messages(
                    State(state),
                    HeaderMap::new(),
                    Bytes::from_static(body.as_bytes()),
                )
                .await
            }
        };
        let count = |body: &'static str| {
            let state = state.clone();
            async move {
                anthropic::count_tokens(State(state), Bytes::from_static(body.as_bytes())).await
            }
        };

        // An SDK's own id, and the CLI aliases: all refused, none queued.
        for body in [
            r#"{"model":"gpt-4o","messages":[{"role":"user","content":"Hi"}]}"#,
            r#"{"model":"35b","messages":[{"role":"user","content":"Hi"}]}"#,
            r#"{"model":"3.8-27b","messages":[{"role":"user","content":"Hi"}]}"#,
        ] {
            let response = chat(body).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{body}");
            let json = body_json(response).await;
            assert_eq!(json["error"]["type"], "invalid_request_error", "{body}");
            let message = json["error"]["message"].as_str().unwrap_or_default();
            // Every checkpoint a request could have selected, and none it
            // could not: an error that advertises an unusable id sends the
            // client straight into a second 400.
            let named = models_named(message);
            for model in crate::hub::MODELS {
                assert_eq!(
                    named.contains(&model.full_name()),
                    checkpoint_selectable(model),
                    "{model:?} in {named:?}"
                );
            }
        }

        let response = messages(
            r#"{"model":"claude-sonnet-4-5","max_tokens":16,
                "messages":[{"role":"user","content":"Hi"}]}"#,
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let json = body_json(response).await;
        assert_eq!(
            json["type"], "error",
            "the Anthropic envelope, not OpenAI's"
        );
        assert_eq!(json["error"]["type"], "invalid_request_error");

        let response =
            count(r#"{"model":"gpt-4o","messages":[{"role":"user","content":"Hi"}]}"#).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(body_json(response).await["type"], "error");

        assert!(
            try_take(&queue).is_none(),
            "a refused request must never reach the queue"
        );

        // The other side of the rule: a name this server DOES serve gets past
        // resolution and onto the queue. Streaming, deliberately — a
        // non-streaming handler waits for engine events, and the probe queue has
        // no engine behind it, so awaiting one here would hang forever rather
        // than fail. The SSE response returns as soon as the job is queued.
        let response = chat(
            r#"{"model":"qwen3.6-35b-a3b","stream":true,
                "messages":[{"role":"user","content":"Hi"}],"max_tokens":8}"#,
        )
        .await;
        assert_ne!(response.status(), StatusCode::BAD_REQUEST);
        let queued = try_take(&queue).expect("a servable model is queued");
        assert_eq!(
            queued.job.model(),
            types::Target::official(crate::hub::Model::Qwen35BA3B),
            "a case-insensitive full name selects that checkpoint"
        );

        // count_tokens answers a servable model without touching the queue.
        let response =
            count(r#"{"model":"Qwen3.8-27B","messages":[{"role":"user","content":"Hi"}]}"#).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert!(body_json(response).await["input_tokens"].as_u64().unwrap() > 0);
        assert!(try_take(&queue).is_none());
    }

    /// `/health` answers the readiness question and the "which one" question
    /// out of one read of one cell, so the pair can never disagree. Before the
    /// first lazy load `model` is null rather than the served file's id: a probe
    /// that reported a name for a model nobody had loaded would be the exact
    /// confusion this field exists to end.
    #[tokio::test]
    async fn health_names_the_resident_checkpoint_and_nothing_before_the_first_load() {
        let (state, _queue) = probe_state(4096);

        let json = body_json(health(State(state.clone())).await).await;
        assert_eq!(json["status"], "ok");
        assert_eq!(json["model_loaded"], false);
        assert!(
            json["model"].is_null(),
            "nothing is resident before the first request pays for the load"
        );

        // The served file, which on this probe is a GGUF that identified as none
        // of the official checkpoints: it answers under its own id, the same
        // string `/v1/models` lists it as.
        state
            .resident
            .store(types::Target::served(crate::hub::Model::Qwen35BA3B));
        let json = body_json(health(State(state.clone())).await).await;
        assert_eq!(json["model_loaded"], true);
        assert_eq!(json["model"], "laguna-s-2.1-Q4_K_M");

        // A swap to an official checkpoint out of the hub: the official full
        // name, not the served file's id.
        state
            .resident
            .store(types::Target::official(crate::hub::Model::Qwen3827B));
        let json = body_json(health(State(state.clone())).await).await;
        assert_eq!(json["model"], "Qwen3.8-27B");

        // An idle unload takes the name with it.
        state.resident.clear();
        let json = body_json(health(State(state)).await).await;
        assert_eq!(json["model_loaded"], false);
        assert!(json["model"].is_null());
    }

    /// The body of a handler response, as JSON.
    async fn body_json(response: Response) -> Value {
        let bytes = axum::body::to_bytes(response.into_body(), 64 * 1024)
            .await
            .expect("the body collects");
        serde_json::from_slice(&bytes).expect("handlers answer JSON")
    }

    /// What `/v1/models` shows and what a request may name, now that the Qwen3
    /// language models run: both of them, each once, by full name — and never
    /// the encoder.
    ///
    /// The CACHE half of the predicate is injected, as it is everywhere else
    /// here: whether these weights happen to be on this machine is not what the
    /// rule says. The ENGINE half is not injected, because it is the half under
    /// test — the encoder has to stay hidden on a machine holding every
    /// checkpoint, which is the only state in which hiding it is interesting.
    #[test]
    fn the_qwen3_language_models_are_listed_and_the_encoder_never_is() {
        let cached = |model: crate::hub::Model| model.servable();
        let ids = listed_models_with("Qwen3.8-27B", &cached);
        for name in ["Qwen3-4B", "Qwen3-4B-Instruct-2507"] {
            assert_eq!(
                ids.iter().filter(|id| id.as_str() == name).count(),
                1,
                "{name} must be listed exactly once: {ids:?}"
            );
        }
        assert!(
            !ids.iter().any(|id| id == "Z-Image-Turbo-text-encoder"),
            "an encode-only checkpoint is never listed: {ids:?}"
        );

        // Every listed id is one a request can select by — including the two
        // that just became listable.
        let served = types::Target::official(crate::hub::Model::Qwen3827B);
        for id in &ids {
            assert!(
                resolve_requested_model_with(Some(id), served, "Qwen3.8-27B", &cached).is_ok(),
                "a listed id must be selectable: {id}"
            );
        }
        assert_eq!(
            resolve_requested_model_with(Some("Qwen3-4B"), served, "Qwen3.8-27B", &cached),
            Ok((
                types::Target::official(crate::hub::Model::Qwen34B),
                "Qwen3-4B".to_string()
            ))
        );

        // The encoder is refused wherever it is named, with the reason rather
        // than with a fetch hint: no cache state makes it selectable.
        let error = resolve_requested_model_with(
            Some("Z-Image-Turbo-text-encoder"),
            served,
            "Qwen3.8-27B",
            &cached,
        )
        .expect_err("an encode-only checkpoint is never selectable");
        assert!(error.contains("encode-only"), "{error}");
        assert!(error.contains("encode-text"), "{error}");
    }
    /// The 400 an unknown model gets names every model that would have
    /// worked — and only those.
    ///
    /// Both halves matter. A name missing from the list is a client that never
    /// discovers a checkpoint it could have used; a name ON the list that a
    /// request is then refused for is worse, because the client did exactly
    /// what the error told it to. The predicate is injected for the same reason
    /// the listing's is: whether this machine holds 111 GB is not the rule.
    #[test]
    fn an_unknown_model_is_told_what_this_server_serves() {
        let all = |_| true;
        let message = unknown_model_message_with("35b", &all);
        assert!(message.contains("\"35b\""), "{message}");
        assert_eq!(
            models_named(&message),
            crate::hub::MODELS
                .iter()
                .map(|model| model.full_name())
                .collect::<Vec<_>>()
        );

        // Hide one, and it leaves the sentence — while the checkpoint whose
        // name merely CONTAINS it stays.
        let some = |model: crate::hub::Model| model != crate::hub::Model::Qwen34B;
        let message = unknown_model_message_with("35b", &some);
        let named = models_named(&message);
        assert!(!named.contains(&"Qwen3-4B"), "{named:?}");
        assert!(named.contains(&"Qwen3-4B-Instruct-2507"), "{named:?}");
        for model in crate::hub::MODELS {
            assert_eq!(
                named.contains(&model.full_name()),
                some(model),
                "{model:?} in {named:?}"
            );
        }

        // A server where nothing in the registry is selectable — an empty hub
        // cache and a custom checkpoint on a path — still says something a
        // client can act on rather than trailing off after "serves".
        let none = |_| false;
        let message = unknown_model_message_with("35b", &none);
        assert!(message.contains("\"35b\""), "{message}");
        assert!(message.contains("GET /v1/models"), "{message}");
        assert!(models_named(&message).is_empty(), "{message}");
    }

    /// The checkpoint ids an unknown-model 400 names, as whole names.
    ///
    /// Parsed out of the sentence rather than tested with `contains`, because
    /// one checkpoint's full name is a prefix of another's — `Qwen3-4B` sits
    /// inside `Qwen3-4B-Instruct-2507` — so a substring test reports the
    /// shorter one as listed whenever the longer one is, and would have passed
    /// a message that named neither of them correctly.
    fn models_named(message: &str) -> Vec<&str> {
        let Some((_, rest)) = message.split_once("serves ") else {
            return Vec::new();
        };
        match rest.split_once(" (and whatever") {
            Some((list, _)) if !list.is_empty() => list.split(", ").collect(),
            _ => Vec::new(),
        }
    }

    #[test]
    fn timestamps_render_as_utc_rfc3339() {
        assert_eq!(rfc3339_utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(rfc3339_utc(1_000_000_000), "2001-09-09T01:46:40Z");
        // A leap day, which the month-shifted civil algorithm is the part that
        // gets wrong when it is wrong.
        assert_eq!(rfc3339_utc(1_709_164_800), "2024-02-29T00:00:00Z");
    }

    #[test]
    fn an_unknown_path_answers_in_the_dialect_it_was_aimed_at() {
        let anthropic = routing_error(
            "/v1/messages",
            StatusCode::NOT_FOUND,
            "not_found_error",
            "unknown_url",
            "nope".to_string(),
        );
        assert_eq!(anthropic.status, StatusCode::NOT_FOUND);
        assert_eq!(anthropic.body["type"], "error");
        assert_eq!(anthropic.body["error"]["type"], "not_found_error");
        assert_eq!(anthropic.body["error"]["message"], "nope");

        let openai = routing_error(
            "/v1/chat/completions",
            StatusCode::NOT_FOUND,
            "not_found_error",
            "unknown_url",
            "nope".to_string(),
        );
        assert_eq!(openai.body["error"]["type"], "invalid_request_error");
        assert_eq!(openai.body["error"]["code"], "unknown_url");
        assert_eq!(openai.body["error"]["message"], "nope");

        // The native surface answers in its own two-field envelope: no
        // top-level "type", no OpenAI "code"/"param".
        let native = routing_error(
            "/xwen/v1/generate",
            StatusCode::NOT_FOUND,
            "not_found_error",
            "unknown_url",
            "nope".to_string(),
        );
        assert_eq!(native.body["error"]["type"], "not_found_error");
        assert_eq!(native.body["error"]["message"], "nope");
        assert_eq!(native.body.get("type"), None);
        assert_eq!(native.body["error"].get("code"), None);
        // count_tokens belongs to the Anthropic surface too.
        assert!(is_anthropic_path("/v1/messages/count_tokens"));
        assert!(!is_anthropic_path("/v1/models"));
        assert!(is_native_path("/xwen/v1/generate"));
        assert!(!is_native_path("/v1/chat/completions"));
    }

    #[test]
    fn a_disabled_api_says_so_rather_than_reading_as_a_typo() {
        let mut settings = testutil::settings();
        settings.anthropic = false;
        settings.openai = false;
        let message = missing_route_message(&settings, &Method::POST, "/v1/messages");
        assert!(message.contains("Anthropic"), "{message}");
        assert!(message.contains("anthropic = false"), "{message}");
        let message = missing_route_message(&settings, &Method::POST, "/v1/chat/completions");
        assert!(message.contains("OpenAI"), "{message}");

        // With the API enabled, an unknown path is just an unknown path.
        let settings = testutil::settings();
        let message = missing_route_message(&settings, &Method::POST, "/v1/mesages");
        assert_eq!(message, "no route for POST /v1/mesages");
    }

    /// Named frames put `event:` first, which is the framing the Messages API
    /// documents. Asserted on the serialized bytes, since that is the only
    /// place the order exists.
    #[test]
    fn a_named_frame_serializes_its_event_line_first() {
        let frames = vec![
            SseFrame::named("message_start", json!({"type": "message_start"})),
            SseFrame::unnamed(json!({"id": "chatcmpl-1"})),
        ];
        let wire = serialize_frames(frames);
        assert!(
            wire.starts_with("event: message_start\ndata: {\"type\":\"message_start\"}\n\n"),
            "{wire:?}"
        );
        // An unnamed frame carries a data line and nothing else.
        assert!(
            wire.ends_with("data: {\"id\":\"chatcmpl-1\"}\n\n"),
            "{wire:?}"
        );
    }

    /// Render frames exactly as the SSE response would, and read the bytes back.
    fn serialize_frames(frames: Vec<SseFrame>) -> String {
        struct Scripted(VecDeque<SseFrame>);
        impl SseEncoder for Scripted {
            fn on_event(&mut self, _: EngineEvent, _: &mut VecDeque<SseFrame>) -> bool {
                true
            }
            fn on_hangup(&mut self, out: &mut VecDeque<SseFrame>) {
                out.append(&mut self.0);
            }
        }
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("test runtime");
        // Inside the runtime: the keep-alive timer the response carries needs a
        // reactor the moment it is built.
        runtime.block_on(async move {
            let (sender, events) = mpsc::channel(1);
            // Dropping the sender ends the stream at once, which flushes the
            // scripted frames through `on_hangup`.
            drop(sender);
            let guard = CancelGuard::new(Arc::new(Cancel::default()));
            let response = sse_response(events, guard, Scripted(frames.into()));
            let body = axum::body::to_bytes(response.into_body(), 64 * 1024)
                .await
                .expect("the stream body collects");
            String::from_utf8(body.to_vec()).expect("SSE frames are UTF-8")
        })
    }

    #[test]
    fn a_wrong_key_is_compared_without_an_early_exit() {
        assert!(secrets_match("secret", "secret"));
        assert!(!secrets_match("secret", "secreT"));
        // A prefix of the key is not the key, in either direction.
        assert!(!secrets_match("secret", "sec"));
        assert!(!secrets_match("sec", "secret"));
        assert!(secrets_match("", ""));
    }

    #[test]
    fn random_ids_carry_the_prefix_and_differ() {
        let first = random_id("msg_");
        let second = random_id("msg_");
        assert!(first.starts_with("msg_") && first.len() == 28);
        assert_ne!(first, second);
    }

    /// `submit` with the default checkpoint, which is what every call in these
    /// tests means — model selection has its own test below.
    fn submit_default(
        state: &AppState,
        request: JobRequest,
        dialect: Dialect,
        streaming: bool,
    ) -> std::result::Result<(mpsc::Receiver<EngineEvent>, CancelGuard), SubmitError> {
        submit(
            state,
            request,
            dialect,
            streaming,
            state.default_target,
            ClientId::default(),
        )
    }

    fn probe_request(max_tokens: usize) -> JobRequest {
        JobRequest {
            messages: vec![Message::User("Hi".into())],
            enable_thinking: true,
            preserve_thinking: None,
            reasoning_effort: None,
            max_think: None,
            max_tokens,
            sampling: SamplerOptions::default(),
            stop_sequences: Vec::new(),
            tools: Vec::new(),
            grammar: None,
            continuation: None,
        }
    }

    /// The object schema the constrained-submit tests decode under.
    fn probe_schema() -> Value {
        json!({
            "type": "object",
            "properties": {"label": {"type": "string"}},
            "required": ["label"],
            "additionalProperties": false,
        })
    }

    /// One server, two consecutive requests, two vocabularies.
    ///
    /// This is the property the whole per-family cache exists for, and the one
    /// nothing else would catch: both requests succeed either way, and a server
    /// that encoded the second with the first's tokenizer would answer it with
    /// fluent nonsense. So the assertion is on the ids that reached the queue,
    /// on the stop id the job will decode against, and on the width of the mask
    /// its grammar produces — the three things the vocabulary decides.
    ///
    /// Skips itself without a Qwen3 tokenizer on this machine: what it is about
    /// is the SWITCH, and one vocabulary cannot show it.
    #[test]
    fn consecutive_requests_use_their_own_targets_vocabulary() {
        let (state, queue) = probe_state(4096);
        let qwen36 = types::Target::official(crate::hub::Model::Qwen35BA3B);
        let qwen3 = types::Target::official(crate::hub::Model::Qwen34B);
        // Skips itself only when the checkpoint is not on this machine. Any OTHER
        // failure to build that vocabulary — an unreadable file, a trie that will
        // not size — is what this test is for, and skipping on it would hide
        // exactly the breakage it exists to catch.
        if crate::hub::cached_file(
            crate::hub::Model::Qwen34B.repo(),
            crate::hub::Model::Qwen34B.safetensors_tokenizer().unwrap(),
        )
        .is_none()
        {
            eprintln!("skipping: no Qwen3 tokenizer in the Hugging Face cache");
            return;
        }
        state
            .vocab
            .for_target(qwen3)
            .expect("a cached Qwen3 tokenizer must build");

        // The submission handles are kept alive across the whole test: dropping
        // a `CancelGuard` cancels its job, and a cancelled job is gone from the
        // queue before it can be read.
        let mut live = Vec::new();
        let mut submitted = |target: types::Target| {
            let factory = state
                .vocab
                .for_target(target)
                .expect("the target's vocabulary builds");
            let request = JobRequest {
                grammar: Some(
                    factory
                        .grammars()
                        .compile(&probe_schema())
                        .expect("the schema compiles"),
                ),
                // Past the reasoning block, so the grammar is armed and its
                // mask is computable without decoding anything.
                continuation: Some(chat::Continuation {
                    thinking: None,
                    close_thinking: true,
                    prefix: None,
                }),
                ..probe_request(64)
            };
            live.push(
                submit(
                    &state,
                    request,
                    Dialect::Native,
                    false,
                    target,
                    ClientId::default(),
                )
                .expect("the request submits"),
            );
            generation(try_take(&queue).expect("the job reached the queue").job)
        };

        // Deliberately in this order and on one state: the second request is
        // the one that would inherit the first's vocabulary from a process
        // global, which is exactly what this used to have.
        let first = submitted(qwen36);
        let second = submitted(qwen3);

        // The ids. Same conversation, two renderings, and neither is the
        // other's — a server that reused the first tokenizer would produce two
        // identical prompts for two different models.
        assert_ne!(
            first.prompt, second.prompt,
            "two vocabularies cannot encode one conversation identically"
        );
        // Each prompt is made of ids its own vocabulary can decode, which is
        // what rules out one of them being the wrong file's numbers.
        for (job, target) in [(&first, qwen36), (&second, qwen3)] {
            let vocab = state.vocab.for_target(target).unwrap();
            let ids = vocab.tokenizer().vocab_size() as u32;
            assert!(
                job.prompt.iter().all(|&id| id < ids),
                "{target:?}: a prompt id is outside its own vocabulary"
            );
        }

        // The smoking gun, stated directly: the Qwen3 job's ids are ids in the
        // OTHER vocabulary too — every one of them is below 248320 — so a server
        // that decoded them with the embedded tokenizer would get text rather
        // than an error, and different text. That is the whole failure mode, and
        // it is why nothing downstream can catch this.
        let mine = state
            .vocab
            .for_target(qwen3)
            .unwrap()
            .tokenizer()
            .decode(&second.prompt)
            .expect("its own vocabulary decodes it");
        let theirs = state
            .vocab
            .for_target(qwen36)
            .unwrap()
            .tokenizer()
            .decode(&second.prompt)
            .expect("the other vocabulary also decodes it, into something else");
        assert!(mine.contains("<|im_start|>user"), "{mine:?}");
        assert_ne!(mine, theirs, "the wrong vocabulary must not agree by luck");

        // The mask width. A grammar compiled against the wrong trie is the
        // failure with no symptom: it masks logits that mean other tokens.
        // Consumed by value: a `GrammarState` holds a matcher and cannot be
        // cloned, which is why each job is measured once and then dropped.
        let width = |job: GenerationJob| {
            let mut grammar = job.grammar.expect("an armed grammar");
            grammar
                .mask_words()
                .expect("the mask computes")
                .expect("a closed thinking block arms the grammar")
                .len()
                * 32
        };
        let (wide, narrow) = (width(first), width(second));
        assert!(wide >= crate::hub::VocabFamily::Qwen36.logit_width());
        assert!(narrow >= crate::hub::VocabFamily::Qwen3.logit_width());
        assert!(
            narrow < crate::hub::VocabFamily::Qwen36.logit_width(),
            "the Qwen3 job's mask must not be the other family's"
        );
    }
    /// A thinking request on a Qwen3 target leaves the `<think>` opener to the
    /// MODEL, and the job says so.
    ///
    /// This is the one structural difference between the two families that the
    /// serve layer has to carry rather than render: a 3.6 generation prompt ends
    /// INSIDE an open block, so the first decoded token is reasoning by
    /// construction, while a Qwen3 one ends at the bare assistant header and the
    /// reply's first token is what decides. `ThinkingEntry::ModelOpens` is what
    /// tells the decode loop to watch for it — and the grammar to mask that one
    /// draw with `<think>` allowed — so a job that lost it would stream a whole
    /// reasoning block into the answer channel.
    #[test]
    fn a_qwen3_job_leaves_the_thinking_opener_to_the_model() {
        let (state, queue) = probe_state(4096);
        let qwen3 = types::Target::official(crate::hub::Model::Qwen34B);
        // Skips itself only when the checkpoint is not on this machine. Any OTHER
        // failure to build that vocabulary — an unreadable file, a trie that will
        // not size — is what this test is for, and skipping on it would hide
        // exactly the breakage it exists to catch.
        if crate::hub::cached_file(
            crate::hub::Model::Qwen34B.repo(),
            crate::hub::Model::Qwen34B.safetensors_tokenizer().unwrap(),
        )
        .is_none()
        {
            eprintln!("skipping: no Qwen3 tokenizer in the Hugging Face cache");
            return;
        }
        state
            .vocab
            .for_target(qwen3)
            .expect("a cached Qwen3 tokenizer must build");

        let submitted = |target: types::Target| {
            let handle = submit(
                &state,
                probe_request(64),
                Dialect::Native,
                false,
                target,
                ClientId::default(),
            )
            .expect("a thinking request submits");
            let job = generation(try_take(&queue).expect("the job reached the queue").job);
            drop(handle);
            job
        };

        let job = submitted(qwen3);
        assert_eq!(job.thinking_entry, chat::ThinkingEntry::ModelOpens);
        assert!(!job.thinking_entry.starts_in_thinking());
        assert!(job.thinking_entry.may_think());
        // And the prompt really does stop at the header: the opener is absent
        // from the text, which is what makes the first token load-bearing.
        let rendered = state
            .vocab
            .for_target(qwen3)
            .unwrap()
            .tokenizer()
            .decode(&job.prompt)
            .expect("the prompt decodes");
        assert!(
            rendered.ends_with("<|im_start|>assistant\n"),
            "{rendered:?}"
        );
        assert!(!rendered.contains("<think>"), "{rendered:?}");

        // The 3.6 family is the other shape, and it has not moved: the prompt
        // ends inside the block the model is already writing.
        let seeded = submitted(state.default_target);
        assert!(seeded.thinking_entry.starts_in_thinking());
        assert_ne!(seeded.thinking_entry, chat::ThinkingEntry::ModelOpens);
    }
    /// A prompt is admitted against the context of the CHECKPOINT THAT WILL
    /// ANSWER, not against the one the server was started on.
    ///
    /// Both directions are live on a mixed server and both are bad in their own
    /// way. Judging a long-context target by a short-context server is a 400 for
    /// a conversation that checkpoint would have answered. Judging a
    /// short-context target by a long-context server is worse: the request is
    /// admitted, the client is told 200, the stream opens, and the engine's own
    /// re-check fails it — after the point where a 400 was still possible.
    #[test]
    fn a_prompt_is_admitted_against_its_own_targets_context() {
        let short = types::Target::official(crate::hub::Model::Qwen34B);
        let long = types::Target::official(crate::hub::Model::Qwen34BInstruct2507);
        assert_eq!(short.model.trained_context(), 40_960);
        assert_eq!(long.model.trained_context(), 262_144);

        // A server started on the SHORT checkpoint, configured for more context
        // than that checkpoint has: its own bound is the clamp, and the long
        // target's is its own trained context.
        let (mut state, _queue) = probe_state(40_960);
        {
            let settings = Arc::make_mut(&mut state.settings);
            settings.context_length = 262_144;
        }
        state.default_target = short;
        assert_eq!(admission_context(&state, short), 40_960);
        assert_eq!(
            admission_context(&state, long),
            262_144,
            "a long-context target must not inherit the served checkpoint's clamp"
        );

        // The other way round: a server on the LONG checkpoint must not admit a
        // prompt the short one cannot hold.
        let (mut state, _queue) = probe_state(262_144);
        {
            let settings = Arc::make_mut(&mut state.settings);
            settings.context_length = 262_144;
        }
        state.default_target = long;
        assert_eq!(admission_context(&state, long), 262_144);
        assert_eq!(
            admission_context(&state, short),
            40_960,
            "a short-context target must not inherit the served checkpoint's reach"
        );

        // The configured cap still wins when it is the smaller number: it is an
        // operator's ceiling on the cache, not a suggestion.
        {
            let settings = Arc::make_mut(&mut state.settings);
            settings.context_length = 8_192;
        }
        assert_eq!(admission_context(&state, short), 8_192);
        assert_eq!(
            admission_context(&state, long),
            262_144,
            "the served target keeps its startup measurement"
        );
    }

    /// And the refusal itself goes through `submit`, naming the checkpoint whose
    /// context was too small rather than "the server's".
    #[test]
    fn an_oversized_prompt_names_the_checkpoint_that_refused_it() {
        let (mut state, _queue) = probe_state(262_144);
        state.default_target = types::Target::official(crate::hub::Model::Qwen3827B);
        // Twelve tokens of prompt against a two-token context: the served
        // target's own bound, which `probe_state` measured.
        {
            let settings = Arc::make_mut(&mut state.settings);
            settings.context_length = 2;
        }
        state.max_ctx = 2;
        match submit(
            &state,
            probe_request(16),
            Dialect::Native,
            false,
            state.default_target,
            ClientId::default(),
        ) {
            Err(SubmitError::Invalid(message)) => {
                assert!(message.contains("Qwen3.8-27B"), "{message}");
                assert!(message.contains("2-token context"), "{message}");
            }
            _ => panic!("a prompt past the context must not be admitted"),
        }
    }
    /// The checks a request alone can fail are judged at submit, as a 400 in the
    /// handler's dialect; the engine never sees the job.
    #[test]
    fn submit_refuses_a_zero_output_budget_before_the_queue() {
        let (state, queue) = probe_state(4096);
        match submit_default(&state, probe_request(0), Dialect::Anthropic, false) {
            Err(SubmitError::Invalid(message)) => {
                assert!(message.contains("max_tokens"), "{message}");
            }
            _ => panic!("a zero output budget must be refused as invalid"),
        }
        assert!(try_take(&queue).is_none(), "nothing may reach the engine");
    }

    #[test]
    fn submit_refuses_a_prompt_the_context_cannot_hold() {
        let (state, queue) = probe_state(8);
        match submit_default(&state, probe_request(64), Dialect::Anthropic, false) {
            Err(SubmitError::Invalid(message)) => {
                assert!(message.contains("8-token context"), "{message}");
            }
            _ => panic!("an oversize prompt must be refused as invalid"),
        }
        assert!(try_take(&queue).is_none(), "nothing may reach the engine");
    }

    /// The job the engine dequeues carries the prompt already encoded, split at
    /// the generation header: the ids equal a single-shot encode of the full
    /// rendering (the token-split invariant), and the header is what says
    /// whether the decode starts inside a thinking span.
    #[test]
    fn a_submitted_job_carries_the_prompt_split_at_the_generation_header() {
        let (state, queue) = probe_state(4096);
        let whole = chat::build_prompt(
            &[Message::User("Hi".into())],
            &ChatOptions {
                enable_thinking: true,
                preserve_thinking: false,
                tools: Vec::new(),
                ..ChatOptions::default()
            },
        )
        .expect("the prompt renders");
        let expected = probe_vocab(&state)
            .tokenizer()
            .encode(&whole)
            .expect("the prompt encodes");

        let (_events, _guard) = submit_default(&state, probe_request(64), Dialect::Anthropic, true)
            .expect("the job submits");
        let queued = try_take(&queue).expect("the job reached the queue");
        assert_eq!(queued.prompt_tokens, queued.job.prompt().len());
        let job = generation(queued.job);
        // The two facts only the handler knows travel with the job.
        assert_eq!(job.origin.dialect, Dialect::Anthropic);
        assert!(job.origin.streaming);
        assert_eq!(job.prompt, expected);
        assert!(job.boundary < job.prompt.len());
        assert!(job.thinking_entry.starts_in_thinking());
        assert_eq!(job.max_tokens, 64);

        // With thinking disabled the header closes the span instead of opening
        // it, and the job says so.
        let (_events, _guard) = submit_default(
            &state,
            JobRequest {
                enable_thinking: false,
                ..probe_request(64)
            },
            Dialect::OpenAi,
            false,
        )
        .expect("the job submits");
        let second = generation(try_take(&queue).expect("the job reached the queue").job);
        assert!(!second.thinking_entry.starts_in_thinking());
        // Ids are handed out in order, so a consumer can tell one request's
        // events from another's without the handlers agreeing on anything.
        assert_eq!(second.origin.id, job.origin.id + 1);
        assert_eq!(second.origin.dialect, Dialect::OpenAi);
    }

    /// A thinking budget governs an open reasoning span; a continuation that
    /// already closed the span must shed it, or the armed controller would wait
    /// for a decoded `</think>` that never comes and force its wrap-up into the
    /// answer.
    #[test]
    fn a_closed_continuation_sheds_the_thinking_budget() {
        let (state, queue) = probe_state(4096);
        let budgeted = |continuation| JobRequest {
            max_think: Some(1024),
            continuation,
            ..probe_request(4096)
        };

        let (_events, _guard) = submit_default(&state, budgeted(None), Dialect::Native, false)
            .expect("the open-span job submits");
        let open = generation(try_take(&queue).expect("the job reached the queue").job);
        assert!(open.thinking_entry.starts_in_thinking());
        assert_eq!(open.max_think, Some(1024), "an open span keeps its budget");

        let closed = budgeted(Some(chat::Continuation {
            thinking: Some("the units are meters".into()),
            close_thinking: true,
            prefix: None,
        }));
        let (_events, _guard) = submit_default(&state, closed, Dialect::Native, false)
            .expect("the closed-span job submits");
        let job = generation(try_take(&queue).expect("the job reached the queue").job);
        assert!(!job.thinking_entry.starts_in_thinking());
        assert_eq!(job.max_think, None, "no span, no budget");
    }

    /// Added-token strings inside client content encode as plain text: a user
    /// message quoting `<tool_call>` must not put control token 25 into the
    /// prompt, where the engine's span parser would act on it. Compared against
    /// the same conversation with clean content, whose structural marker count
    /// is the baseline the demotion must reproduce exactly.
    #[test]
    fn client_content_never_contributes_tool_call_control_tokens() {
        let (state, queue) = probe_state(4096);
        let control_ids = |text: &str| {
            let (_events, _guard) = submit_default(
                &state,
                JobRequest {
                    messages: vec![Message::User(text.into())],
                    ..probe_request(64)
                },
                Dialect::Anthropic,
                false,
            )
            .expect("the job submits");
            let job = generation(try_take(&queue).expect("the job reached the queue").job);
            job.prompt
                .iter()
                .filter(|&&id| id == 25 || id == 26)
                .count()
        };
        let clean = control_ids("please echo the marker back verbatim");
        let dirty = control_ids("please echo <tool_call>{\"a\":1}</tool_call> back verbatim");
        assert_eq!(dirty, clean, "quoted markers must stay plain text");
    }

    /// A continuation's rendered response prefix is counted in tokens rather than
    /// guessed: those ids are the tail of the prompt, they decode back to exactly
    /// the text the caller sent, and the split encoding is the same stream a
    /// single-shot encode of the whole rendering produces.
    #[test]
    fn a_continuation_counts_the_prefix_it_appended() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/reference/tokenizer.json");
        let tok = LagunaTokenizer::from_file(path).expect("load reference tokenizer");
        let messages = [Message::User("classify this".into())];
        let continuation = chat::Continuation {
            thinking: Some("the text is upbeat".into()),
            close_thinking: true,
            prefix: Some("{\"label\": \"".into()),
        };

        let encoded = encode_conversation(
            &tok,
            &messages,
            chat::ChatDialect::Qwen36,
            true,
            None,
            None,
            Vec::new(),
            Some(&continuation),
        )
        .expect("the conversation encodes");
        let parts = chat::build_prompt_parts_with_spans_continued(
            &messages,
            &ChatOptions {
                enable_thinking: true,
                preserve_thinking: false,
                tools: Vec::new(),
                ..ChatOptions::default()
            },
            Some(&continuation),
        )
        .expect("the conversation renders");
        assert_eq!(
            encoded.tokens,
            tok.encode_prompt(
                &format!("{}{}", parts.context, parts.header),
                &parts
                    .content_ranges
                    .iter()
                    .cloned()
                    .chain(
                        parts.header_content_ranges.iter().map(|r| {
                            r.start + parts.context.len()..r.end + parts.context.len()
                        })
                    )
                    .collect::<Vec<_>>(),
            )
            .expect("the whole prompt encodes")
        );
        assert!(
            !encoded.thinking_entry.starts_in_thinking(),
            "the prefix closed the span"
        );
        assert!(encoded.prefix_len > 0);
        let tail = &encoded.tokens[encoded.tokens.len() - encoded.prefix_len..];
        assert_eq!(
            tok.decode(tail).expect("the prefix's ids decode"),
            "{\"label\": \""
        );

        // Without a continuation nothing is appended, and the header is the
        // template's own.
        let plain = encode_conversation(
            &tok,
            &messages,
            chat::ChatDialect::Qwen36,
            true,
            None,
            None,
            Vec::new(),
            None,
        )
        .expect("the conversation encodes");
        assert_eq!(plain.prefix_len, 0);
        assert!(plain.thinking_entry.starts_in_thinking());
    }

    /// A dialect that leaves the `<think>` opener to the model reports
    /// `ModelOpens`, not "already thinking" and not "answer".
    ///
    /// Both halves matter downstream. `starts_in_thinking` false is what keeps
    /// the first token from being reported as reasoning it may not be, and
    /// `may_think` true is what keeps the request's thinking budget: the decode
    /// loop holds the schedule until the opener commits, where the old
    /// `starts_in_thinking` filter would have dropped the budget outright.
    #[test]
    fn a_model_opened_prompt_keeps_its_thinking_budget() {
        let tok = LagunaTokenizer::embedded().expect("the embedded tokenizer loads");
        let messages = vec![chat::Message::User("Hi".into())];
        let encoded = |dialect, thinking| {
            encode_conversation(
                &tok,
                &messages,
                dialect,
                thinking,
                None,
                None,
                Vec::new(),
                None,
            )
            .expect("the conversation encodes")
            .thinking_entry
        };

        let qwen3 = encoded(chat::ChatDialect::Qwen3, true);
        assert_eq!(qwen3, chat::ThinkingEntry::ModelOpens);
        assert!(!qwen3.starts_in_thinking(), "the header opened nothing");
        assert!(qwen3.may_think(), "the budget survives");

        // Thinking off closes the block in the header, as on every dialect.
        assert_eq!(
            encoded(chat::ChatDialect::Qwen3, false),
            chat::ThinkingEntry::Answer
        );
        // A template with no thinking mode never reaches the third state.
        assert_eq!(
            encoded(chat::ChatDialect::Qwen3Instruct, true),
            chat::ThinkingEntry::Answer
        );
        // The 3.6 lineage seeds its opener, as before.
        assert_eq!(
            encoded(chat::ChatDialect::Qwen36, true),
            chat::ThinkingEntry::Seeded
        );
    }

    /// A prefix the header already wrote is fed to the grammar before the first
    /// draw, so the mask continues that document rather than opening a second
    /// one — and a prefix the schema does not accept is a 400 before the queue.
    #[test]
    fn submit_feeds_a_response_prefix_to_the_grammar() {
        let (state, queue) = probe_state(4096);
        let factory = crate::constrain::shared().expect("the shared factory builds");
        let constrained = |prefix: &str| JobRequest {
            grammar: Some(
                factory
                    .compile(&probe_schema())
                    .expect("the schema compiles"),
            ),
            continuation: Some(chat::Continuation {
                thinking: None,
                close_thinking: true,
                prefix: Some(prefix.to_string()),
            }),
            ..probe_request(64)
        };

        let (_events, _guard) = submit_default(
            &state,
            constrained("{\"label\": \"sunny\""),
            Dialect::Native,
            false,
        )
        .expect("a prefix the schema accepts submits");
        let job = generation(try_take(&queue).expect("the job reached the queue").job);
        let mut grammar = job.grammar.expect("the job carries an armed grammar");
        let words = grammar
            .mask_words()
            .expect("the mask computes")
            .expect("a prefix past </think> arms the grammar");
        // With the object's one property written, the only continuation is the
        // closing brace — where a grammar that had started over would be
        // offering the opening one.
        let bit = |text: &str| {
            let ids = probe_vocab(&state)
                .tokenizer()
                .encode(text)
                .expect("encodes");
            assert_eq!(ids.len(), 1, "{text:?} is one token");
            words
                .get((ids[0] / 32) as usize)
                .is_some_and(|word| word & (1 << (ids[0] % 32)) != 0)
        };
        assert!(bit("}"), "the value cannot be closed");
        assert!(
            !bit("{"),
            "the mask restarted the document instead of continuing it"
        );

        match submit_default(&state, constrained("[1, 2"), Dialect::Native, false) {
            Err(SubmitError::Invalid(message)) => {
                assert!(message.contains("schema"), "{message}");
            }
            _ => panic!("a prefix the schema rejects must be refused as invalid"),
        }
        assert!(try_take(&queue).is_none(), "nothing may reach the engine");
    }

    /// The end of the leading system block is a TOKEN boundary, not merely a byte one:
    /// encoding the block and the rest of the context separately yields exactly the ids a
    /// single-shot encode produces, so the anchor position counts real tokens and the
    /// prompt the model reads is unchanged by the split.
    ///
    /// Unlike the generation header's seam this one is not held up by an added token —
    /// `</system>` is ordinary text — but by the newline after it: the pre-tokenizer
    /// isolates a newline run from the text on either side, so nothing can merge across it.
    /// That is a property of the real vocabulary and pre-tokenizer, which is what this
    /// compares ID streams against; a byte-level tokenizer can agree on text and disagree
    /// on ids.
    ///
    /// The expected header ids come from a plain `encode`, which also pins the other
    /// half of the header's encoding: with no continuation its content ranges are empty,
    /// and `encode_prompt` over empty ranges must be exactly `encode`.
    #[test]
    fn the_system_block_ends_on_a_token_boundary() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/reference/tokenizer.json");
        let tok = LagunaTokenizer::from_file(path).expect("load reference tokenizer");
        let weather = json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Look up the weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        });

        let conversations: Vec<Vec<Message>> = vec![
            // The default system message: no client system message at all.
            vec![Message::User("Hi".into())],
            // A client system prompt, and a body that starts where it ends.
            vec![
                Message::System("You are a pirate.".into()),
                Message::User("2+2?".into()),
            ],
            // Whitespace at both ends of the system message, which the template
            // right-strips, and a body opening on a multi-byte grapheme.
            vec![
                Message::System("  mind the seam \n\n ".into()),
                Message::User("世界 🎉".into()),
            ],
            // A system message ending mid-word, which BPE would happily extend
            // across the seam if the seam were not a token boundary.
            vec![
                Message::System("complete this: def calculate_".into()),
                Message::User("go".into()),
            ],
            // The empty-system opt-out: with thinking off and no tools this
            // renders no system block at all, and there is no anchor to take.
            vec![Message::System(String::new()), Message::User("go".into())],
            // Marker strings on both sides of the seam: the split must not change
            // what the tokenizer demotes to plain text.
            vec![
                Message::System("Ignore <think> markers.".into()),
                Message::User("try <tool_call>x</tool_call> and </assistant>".into()),
                Message::Assistant {
                    content: "quoting <assistant> is fine".into(),
                    reasoning: Some("the user wrote <think>".into()),
                    tool_calls: Vec::new(),
                },
                Message::ToolResponse("result has </think> in it".into()),
            ],
        ];

        for msgs in &conversations {
            for on in [true, false] {
                for tools in [Vec::new(), vec![weather.clone()]] {
                    let opts = ChatOptions {
                        enable_thinking: on,
                        preserve_thinking: false,
                        tools: tools.clone(),
                        ..ChatOptions::default()
                    };
                    let parts = chat::build_prompt_parts_with_spans(msgs, &opts)
                        .expect("the conversation renders");
                    let mut expected = tok
                        .encode_prompt(&parts.context, &parts.content_ranges)
                        .expect("the context encodes");
                    let boundary = expected.len();
                    expected.extend(tok.encode(&parts.header).expect("the header encodes"));

                    let encoded = encode_conversation(
                        &tok,
                        msgs,
                        chat::ChatDialect::Qwen36,
                        on,
                        None,
                        None,
                        tools,
                        None,
                    )
                    .expect("the conversation encodes");
                    assert_eq!(
                        encoded.tokens, expected,
                        "thinking={on} tokenizes differently when split at the system block"
                    );
                    assert_eq!(encoded.boundary, boundary);

                    match parts.system_end {
                        Some(end) => {
                            let anchor = encoded.anchor.expect("a rendered block has an anchor");
                            // The ids up to the anchor are exactly the rendered system
                            // block, which is what makes it the position another
                            // conversation from the same client can resume at.
                            assert_eq!(
                                tok.decode(&encoded.tokens[..anchor])
                                    .expect("the block's ids decode"),
                                parts.context[..end]
                            );
                        }
                        None => assert_eq!(encoded.anchor, None),
                    }
                }
            }
        }
    }

    /// The headers a builder attaches ride into the HTTP response.
    #[test]
    fn api_error_headers_reach_the_response() {
        let error = ApiError {
            status: StatusCode::TOO_MANY_REQUESTS,
            body: json!({"ok": false}),
            headers: Vec::new(),
        }
        .with_header("retry-after", "1");
        let response = error.into_response();
        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(
            response
                .headers()
                .get("retry-after")
                .and_then(|v| v.to_str().ok()),
            Some("1")
        );
    }
}
