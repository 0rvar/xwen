//! OpenAI Chat Completions API surface: POST /v1/chat/completions.
//!
//! Same permissiveness as the Anthropic handler: unknown fields are ignored,
//! and the parameters this engine has no equivalent for (`frequency_penalty`,
//! logprobs, `min_p`, `repeat_penalty`) are accepted and dropped rather than
//! rejected, since a client sending them still gets a correct completion.
//! `presence_penalty` is NOT in that list — it is honored, and unset it takes
//! the served checkpoint's own mode default. The exception
//! is `chat_template_kwargs`: its keys change the rendered prompt itself, so an
//! unknown key or a wrong type there is a 400 rather than a silent drop. What
//! cannot be served correctly — JSON-mode, more than one choice, a
//! `tool_choice` that insists on a call — is refused. Tool definitions are rendered into the
//! prompt and calls are parsed back out of the generation; the `reject` and
//! `strip` tools modes refuse or drop them instead, for debugging.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};

use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::{Value, json};

use super::config::{ServeSettings, ToolsMode};
use super::types::{ClientId, Dialect, EngineEvent, StopKind};
use super::{
    ApiError, AppState, Completion, EngineFailure, JobRequest, SseEncoder, SseFrame, SubmitError,
    collect_completion, random_id, sse_response, submit, unix_now,
};
use crate::chat::{
    ChatDialect, EffortDefaults, EffortRefusal, EffortRequest, Message, ReasoningEffort, ToolCall,
};
use crate::constrain::Grammar;
use crate::generate::feasible_think_budget;
use crate::sampler::SamplerOptions;

/// Reasoning budgets for the effort levels, in thinking tokens. The scale is
/// this server's own: the API defines the levels, not what they cost.
const EFFORT_MINIMAL: usize = 1024;
const EFFORT_LOW: usize = 4096;
const EFFORT_MEDIUM: usize = 16384;

/// Output cap for a request that names none. This API, unlike Anthropic's, does
/// not require one, but "unspecified" is a client that did not think about the
/// length rather than one asking for the whole context window — and a reply
/// that runs to 131k tokens is minutes of generation nobody asked for. The
/// engine still clamps this to whatever the prompt leaves.
const DEFAULT_MAX_OUTPUT_TOKENS: usize = 16384;

const NO_TOOLS: &str = "tool use not yet supported by this server";
/// The debug modes answer as if tools did not exist, and a conversation that
/// already contains a call has no such rendering: dropping the calls would
/// leave the results answering nothing.
const NO_TOOL_HISTORY: &str = "tool use not yet supported by this server: a conversation containing tool calls \
     cannot be rendered";
/// Refusing beats pretending: without constrained decoding nothing here can
/// promise the model will call anything, so a request that requires a call
/// cannot be served as written.
const FORCED_TOOL_CALL: &str = "tool_choice that requires a call is not supported by this server: \
     it cannot guarantee a tool call without constrained decoding. Use \"auto\" or \"none\"";
const NO_VISION: &str = "image content is not supported by this server: the model is text-only";
const NO_AUDIO: &str = "audio content is not supported by this server: the model is text-only";
/// A conversation with no turns has nothing to answer.
const EMPTY_MESSAGES: &str = "messages: at least one message is required";
/// A schema-constrained reply masks the whole answer section to the schema,
/// which leaves no way to emit a tool-call span; serving both at once would
/// silently make the tools uncallable.
const SCHEMA_WITH_TOOLS: &str = "response_format json_schema/json_object cannot be combined with tools on this \
     server: the schema constrains the entire reply, leaving no way to emit a tool call";

/// The error envelope every failure on this API wears.
pub(crate) fn error(
    status: StatusCode,
    kind: &str,
    code: Option<&str>,
    message: impl Into<String>,
) -> ApiError {
    ApiError {
        status,
        body: json!({
            "error": {
                "message": message.into(),
                "type": kind,
                "param": Value::Null,
                "code": code.map(Value::from).unwrap_or(Value::Null),
            }
        }),
        headers: Vec::new(),
    }
}

pub(crate) fn bad_request(message: impl Into<String>) -> ApiError {
    error(
        StatusCode::BAD_REQUEST,
        "invalid_request_error",
        None,
        message,
    )
}

/// The queue-full answer. The `Retry-After` matches the Anthropic path's and
/// stays well under 60 seconds — Claude Code treats a longer one as fatal, and
/// both SDKs honour it as their backoff.
fn overloaded() -> ApiError {
    error(
        StatusCode::TOO_MANY_REQUESTS,
        "rate_limit_error",
        Some("rate_limit_exceeded"),
        "the model is busy with other requests; retry shortly",
    )
    .with_header("retry-after", "1")
}

/// An engine failure, in the envelope its cause deserves. The engine classifies
/// it; the only thing decided here is the error `code`, and the one this API
/// defines for a request fault at generation time is the context overflow.
fn engine_error(message: &str, request_fault: bool) -> ApiError {
    if request_fault {
        error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            Some("context_length_exceeded"),
            message.to_string(),
        )
    } else {
        error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            None,
            message.to_string(),
        )
    }
}

// ---------------------------------------------------------------- request ---

#[derive(Debug, Deserialize)]
pub(crate) struct ChatRequest {
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    /// The current spelling; `max_tokens` is the deprecated one and loses to it.
    pub max_completion_tokens: Option<usize>,
    pub max_tokens: Option<usize>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    /// Not an OpenAI parameter, but the local-server convention, and this
    /// engine samples with it.
    pub top_k: Option<usize>,
    /// Subtracted from the logit of every token the reply has already
    /// produced, once per distinct token. OpenAI's field, and the only one of
    /// the penalty family this engine implements: `frequency_penalty` and
    /// `repetition_penalty` are still accepted and dropped.
    pub presence_penalty: Option<f64>,
    pub stop: Option<Stop>,
    pub seed: Option<u64>,
    pub stream: Option<bool>,
    pub stream_options: Option<StreamOptions>,
    pub reasoning_effort: Option<String>,
    /// Raw chat-template parameters, the official Qwen card's (and vLLM's)
    /// shape. Held as a map so validation can name the offending key; see
    /// [`template_kwargs`].
    pub chat_template_kwargs: Option<serde_json::Map<String, Value>>,
    pub n: Option<u32>,
    pub tools: Option<Value>,
    /// Held as a `Value` because every shape it can take — a string, a named
    /// function object — has to reach the tools policy rather than a parse
    /// error about its fields.
    pub tool_choice: Option<Value>,
    pub response_format: Option<ResponseFormat>,
    /// The caller's own name for whoever the request is for. Nothing here
    /// affects the reply; it is read so the metrics history can say which
    /// client a run belonged to.
    ///
    /// A `Value` for the same reason `tool_choice` is one: this dialect accepts
    /// and drops what it does not understand, and a field nothing depends on
    /// must never fail a request. Anything but a string yields no client id.
    pub user: Option<Value>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct ChatMessage {
    pub role: String,
    /// Null for an assistant turn that was pure tool calls.
    pub content: Option<MessageContent>,
    /// The reasoning an assistant turn did, as this API spells it on the way
    /// out. Replayed only for the turns since the last user message.
    pub reasoning_content: Option<String>,
    /// The same reasoning under the key some clients send it back in. Only the
    /// Qwen4 template reads it, and only when `reasoning_content` is absent;
    /// anything but a string is ignored.
    pub reasoning: Option<Value>,
    /// The calls an assistant turn made.
    pub tool_calls: Option<Vec<ToolCallSpec>>,
    /// Which call a `tool` message answers. The template writes no ids and
    /// pairs results with calls by position, so this is used only to put a run
    /// of results back into the order its calls were made in.
    pub tool_call_id: Option<String>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct ToolCallSpec {
    /// The id this server minted for the call, used only to pair the results
    /// that answer it.
    pub id: Option<String>,
    #[serde(rename = "type")]
    #[allow(dead_code)]
    pub kind: Option<String>,
    pub function: Option<FunctionSpec>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct FunctionSpec {
    pub name: Option<String>,
    /// The arguments object as a JSON *string* — this API's own encoding, kept
    /// as a `Value` so that a client sending the object inline is understood
    /// rather than rejected on a type error.
    pub arguments: Option<Value>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(crate) enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

#[derive(Debug, Deserialize)]
pub(crate) struct ContentPart {
    #[serde(rename = "type")]
    pub kind: String,
    pub text: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(crate) enum Stop {
    One(String),
    Many(Vec<String>),
}

#[derive(Debug, Deserialize)]
pub(crate) struct StreamOptions {
    pub include_usage: Option<bool>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct ResponseFormat {
    #[serde(rename = "type")]
    pub kind: String,
    /// The `json_schema` payload. `name` and `strict` are accepted (clients
    /// send them) but unused: the schema is enforced by construction, which is
    /// what `strict` asks for, and the name labels nothing this server keeps.
    pub json_schema: Option<JsonSchemaFormat>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct JsonSchemaFormat {
    #[allow(dead_code)]
    pub name: Option<String>,
    pub schema: Option<Value>,
    #[allow(dead_code)]
    pub strict: Option<bool>,
}

/// A request reduced to what the engine and the response builders need.
pub(crate) struct Prepared {
    pub model: String,
    pub stream: bool,
    pub include_usage: bool,
    pub job: JobRequest,
}

///
/// The Qwen4 template writes a content list part by part with nothing between
/// the parts, and raises on a part type it does not know. Under that dialect
/// the text parts are concatenated as the template does it, and a part this
/// text-only server cannot render (audio, or a type the template refuses) is a
/// 400, not a part dropped from the user's message.
fn text_of(content: &MessageContent, dialect: ChatDialect) -> Result<String, ApiError> {
    match content {
        MessageContent::Text(text) => Ok(text.clone()),
        MessageContent::Parts(parts) if dialect == ChatDialect::Qwen4 => {
            let mut text = String::new();
            for part in parts {
                match part.kind.as_str() {
                    "text" => text.push_str(part.text.as_deref().unwrap_or_default()),
                    "image" | "image_url" | "input_image" | "video" | "video_url" => {
                        return Err(bad_request(NO_VISION));
                    }
                    "audio" | "audio_url" | "input_audio" => return Err(bad_request(NO_AUDIO)),
                    other => {
                        return Err(bad_request(format!(
                            "unexpected content part type {other:?}: this model's chat \
                             template takes text parts only on this server"
                        )));
                    }
                }
            }
            Ok(text)
        }
        MessageContent::Parts(parts) => {
            let mut texts = Vec::new();
            for part in parts {
                match part.kind.as_str() {
                    "text" | "input_text" | "output_text" => {
                        let text = part.text.clone().unwrap_or_default();
                        if !text.is_empty() {
                            texts.push(text);
                        }
                    }
                    "image_url" | "input_image" => return Err(bad_request(NO_VISION)),
                    // A part type this server does not know is far more often a
                    // newer SDK's addition than content the answer needs.
                    _ => {}
                }
            }
            Ok(texts.join("\n"))
        }
    }
}

/// Join two turns' text into one block. An empty side contributes nothing, not
/// a blank line: the separator is only there to keep two texts apart, and a
/// stray newline changes the tokens the model sees.
fn join_into(previous: &mut String, text: &str) {
    if text.is_empty() {
        return;
    }
    if !previous.is_empty() {
        previous.push('\n');
    }
    previous.push_str(text);
}

/// Append a turn, merging consecutive same-role turns — the template renders
/// one block per message, and two user messages in a row mean one turn.
///
/// A system turn past the head of the conversation demotes to a user turn: the
/// template renders exactly one system block, ahead of the conversation, while
/// harnesses (Claude Code's token-budget reminders) inject system messages
/// mid-conversation that are addressed to the model like any user text.
///
/// Both rewrites are Qwen template behaviour. A dialect whose template renders
/// every message in place (`ChatDialect::renders_turns_in_place`, Flint) gets
/// the conversation exactly as sent: a late system message stays a system turn
/// and consecutive same-role messages stay separate turns.
fn push_turn(messages: &mut Vec<Message>, turn: Message, dialect: ChatDialect) {
    if dialect.renders_turns_in_place() {
        messages.push(turn);
        return;
    }
    let turn = match turn {
        Message::System(text) if !matches!(messages.last(), None | Some(Message::System(_))) => {
            Message::User(text)
        }
        turn => turn,
    };
    match (messages.last_mut(), turn) {
        (Some(Message::System(previous)), Message::System(text))
        | (Some(Message::User(previous)), Message::User(text)) => join_into(previous, &text),
        (
            Some(Message::Assistant {
                content: previous,
                reasoning: kept,
                tool_calls: calls,
            }),
            Message::Assistant {
                content,
                reasoning,
                tool_calls,
            },
        ) => {
            join_into(previous, &content);
            // The merged turn renders one `<think>` block and one run of calls,
            // so both messages' contributions are concatenated in order.
            match (kept.as_mut(), reasoning) {
                (Some(kept), Some(more)) => join_into(kept, &more),
                (None, reasoning) => *kept = reasoning,
                (Some(_), None) => {}
            }
            calls.extend(tool_calls);
        }
        (_, turn) => messages.push(turn),
    }
}

/// The order to read the messages in. The template writes no ids and pairs a
/// result with a call by position, while this API pairs them by
/// `tool_call_id` — so a client that returns results in completion order rather
/// than call order needs them put back before the positions mean anything. A
/// run whose ids do not all resolve to distinct calls is left exactly as it
/// arrived: the client's own order is a better guess than a partial one.
///
/// The Qwen4 template does this reordering itself, by its own rule
/// ([`template_result_order`]), so under that dialect the conversation is
/// read in exactly the order the template would render it.
fn result_order(messages: &[ChatMessage], dialect: ChatDialect) -> Vec<usize> {
    if dialect == ChatDialect::Qwen4 {
        return template_result_order(messages);
    }
    let mut order: Vec<usize> = (0..messages.len()).collect();
    let mut index = 0;
    while index < messages.len() {
        let call_ids: Vec<&str> = messages[index]
            .tool_calls
            .iter()
            .flatten()
            .filter_map(|call| call.id.as_deref())
            .collect();
        let mut end = index + 1;
        while end < messages.len() && matches!(messages[end].role.as_str(), "tool" | "function") {
            end += 1;
        }
        if messages[index].role == "assistant" && !call_ids.is_empty() {
            reorder_results(&mut order[index + 1..end], messages, &call_ids);
        }
        index = end.max(index + 1);
    }
    order
}

/// The order the Qwen4 template renders the messages in.
///
/// It keeps the ids of the last assistant turn's calls until the next
/// assistant turn, so results still pair with their calls across a user or
/// system message in between. Each run of consecutive tool results is sorted
/// by the position of the call it names, stably, so two results naming one
/// call keep their own order. A run holding a result that names none of those
/// calls is left exactly as it arrived.
fn template_result_order(messages: &[ChatMessage]) -> Vec<usize> {
    fn flush(order: &mut Vec<usize>, pending: &mut Vec<(Option<usize>, usize)>) {
        if pending.iter().all(|(position, _)| position.is_some()) {
            pending.sort_by_key(|(position, _)| *position);
        }
        order.extend(pending.drain(..).map(|(_, index)| index));
    }
    let mut order = Vec::with_capacity(messages.len());
    let mut call_ids: Vec<&str> = Vec::new();
    let mut pending: Vec<(Option<usize>, usize)> = Vec::new();
    for (index, message) in messages.iter().enumerate() {
        if matches!(message.role.as_str(), "tool" | "function") {
            let position = message
                .tool_call_id
                .as_deref()
                .and_then(|id| call_ids.iter().position(|call| *call == id));
            pending.push((position, index));
            continue;
        }
        flush(&mut order, &mut pending);
        if message.role == "assistant" {
            call_ids = message
                .tool_calls
                .iter()
                .flatten()
                .filter_map(|call| call.id.as_deref())
                .collect();
        }
        order.push(index);
    }
    flush(&mut order, &mut pending);
    order
}

/// Sort one run of tool results into the order their calls were made. Bails on
/// the first result that names no call, or names one already spoken for.
fn reorder_results(run: &mut [usize], messages: &[ChatMessage], call_ids: &[&str]) {
    let mut ranked = Vec::with_capacity(run.len());
    for &index in run.iter() {
        let Some(id) = messages[index].tool_call_id.as_deref() else {
            return;
        };
        let Some(rank) = call_ids.iter().position(|call| *call == id) else {
            return;
        };
        if ranked.iter().any(|(seen, _)| *seen == rank) {
            return;
        }
        ranked.push((rank, index));
    }
    ranked.sort_by_key(|(rank, _)| *rank);
    for (slot, (_, index)) in run.iter_mut().zip(ranked) {
        *slot = index;
    }
}

/// The arguments of one inbound call, in the client's key order.
fn tool_call_arguments(arguments: Option<&Value>) -> Result<Vec<(String, Value)>, ApiError> {
    let object = match arguments {
        None | Some(Value::Null) => return Ok(Vec::new()),
        // A call with no arguments is usually spelled with an empty string.
        Some(Value::String(text)) if text.trim().is_empty() => return Ok(Vec::new()),
        Some(Value::String(text)) => serde_json::from_str::<Value>(text).map_err(|e| {
            bad_request(format!(
                "tool_calls[].function.arguments is not valid JSON: {e}"
            ))
        })?,
        Some(other) => other.clone(),
    };
    match object {
        Value::Object(map) => Ok(map.into_iter().collect()),
        _ => Err(bad_request(
            "tool_calls[].function.arguments must be a JSON object",
        )),
    }
}

fn tool_calls_of(specs: Option<&Vec<ToolCallSpec>>) -> Result<Vec<ToolCall>, ApiError> {
    let mut calls = Vec::new();
    for spec in specs.into_iter().flatten() {
        let function = spec
            .function
            .as_ref()
            .ok_or_else(|| bad_request("tool_calls[] entries need a \"function\""))?;
        let name = match function.name.as_deref() {
            Some(name) if !name.is_empty() => name.to_string(),
            _ => return Err(bad_request("tool_calls[].function.name is required")),
        };
        calls.push(ToolCall {
            name,
            arguments: tool_call_arguments(function.arguments.as_ref())?,
        });
    }
    Ok(calls)
}

/// Turn a request's messages into the conversation the template renders.
///
/// The tools mode decides how much of a tool-using history survives: `native`
/// replays the calls and passes every assistant turn's reasoning through —
/// which turns actually render it is the renderer's per-dialect decision
/// (`chat.rs`: the 3.6 template drops superseded reasoning, the 3.8 template's
/// `preserve_thinking` default keeps it), so dropping any of it here would
/// overrule the template. The two debug modes answer as if tools had never
/// existed — which they can only do for a conversation that contains none, and
/// which means reasoning is dropped everywhere, exactly as it was before this
/// server rendered tools at all.
///
/// `dialect` is the target's: it decides whether a `developer` message keeps
/// its own role (`ChatDialect::has_developer_role`) or is a system message,
/// and whether turns are merged and a late system message demoted
/// (`push_turn`).
pub(crate) fn normalize(
    request: &ChatRequest,
    mode: ToolsMode,
    dialect: ChatDialect,
) -> Result<Vec<Message>, ApiError> {
    let native = matches!(mode, ToolsMode::Native);
    let mut messages = Vec::new();
    for index in result_order(&request.messages, dialect) {
        let message = &request.messages[index];
        let text = match &message.content {
            Some(content) => text_of(content, dialect)?,
            None => String::new(),
        };
        let turn = match message.role.as_str() {
            "developer" if dialect.has_developer_role() => Message::Developer(text),
            "system" | "developer" => Message::System(text),
            "user" => Message::User(text),
            "assistant" => Message::Assistant {
                content: text,
                reasoning: if native {
                    message
                        .reasoning_content
                        .clone()
                        .or_else(|| {
                            // The Qwen4 template falls back to `reasoning`.
                            (dialect == ChatDialect::Qwen4)
                                .then(|| message.reasoning.as_ref()?.as_str().map(str::to_string))
                                .flatten()
                        })
                        .filter(|reasoning| !reasoning.is_empty())
                } else {
                    None
                },
                tool_calls: match native {
                    true => tool_calls_of(message.tool_calls.as_ref())?,
                    false if message.tool_calls.iter().flatten().next().is_some() => {
                        return Err(bad_request(NO_TOOL_HISTORY));
                    }
                    false => Vec::new(),
                },
            },
            "tool" | "function" => Message::ToolResponse(text),
            role => {
                return Err(bad_request(format!(
                    "unknown message role {role:?}: expected \"system\", \"developer\", \"user\", \"assistant\" or \"tool\""
                )));
            }
        };
        push_turn(&mut messages, turn, dialect);
    }
    Ok(messages)
}

/// The recognized `chat_template_kwargs`. Unlike the sampling parameters this
/// server accepts and drops, an unknown or ill-typed kwarg is a 400: a template
/// kwarg silently ignored would change the rendered prompt the client believes
/// it asked for, not merely how it is sampled.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct TemplateKwargs {
    enable_thinking: Option<bool>,
    preserve_thinking: Option<bool>,
    /// The raw template parameter, so only a template's own levels are valid
    /// here — no budget semantics, unlike the top-level field's wider scale.
    /// Which levels the TARGET's template takes is checked once the target is
    /// known ([`check_template_kwargs`]). `"off"`, Qwen4's spelling of
    /// thinking disabled, is a request value and not a level.
    reasoning_effort: Option<EffortRequest>,
}

/// Validate a request's `chat_template_kwargs` into the three parameters this
/// server's templates take.
fn template_kwargs(
    kwargs: Option<&serde_json::Map<String, Value>>,
) -> Result<TemplateKwargs, ApiError> {
    let mut out = TemplateKwargs::default();
    let Some(kwargs) = kwargs else {
        return Ok(out);
    };
    for (key, value) in kwargs {
        match key.as_str() {
            "enable_thinking" => match value.as_bool() {
                Some(on) => out.enable_thinking = Some(on),
                None => {
                    return Err(bad_request(format!(
                        "chat_template_kwargs.enable_thinking must be a boolean, not {value}"
                    )));
                }
            },
            "preserve_thinking" => match value.as_bool() {
                Some(on) => out.preserve_thinking = Some(on),
                None => {
                    return Err(bad_request(format!(
                        "chat_template_kwargs.preserve_thinking must be a boolean, not {value}"
                    )));
                }
            },
            "reasoning_effort" => match value.as_str() {
                Some(text) => {
                    out.reasoning_effort = Some(text.parse().map_err(|_| {
                        bad_request(format!(
                            "chat_template_kwargs.reasoning_effort {text:?} is not a template \
                             level: expected \"low\", \"medium\", \"high\", \"xhigh\" or \
                             \"off\" (the wider none/minimal/max scale belongs to the \
                             top-level reasoning_effort field)"
                        ))
                    })?);
                }
                None => {
                    return Err(bad_request(format!(
                        "chat_template_kwargs.reasoning_effort must be a string, not {value}"
                    )));
                }
            },
            other => {
                return Err(bad_request(format!(
                    "unknown chat_template_kwargs key {other:?}: expected \"enable_thinking\", \
                     \"preserve_thinking\" or \"reasoning_effort\""
                )));
            }
        }
    }
    Ok(out)
}

/// Check a request's template kwargs against the template that will render
/// them, and fold Qwen4's `reasoning_effort: "off"` into `enable_thinking`.
///
/// The effort kwarg is the raw template parameter, so everything the target's
/// template would raise on is a 400 here rather than a prompt the client did
/// not ask for: a template with no such parameter (the 3.6 pair, Qwen3,
/// Flint), a level outside the template's own set (`high` on 3.8, `medium` on
/// Qwen4, `off` anywhere but Qwen4), and on Qwen4 the two conflicting pairs,
/// `enable_thinking: true` with `off` and `enable_thinking: false` with a
/// level. The 3.8 template renders its effort sentence only inside thinking,
/// so there `enable_thinking: false` beside a level stays what it always was:
/// thinking off, level dropped.
///
/// `model` is the name the refusal quotes. The TOP-LEVEL field is not this
/// function's: it carries budget semantics on every checkpoint, and so does a
/// server-wide configured effort, which is an operator default, not a request.
pub(crate) fn check_template_kwargs(
    kwargs: &mut TemplateKwargs,
    dialect: ChatDialect,
    model: &str,
) -> Result<(), ApiError> {
    let Some(effort) = kwargs.reasoning_effort else {
        return Ok(());
    };
    // The defaults cannot change whether a request's own kwargs are refused,
    // only what they resolve to, which `resolve_reasoning` works out with the
    // server's.
    let defaults = EffortDefaults {
        thinking: true,
        effort: None,
    };
    let resolved = dialect
        .resolve_effort(kwargs.enable_thinking, Some(effort), defaults)
        .map_err(|refusal| match refusal {
            EffortRefusal::NoParameter => bad_request(format!(
                "chat_template_kwargs.reasoning_effort: {model} renders a chat template with \
                 no reasoning_effort parameter (it is a Qwen 3.8 and Qwen4 template feature); \
                 for a reasoning budget on this model, use the top-level reasoning_effort field",
            )),
            EffortRefusal::OffIsNotALevel => bad_request(format!(
                "chat_template_kwargs.reasoning_effort \"off\" is not a level of the chat \
                 template {model} renders; to answer without thinking, send \
                 chat_template_kwargs.enable_thinking false or the top-level \
                 reasoning_effort \"none\"",
            )),
            EffortRefusal::OffWithThinkingOn => bad_request(
                "chat_template_kwargs: conflicting thinking settings, enable_thinking true \
                 with reasoning_effort \"off\"",
            ),
            EffortRefusal::UnknownLevel(error) => bad_request(format!(
                "chat_template_kwargs.reasoning_effort on {model}: {error} (the wider \
                 none/minimal/max scale belongs to the top-level reasoning_effort field)"
            )),
            EffortRefusal::LevelWithThinkingOff(error) => {
                bad_request(format!("chat_template_kwargs on {model}: {error}"))
            }
        })?;
    // `off` is thinking disabled said in the effort parameter; everything
    // downstream that asks what the request said about thinking reads it here.
    if effort == EffortRequest::Off {
        kwargs.enable_thinking = Some(resolved.thinking);
    }
    Ok(())
}

/// Map the request's reasoning controls onto this engine's thinking switch,
/// thinking budget, and the template effort level a 3.8 or Qwen4 prompt
/// renders.
///
/// The top-level `reasoning_effort` field speaks this API's wider scale and
/// wins over the template kwarg (llama.cpp's precedence); a kwarg
/// `enable_thinking: false` is this API's "none". The budget scale is this
/// server's own. Not every step of that scale is a level of every template —
/// upstream llama.cpp passes them raw into the template, which raises — so
/// they are accepted here and mapped to the nearest level `dialect`'s template
/// has ([`ChatDialect::nearest_reasoning_effort`]): `minimal` is `low`
/// everywhere, `high` is Qwen4's own level and `xhigh` on 3.8, `medium` is
/// 3.8's own level and `high` on Qwen4, and `max` is `xhigh`.
pub(crate) fn resolve_reasoning(
    effort: Option<&str>,
    kwargs: &TemplateKwargs,
    settings: &ServeSettings,
    dialect: ChatDialect,
) -> Result<(bool, Option<usize>, Option<ReasoningEffort>), ApiError> {
    let (enabled, budget, level) = match effort {
        // No top-level field: the kwarg speaks next, then the server's
        // configuration. `None` for the level means the template's own default.
        // A kwarg level on Qwen4 is the mode: it turns thinking on whatever
        // the server's default (`ChatDialect::resolve_effort`).
        None => {
            let resolved = dialect
                .resolve_effort(
                    kwargs.enable_thinking,
                    kwargs.reasoning_effort,
                    EffortDefaults {
                        thinking: settings.thinking_force,
                        effort: settings.reasoning_effort,
                    },
                )
                .map_err(|refusal| bad_request(format!("chat_template_kwargs: {refusal}")))?;
            (resolved.thinking, settings.thinking_budget, resolved.effort)
        }
        Some("none") => (false, None, None),
        Some("minimal") => (true, Some(EFFORT_MINIMAL), Some(ReasoningEffort::Low)),
        Some("low") => (true, Some(EFFORT_LOW), Some(ReasoningEffort::Low)),
        Some("medium") => (true, Some(EFFORT_MEDIUM), Some(ReasoningEffort::Medium)),
        // The top of the scale means "think as long as you need to".
        Some("high") => (true, None, Some(ReasoningEffort::High)),
        Some("xhigh") | Some("max") => (true, None, Some(ReasoningEffort::Xhigh)),
        Some(other) => {
            return Err(bad_request(format!(
                "unknown reasoning_effort {other:?}: expected \"none\", \"minimal\", \"low\", \"medium\", \"high\", \"xhigh\" or \"max\""
            )));
        }
    };
    // A budget is a property of thinking; with thinking off it must not
    // survive to arm the reasoning schedule. Armed with no `<think>` block
    // open, the schedule would bias and eventually force `</think>` into an
    // answer that never opened one — and under a grammar constraint that
    // forced token is outside the mask, poisoning the matcher. Reachable via
    // `thinking_force = false` + a configured default budget; the Anthropic
    // resolver has carried the same guard all along. The effort level is
    // dropped with them: the template renders it only inside thinking.
    Ok(if enabled {
        (
            true,
            budget,
            level.map(|level| dialect.nearest_reasoning_effort(level)),
        )
    } else {
        (false, None, None)
    })
}

fn stop_sequences(stop: Option<&Stop>) -> Vec<String> {
    match stop {
        None => Vec::new(),
        Some(Stop::One(sequence)) => vec![sequence.clone()],
        Some(Stop::Many(sequences)) => sequences.clone(),
    }
}

/// True when the request carries tool definitions it expects to be honored. An
/// empty list is how several harnesses spell "no tools", so it is not one.
fn requests_tools(tools: Option<&Value>) -> bool {
    match tools {
        None | Some(Value::Null) => false,
        Some(Value::Array(tools)) => !tools.is_empty(),
        Some(_) => true,
    }
}

/// What a `tool_choice` asks of the model.
#[derive(Debug, Clone, PartialEq)]
enum ToolChoice {
    /// A call is permitted, not required — the only thing this server can
    /// promise, and what an absent `tool_choice` means. `allowed` is the list
    /// form's narrowing: the only functions the model may be offered.
    Auto { allowed: Option<Vec<String>> },
    /// No call: the turn is rendered as if the request carried no tools at all.
    Forbidden,
    /// A call is required. Nothing here constrains decoding, so this is a
    /// promise the server cannot keep.
    Forced,
    /// A shape this server does not recognize. Guessing which of the three it
    /// meant is how a request quietly gets answered wrong.
    Unknown,
}

/// Read `tool_choice`, in every spelling the two APIs and their SDK generations
/// use: the plain strings, the object forms Anthropic clients send, the named
/// function, and the newer `allowed_tools` list whose `mode` carries the same
/// permitted-or-required distinction.
fn tool_choice(choice: Option<&Value>) -> ToolChoice {
    let anything = ToolChoice::Auto { allowed: None };
    match choice {
        None | Some(Value::Null) => anything,
        Some(Value::String(choice)) => match choice.as_str() {
            "auto" => anything,
            "none" => ToolChoice::Forbidden,
            "required" | "any" => ToolChoice::Forced,
            _ => ToolChoice::Unknown,
        },
        Some(Value::Object(choice)) => match choice.get("type").and_then(Value::as_str) {
            Some("auto") => anything,
            Some("none") => ToolChoice::Forbidden,
            Some("function") | Some("tool") | Some("any") | Some("required") => ToolChoice::Forced,
            // The list form: the model may pick from these tools only, and the
            // mode says whether picking one is required.
            Some("allowed_tools") => match choice.get("mode").and_then(Value::as_str) {
                Some("auto") => ToolChoice::Auto {
                    allowed: Some(function_names(choice.get("tools"))),
                },
                Some("required") => ToolChoice::Forced,
                _ => ToolChoice::Unknown,
            },
            _ => ToolChoice::Unknown,
        },
        Some(_) => ToolChoice::Unknown,
    }
}

/// The function name an entry names, in either the wrapped shape this API
/// documents or the bare `{"name": …}` some clients send.
fn function_name(entry: &Value) -> Option<&str> {
    entry
        .get("function")
        .and_then(|function| function.get("name"))
        .or_else(|| entry.get("name"))
        .and_then(Value::as_str)
}

/// Every function a list of tool entries names. An entry that names none is
/// skipped: it cannot be matched against a declaration either way.
fn function_names(entries: Option<&Value>) -> Vec<String> {
    entries
        .and_then(Value::as_array)
        .map(|entries| {
            entries
                .iter()
                .filter_map(function_name)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

/// Apply the server's tools policy, returning the definitions the job should
/// carry: the request's own under `native`, and none under the two debug modes
/// (`reject`, which only accepts a request that asked for no call, and `strip`,
/// which answers every request as if it had sent none).
fn check_tools(request: &ChatRequest, mode: ToolsMode) -> Result<Vec<Value>, ApiError> {
    let choice = tool_choice(request.tool_choice.as_ref());
    match mode {
        ToolsMode::Reject => {
            // A choice this mode cannot read is refused with the rest: it might
            // have been the one asking for a call.
            if requests_tools(request.tools.as_ref())
                || matches!(choice, ToolChoice::Forced | ToolChoice::Unknown)
            {
                return Err(bad_request(NO_TOOLS));
            }
            Ok(Vec::new())
        }
        // Strip answers every request as if it had sent no tool parameters at
        // all, which includes never reading `tool_choice`.
        ToolsMode::Strip => Ok(Vec::new()),
        ToolsMode::Native => match choice {
            ToolChoice::Forced => Err(bad_request(FORCED_TOOL_CALL)),
            ToolChoice::Unknown => Err(bad_request(format!(
                "unknown tool_choice {}: expected \"auto\", \"none\", \"required\" or a named function",
                request.tool_choice.as_ref().unwrap_or(&Value::Null)
            ))),
            ToolChoice::Forbidden => Ok(Vec::new()),
            ToolChoice::Auto { allowed } => match request.tools.as_ref() {
                None | Some(Value::Null) => Ok(Vec::new()),
                // Already the shape the prompt renders and the engine parses
                // against, so the definitions travel verbatim — narrowed, when
                // the client narrowed them, to the ones it named. A name that
                // matches no declaration narrows to nothing, and a narrowing
                // that leaves nothing is a turn with no tools at all.
                Some(Value::Array(tools)) => Ok(match &allowed {
                    None => tools.clone(),
                    Some(allowed) => tools
                        .iter()
                        .filter(|tool| {
                            function_name(tool)
                                .is_some_and(|name| allowed.iter().any(|allowed| allowed == name))
                        })
                        .cloned()
                        .collect(),
                }),
                Some(_) => Err(bad_request(
                    "tools must be an array of function definitions",
                )),
            },
        },
    }
}

/// Refuse a tool definition the target's template would raise on. The Qwen4
/// template takes function schema objects only; a string or a number in the
/// list has no rendering there, and wrapping one into a function object would
/// declare a tool the client never defined.
fn check_tool_specs(tools: &[Value], dialect: ChatDialect) -> Result<(), ApiError> {
    if dialect != ChatDialect::Qwen4 {
        return Ok(());
    }
    match tools.iter().find(|tool| !tool.is_object()) {
        None => Ok(()),
        Some(tool) => Err(bad_request(format!(
            "unexpected tool spec {tool}: every entry of tools must be a function schema object"
        ))),
    }
}

/// Resolve `response_format` into the grammar the job will decode under.
/// Compiled here, on the HTTP thread, so a schema the compiler rejects is a
/// 400 with the compiler's own message — the same before-the-queue policy as
/// every other request check.
fn resolve_response_format(
    format: Option<&ResponseFormat>,
    tools: &[Value],
    vocab: &crate::serve::vocab::Vocabulary,
) -> Result<Option<Grammar>, ApiError> {
    let Some(format) = format else {
        return Ok(None);
    };
    match format.kind.as_str() {
        "text" => Ok(None),
        kind @ ("json_object" | "json_schema") => {
            if !tools.is_empty() {
                return Err(bad_request(SCHEMA_WITH_TOOLS));
            }
            // The trie the schema compiles against is the TARGET's, not the
            // process's: a mask is indexed by logit, so one built over another
            // vocabulary lines up with nothing.
            let factory = vocab.grammars();
            let grammar = if kind == "json_schema" {
                let schema = format
                    .json_schema
                    .as_ref()
                    .and_then(|payload| payload.schema.as_ref())
                    .ok_or_else(|| bad_request("response_format.json_schema.schema is required"))?;
                factory.compile(schema)
            } else {
                factory.compile_any_object()
            };
            grammar.map(Some).map_err(|e| bad_request(format!("{e:#}")))
        }
        other => Err(bad_request(format!(
            "response_format {other:?} is not supported; use \"text\", \"json_object\" or \
             \"json_schema\""
        ))),
    }
}

pub(crate) fn prepare(
    request: ChatRequest,
    settings: &ServeSettings,
    default_model: &str,
    target: crate::serve::types::Target,
    vocab: &crate::serve::vocab::Vocabulary,
) -> Result<Prepared, ApiError> {
    let tools = check_tools(&request, settings.tools_mode)?;
    check_tool_specs(&tools, target.model.chat_dialect())?;
    if request.messages.is_empty() {
        return Err(bad_request(EMPTY_MESSAGES));
    }
    if let Some(n) = request.n {
        if n != 1 {
            return Err(bad_request(format!(
                "n = {n} is not supported: this server generates one choice per request"
            )));
        }
    }
    let grammar = resolve_response_format(request.response_format.as_ref(), &tools, vocab)?;

    // Neither cap given: a bounded default rather than the whole context.
    let max_tokens = request
        .max_completion_tokens
        .or(request.max_tokens)
        .unwrap_or_else(|| settings.context_length.min(DEFAULT_MAX_OUTPUT_TOKENS));
    if max_tokens == 0 {
        return Err(bad_request("max_completion_tokens must be at least 1"));
    }

    let messages = normalize(&request, settings.tools_mode, target.model.chat_dialect())?;
    let mut kwargs = template_kwargs(request.chat_template_kwargs.as_ref())?;
    // The effort kwarg is the raw template parameter: honoring one the target's
    // template does not take is impossible, and dropping it is the
    // silent-prompt-change this module's strict kwargs exist to prevent (the
    // CLI's --reasoning-effort applies the same rule).
    check_template_kwargs(
        &mut kwargs,
        target.model.chat_dialect(),
        request.model.as_deref().unwrap_or(default_model),
    )?;
    // A template with no reasoning mode cannot be asked to reason. Both
    // spellings this API has are refused, and only when the REQUEST is what
    // asked: a server-wide thinking_force stays inert here as it does
    // everywhere else.
    if !target.model.chat_dialect().supports_thinking() {
        if kwargs.enable_thinking == Some(true) {
            return Err(bad_request(super::thinking_unsupported_message(
                target,
                "chat_template_kwargs.enable_thinking",
            )));
        }
        if request
            .reasoning_effort
            .as_deref()
            .is_some_and(|effort| effort != "none")
        {
            return Err(bad_request(super::thinking_unsupported_message(
                target,
                "reasoning_effort",
            )));
        }
    }
    let (enable_thinking, budget, reasoning_effort) = resolve_reasoning(
        request.reasoning_effort.as_deref(),
        &kwargs,
        settings,
        target.model.chat_dialect(),
    )?;
    // The ceiling has to leave the reply room to conclude in: it is lowered to
    // the largest one that fits, or dropped when none does. A `reasoning_effort`
    // this server cannot express as a ceiling still has to answer, and
    // reasoning without one always can.
    let max_think = budget.and_then(|budget| feasible_think_budget(budget, max_tokens));

    // Request over server config over the model card's recommendation for the
    // RESOLVED thinking mode: the card keys sampling to thinking on/off, and
    // only now is the mode known.
    let recommended = SamplerOptions::recommended_for(target.model, enable_thinking);
    let sampling = SamplerOptions {
        temperature: request
            .temperature
            .or(settings.temperature)
            .unwrap_or(recommended.temperature),
        top_k: request
            .top_k
            .or(settings.top_k)
            .unwrap_or(recommended.top_k),
        top_p: request
            .top_p
            .or(settings.top_p)
            .unwrap_or(recommended.top_p),
        presence_penalty: request
            .presence_penalty
            .or(settings.presence_penalty)
            .unwrap_or(recommended.presence_penalty),
        seed: request.seed.unwrap_or(recommended.seed),
    };

    Ok(Prepared {
        model: request
            .model
            .clone()
            .unwrap_or_else(|| default_model.to_string()),
        stream: request.stream.unwrap_or(false),
        include_usage: request
            .stream_options
            .as_ref()
            .and_then(|options| options.include_usage)
            .unwrap_or(false),
        job: JobRequest {
            messages,
            enable_thinking,
            preserve_thinking: kwargs.preserve_thinking,
            reasoning_effort,
            max_think,
            max_tokens,
            sampling,
            stop_sequences: stop_sequences(request.stop.as_ref()),
            tools,
            grammar,
            continuation: None,
        },
    })
}

// --------------------------------------------------------------- response ---

/// This API has no separate reason for a stop sequence: both a natural end and
/// a matched stop sequence are "stop", and only the token cap is "length".
fn finish_reason(stop: &StopKind) -> &'static str {
    match stop {
        StopKind::EndTurn | StopKind::StopSequence(_) => "stop",
        StopKind::MaxTokens => "length",
        StopKind::ToolUse => "tool_calls",
    }
}

/// Ids for the calls in one response. They exist to pair a call with the `tool`
/// message that answers it, which is a within-conversation job, so a
/// process-wide counter is all the identity they need.
static NEXT_CALL_ID: AtomicU64 = AtomicU64::new(1);

fn call_id() -> String {
    format!("call_{:08}", NEXT_CALL_ID.fetch_add(1, Ordering::Relaxed))
}

fn usage(completion: &Completion) -> Value {
    json!({
        "prompt_tokens": completion.input_tokens,
        "completion_tokens": completion.output_tokens,
        "total_tokens": completion.input_tokens + completion.output_tokens,
        "prompt_tokens_details": {"cached_tokens": completion.cached_tokens},
        "completion_tokens_details": {"reasoning_tokens": completion.thinking_tokens},
    })
}

pub(crate) fn completion_body(
    id: &str,
    model: &str,
    created: u64,
    completion: &Completion,
) -> Value {
    // A turn that spent itself calling tools says nothing in words, and this
    // API spells that null — which is how clients tell a tool turn from a turn
    // that merely came out empty, so a wordless turn with no calls in it stays
    // the empty string.
    let content = if completion.text.is_empty() && !completion.tool_calls.is_empty() {
        Value::Null
    } else {
        Value::String(completion.text.clone())
    };
    let mut message = json!({"role": "assistant", "content": content});
    // The field is omitted rather than null when the turn did no reasoning:
    // clients that show a reasoning pane check for its presence.
    if !completion.thinking.is_empty() {
        message["reasoning_content"] = Value::String(completion.thinking.clone());
    }
    if !completion.tool_calls.is_empty() {
        message["tool_calls"] = Value::Array(
            completion
                .tool_calls
                .iter()
                .map(|call| {
                    json!({
                        "id": call_id(),
                        "type": "function",
                        "function": {"name": call.name, "arguments": call.arguments},
                    })
                })
                .collect(),
        );
    }
    json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": message,
            "logprobs": Value::Null,
            "finish_reason": finish_reason(&completion.stop),
        }],
        "usage": usage(completion),
    })
}

// -------------------------------------------------------------------- SSE ---

/// Renders a generation as `chat.completion.chunk` events: a role-only opening
/// chunk, reasoning deltas, content deltas, tool-call deltas, a finish chunk,
/// an optional usage chunk, and the `[DONE]` sentinel.
pub(crate) struct ChunkStream {
    id: String,
    model: String,
    created: u64,
    include_usage: bool,
    input_tokens: usize,
    cached_tokens: usize,
    /// Which call the tool-call deltas currently belong to. Calls never
    /// interleave, so the index only ever advances, at the end of a call.
    call_index: usize,
}

impl ChunkStream {
    pub(crate) fn new(id: String, model: String, created: u64, include_usage: bool) -> Self {
        Self {
            id,
            model,
            created,
            include_usage,
            input_tokens: 0,
            cached_tokens: 0,
            call_index: 0,
        }
    }

    fn chunk(&self, choices: Value, usage: Value) -> SseFrame {
        SseFrame::unnamed(json!({
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": choices,
            "usage": usage,
        }))
    }

    fn delta(&self, delta: Value, finish_reason: Value) -> SseFrame {
        self.chunk(
            json!([{"index": 0, "delta": delta, "logprobs": Value::Null, "finish_reason": finish_reason}]),
            Value::Null,
        )
    }

    fn done() -> SseFrame {
        SseFrame {
            name: None,
            data: "[DONE]".to_string(),
        }
    }
}

impl SseEncoder for ChunkStream {
    fn on_event(&mut self, event: EngineEvent, out: &mut VecDeque<SseFrame>) -> bool {
        match event {
            EngineEvent::Start {
                input_tokens,
                cached_tokens,
            } => {
                self.input_tokens = input_tokens;
                self.cached_tokens = cached_tokens;
                out.push_back(self.delta(json!({"role": "assistant"}), Value::Null));
                false
            }
            EngineEvent::Thinking(text) => {
                if !text.is_empty() {
                    out.push_back(self.delta(json!({"reasoning_content": text}), Value::Null));
                }
                false
            }
            EngineEvent::Text(text) => {
                if !text.is_empty() {
                    out.push_back(self.delta(json!({"content": text}), Value::Null));
                }
                false
            }
            // A call opens with its identity and an empty argument string, so a
            // client can render the call before any of its arguments arrive.
            EngineEvent::ToolCallStart { name } => {
                let call = json!({
                    "index": self.call_index,
                    "id": call_id(),
                    "type": "function",
                    "function": {"name": name, "arguments": ""},
                });
                out.push_back(self.delta(json!({"tool_calls": [call]}), Value::Null));
                false
            }
            EngineEvent::ToolCallDelta(text) => {
                if !text.is_empty() {
                    let call = json!({
                        "index": self.call_index,
                        "function": {"arguments": text},
                    });
                    out.push_back(self.delta(json!({"tool_calls": [call]}), Value::Null));
                }
                false
            }
            EngineEvent::ToolCallEnd => {
                self.call_index += 1;
                false
            }
            EngineEvent::Done {
                stop,
                output_tokens,
                thinking_tokens,
            } => {
                out.push_back(self.delta(json!({}), Value::String(finish_reason(&stop).into())));
                if self.include_usage {
                    let completion = Completion {
                        input_tokens: self.input_tokens,
                        cached_tokens: self.cached_tokens,
                        thinking: String::new(),
                        text: String::new(),
                        tool_calls: Vec::new(),
                        stop,
                        output_tokens,
                        thinking_tokens,
                    };
                    // The usage chunk carries no choices, per the spec.
                    out.push_back(self.chunk(json!([]), usage(&completion)));
                }
                out.push_back(Self::done());
                true
            }
            EngineEvent::Error {
                message,
                request_fault,
            } => {
                let (kind, code) = if request_fault {
                    (
                        "invalid_request_error",
                        Value::from("context_length_exceeded"),
                    )
                } else {
                    ("server_error", Value::Null)
                };
                out.push_back(SseFrame::unnamed(json!({
                    "error": {"message": message, "type": kind, "param": Value::Null, "code": code}
                })));
                // The sentinel still follows, so a client blocked on it does
                // not wait for a stream that has already failed.
                out.push_back(Self::done());
                true
            }
            // A batch document can never arrive on a generation's channel.
            EngineEvent::BatchDone(_) => false,
        }
    }

    fn on_hangup(&mut self, out: &mut VecDeque<SseFrame>) {
        out.push_back(SseFrame::unnamed(json!({
            "error": {
                "message": "the inference engine stopped before finishing the response",
                "type": "server_error",
                "param": Value::Null,
                "code": Value::Null,
            }
        })));
        out.push_back(Self::done());
    }
}

// ---------------------------------------------------------------- handler ---

/// Who the client says it is: the body's `user` field and the session header.
pub(crate) fn client_id(request: &ChatRequest, headers: &HeaderMap) -> ClientId {
    let client = request
        .user
        .as_ref()
        .and_then(Value::as_str)
        .map(str::to_string);
    ClientId::new(
        client,
        super::session_header(headers),
        super::agent_header(headers),
    )
}

pub(crate) async fn chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let mut request: ChatRequest = match serde_json::from_slice(&body) {
        Ok(request) => request,
        Err(e) => {
            return bad_request(format!("could not parse the request body: {e}")).into_response();
        }
    };
    // Full names only, and an unknown one is a 400 — see `resolve_requested_model`.
    let (size, model_name) = match super::resolve_requested_model(
        request.model.as_deref(),
        state.default_target,
        &state.model_id,
    ) {
        Ok(resolved) => resolved,
        Err(message) => return bad_request(message).into_response(),
    };
    // The response echoes the canonical name of the model that answered, not
    // the client's spelling of it.
    request.model = Some(model_name);
    let who = client_id(&request, &headers);
    // The vocabulary this request is rendered and masked with, resolved from
    // the checkpoint that will answer it. A family this machine holds no
    // tokenizer for is a 400 naming the fetch, not a wrong-vocabulary reply.
    let vocab = match state.vocab.for_target(size) {
        Ok(vocab) => vocab,
        Err(e) => return bad_request(format!("{e:#}")).into_response(),
    };
    let prepared = match prepare(request, &state.settings, &state.model_id, size, &vocab) {
        Ok(prepared) => prepared,
        Err(e) => return e.into_response(),
    };
    let Prepared {
        model,
        stream,
        include_usage,
        job,
    } = prepared;
    let id = random_id("chatcmpl-");
    let created = unix_now();

    let (mut events, guard) = match submit(&state, job, Dialect::OpenAi, stream, size, who) {
        Ok(submitted) => submitted,
        Err(SubmitError::Invalid(message)) => return bad_request(message).into_response(),
        Err(SubmitError::Overloaded) => return overloaded().into_response(),
        Err(SubmitError::EngineGone) => {
            return error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                None,
                "the inference engine is not running",
            )
            .into_response();
        }
    };

    if stream {
        return sse_response(
            events,
            guard,
            ChunkStream::new(id, model, created, include_usage),
        );
    }
    // Held across the drain: hyper dropping this future — the client hung up —
    // drops the guard, which cancels the generation with its reason stated.
    let _guard = guard;
    match collect_completion(&mut events).await {
        Ok(completion) => {
            axum::Json(completion_body(&id, &model, created, &completion)).into_response()
        }
        Err(EngineFailure::Reported {
            message,
            request_fault,
        }) => engine_error(&message, request_fault).into_response(),
        Err(EngineFailure::Hangup) => error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            None,
            "the inference engine stopped before finishing the response",
        )
        .into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::CompletedToolCall;
    use crate::serve::testutil::{
        encode_all, generation, payload, probe_state, render, settings, shape, try_take,
    };

    fn parse(body: &str) -> ChatRequest {
        serde_json::from_str(body).expect("request parses")
    }

    /// The default test target: the checkpoint whose template takes all three
    /// kwargs, so a test is about the parameter it names rather than about the
    /// dialect refusal. Tests about that refusal pass a 3.6 target explicitly.
    /// The Qwen3-4B-Instruct-2507 target, whose chat template has no reasoning
    /// mode at all — the case every thinking knob has to refuse rather than
    /// quietly drop.
    fn instruct_target() -> crate::serve::types::Target {
        crate::serve::types::Target::official(crate::hub::Model::Qwen34BInstruct2507)
    }

    /// A checkpoint that reasons but is not a 3.8 template: the reasoning_effort
    /// kwarg has nothing to render into, exactly as on the 3.6 pair.
    fn qwen3_target() -> crate::serve::types::Target {
        crate::serve::types::Target::official(crate::hub::Model::Qwen34B)
    }

    /// Asking a checkpoint with no reasoning mode to reason is a 400, in both
    /// spellings this API has, and only when the REQUEST asked.
    ///
    /// Dropping the field instead is the silent prompt change this module's
    /// strict kwargs exist to prevent: a client that asked for reasoning and got
    /// a bare answer cannot tell that from a model that chose not to reason.
    #[test]
    fn a_toolless_thinking_request_is_refused_on_a_template_without_one() {
        let refuse = |body: &str| {
            prepare(
                parse(body),
                &settings(),
                "m",
                instruct_target(),
                &crate::serve::testutil::vocab(),
            )
            .err()
            .expect("a template with no thinking must refuse")
        };
        let kwarg = refuse(
            r#"{"messages":[{"role":"user","content":"Hi"}],
               "chat_template_kwargs":{"enable_thinking":true}}"#,
        );
        assert_eq!(kwarg.status, StatusCode::BAD_REQUEST);
        assert!(
            message(&kwarg).contains("no reasoning mode"),
            "{}",
            message(&kwarg)
        );
        assert!(
            message(&kwarg).contains("Qwen3-4B-Instruct-2507"),
            "{}",
            message(&kwarg)
        );

        let effort =
            refuse(r#"{"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"high"}"#);
        assert_eq!(effort.status, StatusCode::BAD_REQUEST);
        assert!(
            message(&effort).contains("no reasoning mode"),
            "{}",
            message(&effort)
        );

        // Asking for NO reasoning is not asking for reasoning, and neither is
        // saying nothing: both have to keep working, or the checkpoint is
        // unusable from any client that sets these fields by habit.
        //
        // Silence resolves to the server-wide `thinking_force`, which stays a
        // live value on the job — the DIALECT is what drops it, in `chat.rs`,
        // and that is the whole reason an operator default is inert here while
        // a request is a 400.
        for body in [
            r#"{"messages":[{"role":"user","content":"Hi"}]}"#,
            r#"{"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"none"}"#,
            r#"{"messages":[{"role":"user","content":"Hi"}],
               "chat_template_kwargs":{"enable_thinking":false}}"#,
        ] {
            prepare(
                parse(body),
                &settings(),
                "m",
                instruct_target(),
                &crate::serve::testutil::vocab(),
            )
            .unwrap_or_else(|e| panic!("not asking to reason is fine: {}", message(&e)));
        }
    }

    /// The reasoning_effort KWARG stays a 400 on a Qwen3 target, exactly as it
    /// is on the 3.6 pair: it is a 3.8 template parameter and nothing else
    /// renders it. The TOP-LEVEL field keeps working there, because on a
    /// checkpoint that reasons it carries budget semantics this server can
    /// honor.
    #[test]
    fn the_effort_kwarg_is_refused_on_a_qwen3_target() {
        let error = prepare(
            parse(
                r#"{"messages":[{"role":"user","content":"Hi"}],
                   "chat_template_kwargs":{"reasoning_effort":"high"}}"#,
            ),
            &settings(),
            "m",
            qwen3_target(),
            &crate::serve::testutil::vocab(),
        )
        .err()
        .expect("only a 3.8 template renders an effort level");
        assert_eq!(error.status, StatusCode::BAD_REQUEST);
        assert!(
            message(&error).contains("reasoning_effort"),
            "{}",
            message(&error)
        );

        let prepared = prepare(
            parse(r#"{"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"low"}"#),
            &settings(),
            "m",
            qwen3_target(),
            &crate::serve::testutil::vocab(),
        )
        .expect("the top-level field is a budget, not a template level");
        assert!(prepared.job.enable_thinking);
    }

    /// Tools on a Qwen3 dialect are refused with the reason, not half-rendered.
    ///
    /// The renderer cannot write that template's tool-call format and the
    /// serve-side parser reads only the 3.6 one, so a tool round trip would come
    /// back unparseable. The refusal comes out of `chat.rs` and lands as a 400
    /// through `submit`, which is the path this asserts rather than the
    /// renderer's own unit test.
    #[test]
    fn tools_on_a_qwen3_target_are_a_bad_request() {
        let (state, _queue) = crate::serve::testutil::probe_state(4096);
        let request = crate::serve::JobRequest {
            tools: vec![serde_json::json!({
                "type": "function",
                "function": {"name": "get_weather", "parameters": {"type": "object"}},
            })],
            ..crate::serve::testutil::plain_request(16)
        };
        let error = crate::serve::submit(
            &state,
            request,
            crate::serve::Dialect::OpenAi,
            false,
            qwen3_target(),
            crate::serve::ClientId::default(),
        )
        .err()
        .expect("a toolless dialect refuses tools");
        let crate::serve::SubmitError::Invalid(message) = error else {
            panic!("tools on a toolless dialect must be a request fault");
        };
        assert!(message.contains("tool"), "{message}");
    }

    /// Flint renders its tool format but serve cannot parse a call back out of
    /// a reply, so tools on a Flint target are a request fault until it can.
    #[test]
    fn tools_on_a_flint_target_are_a_bad_request() {
        let (state, _queue) = crate::serve::testutil::probe_state(4096);
        let request = crate::serve::JobRequest {
            tools: vec![serde_json::json!({
                "type": "function",
                "function": {"name": "get_weather", "parameters": {"type": "object"}},
            })],
            ..crate::serve::testutil::plain_request(16)
        };
        let error = crate::serve::submit(
            &state,
            request,
            crate::serve::Dialect::OpenAi,
            false,
            crate::serve::types::Target::official(crate::hub::Model::Flint),
            crate::serve::ClientId::default(),
        )
        .err()
        .expect("tools on Flint are refused");
        let crate::serve::SubmitError::Invalid(message) = error else {
            panic!("tools on Flint must be a request fault");
        };
        assert!(message.contains("tools"), "{message}");
    }

    /// Every Flint chat fixture, sent as an OpenAI request and run through this
    /// module's normalizer for a Flint target, renders to the fixture's bytes,
    /// which `scripts/verify_chat_template_flint.ts` holds to llama-server's
    /// renderer of the template. That covers what the normalizer could change
    /// on the way: a late system message stays in place, a developer message
    /// keeps its role, and consecutive same-role messages stay separate turns.
    #[test]
    fn the_flint_fixtures_render_byte_exact_through_the_normalizer() {
        let file: Value =
            serde_json::from_str(include_str!("../../tests/fixtures/flint-chat.json")).unwrap();
        for case in file["cases"].as_array().unwrap() {
            let request: ChatRequest =
                serde_json::from_value(serde_json::json!({ "messages": case["messages"] }))
                    .unwrap();
            let messages = normalize(&request, ToolsMode::Native, ChatDialect::Flint)
                .unwrap_or_else(|e| panic!("{}: {}", case["name"], message(&e)));
            let opts = crate::chat::ChatOptions {
                tools: case["tools"].as_array().cloned().unwrap_or_default(),
                ..crate::chat::ChatOptions::for_dialect(ChatDialect::Flint)
            };
            assert_eq!(
                crate::chat::build_prompt(&messages, &opts).unwrap(),
                case["expected"].as_str().unwrap(),
                "{}",
                case["name"]
            );
        }
    }

    /// Every Qwen4 chat fixture that renders, sent as an OpenAI request and
    /// run through this module's normalizer and reasoning resolver for the
    /// Qwen4 dialect, renders to the fixture's bytes, which
    /// `scripts/verify_chat_template_qwen4.ts` holds to the vendored template.
    /// That covers what this module could change on the way: a late system
    /// message stays in place, consecutive same-role messages stay separate
    /// turns, tool results become `tool` turns in call order, and the template
    /// kwargs reach the renderer as the options they name.
    #[test]
    fn the_qwen4_fixtures_render_byte_exact_through_the_normalizer() {
        let file: Value =
            serde_json::from_str(include_str!("../../tests/fixtures/qwen4-chat.json")).unwrap();
        let dialect = ChatDialect::Qwen4;
        let mut rendered = 0;
        let mut refused = 0;
        for case in file["cases"].as_array().unwrap() {
            let name = &case["name"];
            let mut kwargs = template_kwargs(case["kwargs"].as_object())
                .unwrap_or_else(|e| panic!("{name}: {}", message(&e)));
            let request: ChatRequest =
                serde_json::from_value(serde_json::json!({ "messages": case["messages"] }))
                    .unwrap();
            let tools = case["tools"].as_array().cloned().unwrap_or_default();
            // What the template raises on is a 400 here, from whichever of the
            // request checks owns that part of the request.
            let checked = check_template_kwargs(&mut kwargs, dialect, "Qwen4-35B-A3B")
                .and_then(|()| check_tool_specs(&tools, dialect))
                .and_then(|()| normalize(&request, ToolsMode::Native, dialect).map(drop));
            if case["raises"].is_string() {
                let error = checked.expect_err("the template raises on this case");
                assert_eq!(error.status, StatusCode::BAD_REQUEST, "{name}");
                refused += 1;
                continue;
            }
            checked.unwrap_or_else(|e| panic!("{name}: {}", message(&e)));
            let (enable_thinking, _, effort) =
                resolve_reasoning(None, &kwargs, &settings(), dialect).unwrap();

            let messages = normalize(&request, ToolsMode::Native, dialect)
                .unwrap_or_else(|e| panic!("{name}: {}", message(&e)));
            let mut opts = crate::chat::ChatOptions {
                tools,
                enable_thinking,
                ..crate::chat::ChatOptions::for_dialect(dialect)
            };
            if let Some(preserve) = kwargs.preserve_thinking {
                opts.preserve_thinking = preserve;
            }
            if let Some(effort) = effort {
                opts.reasoning_effort = effort;
            }
            assert_eq!(
                crate::chat::build_prompt(&messages, &opts).unwrap(),
                case["expected"].as_str().unwrap(),
                "{name}"
            );
            rendered += 1;
        }
        assert!(rendered >= 37, "the fixture corpus shrank to {rendered}");
        assert_eq!(refused, 5, "every raising fixture is refused");
    }

    /// On a Qwen4 target a content part the template would render as media or
    /// raise on is a 400, never a part missing from the user's message; the
    /// older dialects keep dropping a part type they do not know.
    #[test]
    fn a_qwen4_content_part_that_is_not_text_is_refused() {
        let request = |part: &str| -> ChatRequest {
            serde_json::from_str(&format!(
                r#"{{"messages":[{{"role":"user","content":[{{"type":"text","text":"hi"}},{part}]}}]}}"#
            ))
            .unwrap()
        };
        for (part, word) in [
            (
                r#"{"type":"input_audio","input_audio":{"data":"","format":"wav"}}"#,
                "audio",
            ),
            (r#"{"type":"audio_url","audio_url":{"url":"x"}}"#, "audio"),
            (r#"{"type":"video_url","video_url":{"url":"x"}}"#, "image"),
            (r#"{"type":"bogus"}"#, "bogus"),
        ] {
            let error = normalize(&request(part), ToolsMode::Native, ChatDialect::Qwen4)
                .expect_err("a part with no text rendering");
            assert_eq!(error.status, StatusCode::BAD_REQUEST, "{part}");
            assert!(
                message(&error).contains(word),
                "{part}: {}",
                message(&error)
            );
        }
        let kept = normalize(
            &request(r#"{"type":"input_audio"}"#),
            ToolsMode::Native,
            ChatDialect::Qwen36,
        )
        .unwrap();
        assert!(matches!(&kept[..], [Message::User(text)] if text == "hi"));
    }

    /// A tool list entry that is not an object is a 400 on a Qwen4 target,
    /// where the template raises on it.
    #[test]
    fn a_qwen4_tool_that_is_not_an_object_is_refused() {
        for tools in [
            serde_json::json!([42]),
            serde_json::json!(["not-an-object"]),
        ] {
            let tools = tools.as_array().unwrap().clone();
            let error = check_tool_specs(&tools, ChatDialect::Qwen4).unwrap_err();
            assert_eq!(error.status, StatusCode::BAD_REQUEST);
            assert!(message(&error).contains("tool spec"), "{}", message(&error));
            check_tool_specs(&tools, ChatDialect::Qwen36).expect("the 3.6 rule is unchanged");
        }
        let bare = vec![serde_json::json!({"name": "f", "parameters": {}})];
        check_tool_specs(&bare, ChatDialect::Qwen4).expect("a bare schema is wrapped, not refused");
    }

    /// The top-level `reasoning_effort` scale on a Qwen4 target: `high` is the
    /// template's own level there, `medium` has none and takes `high` with its
    /// budget, and the rest land where they do on 3.8.
    #[test]
    fn the_effort_scale_maps_onto_qwen4s_own_levels() {
        let settings = settings();
        let resolve = |effort: &str| {
            resolve_reasoning(Some(effort), &no_kwargs(), &settings, ChatDialect::Qwen4).unwrap()
        };
        assert_eq!(resolve("none"), (false, None, None));
        assert_eq!(
            resolve("minimal"),
            (true, Some(1024), Some(ReasoningEffort::Low))
        );
        assert_eq!(
            resolve("low"),
            (true, Some(4096), Some(ReasoningEffort::Low))
        );
        assert_eq!(
            resolve("medium"),
            (true, Some(16384), Some(ReasoningEffort::High))
        );
        assert_eq!(resolve("high"), (true, None, Some(ReasoningEffort::High)));
        assert_eq!(resolve("xhigh"), (true, None, Some(ReasoningEffort::Xhigh)));
        assert_eq!(resolve("max"), (true, None, Some(ReasoningEffort::Xhigh)));

        // A server-wide default written for 3.8 renders as the nearest level,
        // and silence is the template's own default.
        let mut configured = settings.clone();
        configured.reasoning_effort = Some(ReasoningEffort::Medium);
        assert_eq!(
            resolve_reasoning(None, &no_kwargs(), &configured, ChatDialect::Qwen4).unwrap(),
            (true, None, Some(ReasoningEffort::High))
        );
        assert_eq!(
            resolve_reasoning(None, &no_kwargs(), &settings, ChatDialect::Qwen4).unwrap(),
            (true, None, None)
        );
        // ...and stays inert with thinking off, which that template renders as
        // `off`: an operator default is not a request, so there is no conflict
        // to refuse.
        assert_eq!(
            resolve_reasoning(Some("none"), &no_kwargs(), &configured, ChatDialect::Qwen4).unwrap(),
            (false, None, None)
        );
    }

    /// The effort kwarg is the raw template parameter, so each template takes
    /// its own levels and refuses the rest, and Qwen4's `off` and its two
    /// conflicting pairs are that template's alone.
    #[test]
    fn the_effort_kwarg_is_checked_against_the_targets_template() {
        let check = |body: &str, dialect: ChatDialect| {
            let mut kwargs = template_kwargs(
                serde_json::from_str::<Value>(body)
                    .expect("kwargs parse")
                    .as_object(),
            )
            .expect("kwargs validate");
            check_template_kwargs(&mut kwargs, dialect, "the-model").map(|()| kwargs)
        };
        let refused = |body: &str, dialect: ChatDialect| {
            let error = check(body, dialect).expect_err("must be refused");
            assert_eq!(error.status, StatusCode::BAD_REQUEST);
            message(&error)
        };
        let (q4, q38) = (ChatDialect::Qwen4, ChatDialect::Qwen38);

        for level in ["low", "high", "xhigh"] {
            let kwargs = check(&format!(r#"{{"reasoning_effort":"{level}"}}"#), q4).unwrap();
            assert_eq!(kwargs.reasoning_effort, Some(level.parse().unwrap()));
        }
        let error = refused(r#"{"reasoning_effort":"medium"}"#, q4);
        assert!(
            error.contains("the-model") && error.contains("\"high\""),
            "{error}"
        );
        let error = refused(r#"{"reasoning_effort":"high"}"#, q38);
        assert!(error.contains("\"medium\""), "{error}");

        // `off` is thinking disabled on Qwen4, and nothing anywhere else.
        let off = check(r#"{"reasoning_effort":"off"}"#, q4).unwrap();
        assert_eq!(off.enable_thinking, Some(false));
        assert_eq!(
            resolve_reasoning(None, &off, &settings(), q4).unwrap(),
            (false, None, None)
        );
        check(r#"{"enable_thinking":false,"reasoning_effort":"off"}"#, q4)
            .expect("saying it twice is not a conflict");
        assert!(refused(r#"{"reasoning_effort":"off"}"#, q38).contains("\"off\""));

        // The two pairs the Qwen4 template raises on.
        let error = refused(r#"{"enable_thinking":true,"reasoning_effort":"off"}"#, q4);
        assert!(error.contains("conflicting"), "{error}");
        let error = refused(r#"{"enable_thinking":false,"reasoning_effort":"low"}"#, q4);
        assert!(error.contains("conflicting"), "{error}");
        // 3.8 renders its effort sentence only inside thinking: the same pair
        // there is thinking off with the level dropped.
        let kwargs = check(r#"{"enable_thinking":false,"reasoning_effort":"low"}"#, q38).unwrap();
        assert_eq!(
            resolve_reasoning(None, &kwargs, &settings(), q38).unwrap(),
            (false, None, None)
        );

        // No effort kwarg, nothing to check, on any template.
        check(r#"{"enable_thinking":false}"#, ChatDialect::Qwen36).unwrap();
        for dialect in [ChatDialect::Qwen36, ChatDialect::Qwen3, ChatDialect::Flint] {
            for body in [
                r#"{"reasoning_effort":"low"}"#,
                r#"{"reasoning_effort":"off"}"#,
            ] {
                assert!(refused(body, dialect).contains("top-level"));
            }
        }
    }

    /// The Qwen normalization is unchanged: on a Qwen target a developer
    /// message is a system message, a late one demotes to a user turn, and
    /// consecutive same-role messages merge.
    #[test]
    fn the_qwen_normalization_still_merges_and_demotes() {
        let request = parse(
            r#"{"messages":[
                {"role":"developer","content":"D"},
                {"role":"user","content":"Q1"},
                {"role":"user","content":"Q2"},
                {"role":"system","content":"late"},
                {"role":"developer","content":"later"}]}"#,
        );
        let messages = normalize(&request, ToolsMode::Native, ChatDialect::Qwen38).unwrap();
        assert_eq!(
            crate::serve::testutil::shape(&messages),
            ["system:D", "user:Q1\nQ2\nlate\nlater"]
        );
        let flint = normalize(&request, ToolsMode::Native, ChatDialect::Flint).unwrap();
        assert_eq!(
            crate::serve::testutil::shape(&flint),
            [
                "developer:D",
                "user:Q1",
                "user:Q2",
                "system:late",
                "developer:later"
            ]
        );
    }

    fn target() -> crate::serve::types::Target {
        crate::serve::types::Target::official(crate::hub::Model::Qwen3827B)
    }

    fn prepared(body: &str) -> Prepared {
        prepare(
            parse(body),
            &settings(),
            "laguna-s-2.1",
            target(),
            &crate::serve::testutil::vocab(),
        )
        .expect("request prepares")
    }

    fn rejected(body: &str) -> ApiError {
        prepare(
            parse(body),
            &settings(),
            "laguna-s-2.1",
            target(),
            &crate::serve::testutil::vocab(),
        )
        .err()
        .expect("request is rejected")
    }

    /// The session and agent headers and the body's `user` field ride the job
    /// to the engine, which is the only thing any of them is read for.
    #[test]
    fn the_client_and_session_ids_reach_the_job() {
        let (state, queue) = probe_state(4096);
        let request = parse(
            r#"{"max_tokens":16,"user":"analytics-bot",
                "messages":[{"role":"user","content":"Hi"}]}"#,
        );
        let mut headers = HeaderMap::new();
        headers.insert(
            crate::serve::SESSION_HEADER,
            "9f2ca1b4-0d31-4e77-9a02-7c1f8b6e5d40"
                .parse()
                .expect("a header value"),
        );
        headers.insert(
            crate::serve::AGENT_HEADER,
            "explore-metrics".parse().expect("a header value"),
        );
        let who = client_id(&request, &headers);
        let prepared = prepare(
            request,
            &settings(),
            "laguna-s-2.1",
            target(),
            &crate::serve::testutil::vocab(),
        )
        .expect("request prepares");
        let (_events, _guard) = crate::serve::submit(
            &state,
            prepared.job,
            Dialect::OpenAi,
            false,
            state.default_target,
            who,
        )
        .expect("the job submits");

        let job = generation(try_take(&queue).expect("the job reached the queue").job);
        assert_eq!(job.origin.client.as_deref(), Some("analytics-bot"));
        assert_eq!(
            job.origin.session.as_deref(),
            Some("9f2ca1b4-0d31-4e77-9a02-7c1f8b6e5d40")
        );
        assert_eq!(job.origin.agent.as_deref(), Some("explore-metrics"));

        // A request that names nobody carries nothing.
        let bare = parse(r#"{"max_tokens":16,"messages":[{"role":"user","content":"Hi"}]}"#);
        assert_eq!(client_id(&bare, &HeaderMap::new()), ClientId::default());
    }

    /// A wrongly-typed `user` is accepted and dropped, like `tool_choice` and
    /// every other field this dialect does not understand.
    #[test]
    fn a_user_of_the_wrong_shape_is_accepted_and_dropped() {
        for shape in ["42", "[]", "{}", "null", r#""""#] {
            let body = format!(
                r#"{{"max_tokens":16,"user":{shape},
                    "messages":[{{"role":"user","content":"Hi"}}]}}"#
            );
            let request = parse(&body);
            assert!(
                prepare(
                    request,
                    &settings(),
                    "laguna-s-2.1",
                    target(),
                    &crate::serve::testutil::vocab()
                )
                .is_ok(),
                "user {shape} must not fail the request"
            );
            let request = parse(&body);
            assert_eq!(
                client_id(&request, &HeaderMap::new()).client,
                None,
                "user {shape} names no client"
            );
        }
    }

    fn message(error: &ApiError) -> String {
        error.body["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .to_string()
    }

    /// The tools policies, named so the tool tests state which one they are
    /// about instead of leaning on whichever is currently the default.
    fn tools(mode: ToolsMode) -> ServeSettings {
        ServeSettings {
            tools_mode: mode,
            ..settings()
        }
    }

    /// Prepare under an explicit tools policy.
    fn prepared_with(mode: ToolsMode, body: &str) -> Prepared {
        prepare(
            parse(body),
            &tools(mode),
            "laguna-s-2.1",
            target(),
            &crate::serve::testutil::vocab(),
        )
        .expect("request prepares")
    }

    fn rejected_with(mode: ToolsMode, body: &str) -> ApiError {
        prepare(
            parse(body),
            &tools(mode),
            "laguna-s-2.1",
            target(),
            &crate::serve::testutil::vocab(),
        )
        .err()
        .unwrap_or_else(|| panic!("request is rejected: {body}"))
    }

    fn calls_of(messages: &[Message], index: usize) -> Vec<crate::chat::ToolCall> {
        match &messages[index] {
            Message::Assistant { tool_calls, .. } => tool_calls.clone(),
            other => panic!("message {index} is not an assistant turn: {other:?}"),
        }
    }

    const USER: &str = r#""messages":[{"role":"user","content":"Hi"}]"#;

    /// A full queue answers 429 with a short Retry-After, which openai-node
    /// honours as its backoff; kept under 60 seconds because Claude Code
    /// treats a longer one as fatal.
    #[test]
    fn the_queue_full_answer_is_a_retryable_429() {
        let error = overloaded();
        assert_eq!(error.status, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(error.body["error"]["type"], "rate_limit_error");
        assert_eq!(error.body["error"]["code"], "rate_limit_exceeded");
        assert_eq!(error.headers, vec![("retry-after", "1".to_string())]);
    }

    #[test]
    fn the_current_token_cap_wins_over_the_deprecated_one() {
        let both = prepared(&format!(
            r#"{{"max_completion_tokens":64,"max_tokens":16,{USER}}}"#
        ));
        assert_eq!(both.job.max_tokens, 64);

        let legacy = prepared(&format!(r#"{{"max_tokens":16,{USER}}}"#));
        assert_eq!(legacy.job.max_tokens, 16);

        // Neither: a bounded default, not the whole context window. A client
        // that named no cap did not ask for a 131k-token reply.
        let neither = prepared(&format!(r#"{{{USER}}}"#));
        assert_eq!(neither.job.max_tokens, DEFAULT_MAX_OUTPUT_TOKENS);
        assert!(DEFAULT_MAX_OUTPUT_TOKENS < settings().context_length);
    }

    /// A context window smaller than the default cap bounds it further; the
    /// engine still clamps to what the prompt actually leaves.
    #[test]
    fn the_default_cap_never_exceeds_the_context() {
        let mut settings = settings();
        settings.context_length = 4096;
        let request = prepare(
            parse(&format!(r#"{{{USER}}}"#)),
            &settings,
            "m",
            target(),
            &crate::serve::testutil::vocab(),
        )
        .unwrap();
        assert_eq!(request.job.max_tokens, 4096);
    }

    /// With thinking off by default (`thinking_force = false`), a configured
    /// default budget must not survive into the job: an armed reasoning
    /// schedule with no `<think>` block open would force `</think>` into the
    /// answer — and under a grammar constraint, poison the matcher with a
    /// token outside the mask.
    #[test]
    fn a_disabled_thinking_default_carries_no_budget() {
        let mut settings = settings();
        settings.thinking_force = false;
        settings.thinking_budget = Some(4096);
        let request = prepare(
            parse(&format!(r#"{{{USER}}}"#)),
            &settings,
            "m",
            target(),
            &crate::serve::testutil::vocab(),
        )
        .unwrap();
        assert!(!request.job.enable_thinking);
        assert_eq!(request.job.max_think, None);
    }

    #[test]
    fn an_empty_conversation_is_rejected() {
        let error = rejected(r#"{"messages":[]}"#);
        assert_eq!(error.status, StatusCode::BAD_REQUEST);
        assert_eq!(error.body["error"]["type"], "invalid_request_error");
        assert!(
            message(&error).contains("at least one message"),
            "{}",
            message(&error)
        );
    }

    /// No kwargs on the wire, for the resolver cases that are about the
    /// top-level field alone.
    fn no_kwargs() -> TemplateKwargs {
        TemplateKwargs::default()
    }

    #[test]
    fn reasoning_effort_maps_onto_thinking_budgets_and_template_levels() {
        let settings = settings();
        assert_eq!(
            resolve_reasoning(Some("none"), &no_kwargs(), &settings, ChatDialect::Qwen38).unwrap(),
            (false, None, None)
        );
        // minimal/high/max are not template levels: each maps to the nearest
        // official one, the way llama.cpp would not (it raises in the template).
        assert_eq!(
            resolve_reasoning(
                Some("minimal"),
                &no_kwargs(),
                &settings,
                ChatDialect::Qwen38
            )
            .unwrap(),
            (true, Some(1024), Some(ReasoningEffort::Low))
        );
        assert_eq!(
            resolve_reasoning(Some("low"), &no_kwargs(), &settings, ChatDialect::Qwen38).unwrap(),
            (true, Some(4096), Some(ReasoningEffort::Low))
        );
        assert_eq!(
            resolve_reasoning(Some("medium"), &no_kwargs(), &settings, ChatDialect::Qwen38)
                .unwrap(),
            (true, Some(16384), Some(ReasoningEffort::Medium))
        );
        for uncapped in ["high", "xhigh", "max"] {
            assert_eq!(
                resolve_reasoning(Some(uncapped), &no_kwargs(), &settings, ChatDialect::Qwen38)
                    .unwrap(),
                (true, None, Some(ReasoningEffort::Xhigh))
            );
        }
        // Absent: the server's configuration decides, and with no configured
        // effort the template's own default level stands (None).
        assert_eq!(
            resolve_reasoning(None, &no_kwargs(), &settings, ChatDialect::Qwen38).unwrap(),
            (true, None, None)
        );
        let mut configured = settings.clone();
        configured.reasoning_effort = Some(ReasoningEffort::Low);
        assert_eq!(
            resolve_reasoning(None, &no_kwargs(), &configured, ChatDialect::Qwen38).unwrap(),
            (true, None, Some(ReasoningEffort::Low))
        );
        // ...but an explicit request level beats the configured one.
        assert_eq!(
            resolve_reasoning(
                Some("medium"),
                &no_kwargs(),
                &configured,
                ChatDialect::Qwen38
            )
            .unwrap(),
            (true, Some(16384), Some(ReasoningEffort::Medium))
        );
        let mut off = settings.clone();
        off.thinking_force = false;
        assert_eq!(
            resolve_reasoning(None, &no_kwargs(), &off, ChatDialect::Qwen38).unwrap(),
            (false, None, None)
        );

        let error = resolve_reasoning(
            Some("gigantic"),
            &no_kwargs(),
            &settings,
            ChatDialect::Qwen38,
        )
        .unwrap_err();
        assert_eq!(error.status, StatusCode::BAD_REQUEST);
        assert!(
            message(&error).contains("reasoning_effort"),
            "{}",
            message(&error)
        );
    }

    /// `chat_template_kwargs` carries the raw template parameters:
    /// `enable_thinking: false` behaves exactly like `reasoning_effort: "none"`
    /// (thinking off, no budget), the kwarg effort takes only the template's
    /// own three levels, and the top-level field wins over the kwarg —
    /// llama.cpp's precedence.
    #[test]
    fn template_kwargs_resolve_with_top_level_precedence() {
        let settings = settings();
        let kwargs = |body: &str| {
            template_kwargs(Some(
                serde_json::from_str::<Value>(body)
                    .expect("kwargs parse")
                    .as_object()
                    .expect("kwargs are an object"),
            ))
            .expect("kwargs validate")
        };

        assert_eq!(
            resolve_reasoning(
                None,
                &kwargs(r#"{"enable_thinking":false}"#),
                &settings,
                ChatDialect::Qwen38
            )
            .unwrap(),
            (false, None, None)
        );
        // An explicit true forces thinking on even with the server default off.
        let mut off = settings.clone();
        off.thinking_force = false;
        assert_eq!(
            resolve_reasoning(
                None,
                &kwargs(r#"{"enable_thinking":true}"#),
                &off,
                ChatDialect::Qwen38
            )
            .unwrap(),
            (true, off.thinking_budget, None)
        );
        // The kwarg effort is the raw template parameter, no budget attached.
        assert_eq!(
            resolve_reasoning(
                None,
                &kwargs(r#"{"reasoning_effort":"low"}"#),
                &settings,
                ChatDialect::Qwen38
            )
            .unwrap(),
            (true, settings.thinking_budget, Some(ReasoningEffort::Low))
        );
        // ...and it beats the server-wide configured level.
        let mut configured = settings.clone();
        configured.reasoning_effort = Some(ReasoningEffort::Xhigh);
        assert_eq!(
            resolve_reasoning(
                None,
                &kwargs(r#"{"reasoning_effort":"low"}"#),
                &configured,
                ChatDialect::Qwen38
            )
            .unwrap(),
            (true, configured.thinking_budget, Some(ReasoningEffort::Low))
        );
        // The top-level field wins over the kwarg, for both the thinking
        // switch and the level.
        assert_eq!(
            resolve_reasoning(
                Some("medium"),
                &kwargs(r#"{"enable_thinking":false,"reasoning_effort":"low"}"#),
                &settings,
                ChatDialect::Qwen38
            )
            .unwrap(),
            (true, Some(16384), Some(ReasoningEffort::Medium))
        );
        assert_eq!(
            resolve_reasoning(
                Some("none"),
                &kwargs(r#"{"reasoning_effort":"low"}"#),
                &settings,
                ChatDialect::Qwen38
            )
            .unwrap(),
            (false, None, None)
        );
    }

    /// This server never silently drops a template kwarg, unlike its sampling
    /// passthroughs: an unknown key, a wrong type, or an effort outside the
    /// template's three levels is a 400 naming the offender.
    #[test]
    fn bad_template_kwargs_are_refused_rather_than_dropped() {
        let reject = |body: &str| {
            let error = rejected(&format!(r#"{{"chat_template_kwargs":{body},{USER}}}"#));
            assert_eq!(error.status, StatusCode::BAD_REQUEST);
            message(&error)
        };
        assert!(reject(r#"{"add_generation_prompt":true}"#).contains("add_generation_prompt"));
        assert!(reject(r#"{"enable_thinking":"yes"}"#).contains("enable_thinking"));
        assert!(reject(r#"{"preserve_thinking":1}"#).contains("preserve_thinking"));
        assert!(reject(r#"{"reasoning_effort":3}"#).contains("reasoning_effort"));
        // The kwarg is the raw template parameter: the top-level field's wider
        // scale ("none"/"minimal"/"max") is not valid here, and neither is a
        // level that belongs to another template ("high" and "off" are
        // Qwen4's, and the default target renders 3.8's).
        assert!(reject(r#"{"reasoning_effort":"max"}"#).contains("reasoning_effort"));
        assert!(reject(r#"{"reasoning_effort":"high"}"#).contains("\"medium\""));
        assert!(reject(r#"{"reasoning_effort":"off"}"#).contains("enable_thinking false"));

        // The valid shape reaches the job: the kwarg preserve and effort ride
        // it to the renderer.
        let request = prepared(&format!(
            r#"{{"chat_template_kwargs":{{"preserve_thinking":false,"reasoning_effort":"low"}},{USER}}}"#
        ));
        assert_eq!(request.job.preserve_thinking, Some(false));
        assert_eq!(request.job.reasoning_effort, Some(ReasoningEffort::Low));
        // Absent kwargs leave both at the template's defaults.
        let plain = prepared(&format!(r#"{{{USER}}}"#));
        assert_eq!(plain.job.preserve_thinking, None);
        assert_eq!(plain.job.reasoning_effort, None);
    }

    /// The effort kwarg is the raw template parameter, and only the 3.8
    /// template defines it: on a resolved 3.6 target it is a 400 naming the
    /// model and pointing at the top-level field, not a silent no-op — the
    /// same rule as the CLI's --reasoning-effort startup error. The top-level
    /// field keeps its budget semantics on 3.6, the other two kwargs are real
    /// 3.6 template parameters, and a server-wide configured effort is an
    /// operator default that stays inert-but-legal there.
    #[test]
    fn a_template_effort_kwarg_on_a_36_target_is_refused() {
        let q36 = crate::serve::types::Target::official(crate::hub::Model::Qwen27B);
        let error = prepare(
            parse(&format!(
                r#"{{"model":"Qwen3.6-27B","chat_template_kwargs":{{"reasoning_effort":"low"}},{USER}}}"#
            )),
            &settings(),
            "laguna-s-2.1",
            q36,
        &crate::serve::testutil::vocab(),
        )
        .err()
        .expect("a 3.6 target refuses the effort kwarg");
        assert_eq!(error.status, StatusCode::BAD_REQUEST);
        assert!(
            message(&error).contains("Qwen3.6-27B"),
            "{}",
            message(&error)
        );
        assert!(message(&error).contains("top-level"), "{}", message(&error));

        // The same kwarg on the 3.8 target (the helper default) prepares.
        let request = prepared(&format!(
            r#"{{"chat_template_kwargs":{{"reasoning_effort":"low"}},{USER}}}"#
        ));
        assert_eq!(request.job.reasoning_effort, Some(ReasoningEffort::Low));

        // The top-level field is the budget control and stays accepted on 3.6.
        let request = prepare(
            parse(&format!(r#"{{"reasoning_effort":"low",{USER}}}"#)),
            &settings(),
            "laguna-s-2.1",
            q36,
            &crate::serve::testutil::vocab(),
        )
        .expect("the top-level field prepares on 3.6");
        assert_eq!(request.job.max_think, Some(EFFORT_LOW));

        // The two boolean kwargs are 3.6 template parameters and stay accepted.
        let request = prepare(
            parse(&format!(
                r#"{{"chat_template_kwargs":{{"enable_thinking":false,"preserve_thinking":true}},{USER}}}"#
            )),
            &settings(),
            "laguna-s-2.1",
            q36,
        &crate::serve::testutil::vocab(),
        )
        .expect("the boolean kwargs prepare on 3.6");
        assert!(!request.job.enable_thinking);
        assert_eq!(request.job.preserve_thinking, Some(true));

        // A server-wide effort default is not a request naming one.
        let mut configured = settings();
        configured.reasoning_effort = Some(ReasoningEffort::Low);
        let request = prepare(
            parse(&format!(r#"{{{USER}}}"#)),
            &configured,
            "m",
            q36,
            &crate::serve::testutil::vocab(),
        )
        .expect("a configured default prepares on 3.6");
        assert_eq!(request.job.reasoning_effort, Some(ReasoningEffort::Low));
    }

    /// Sampling resolves request over server config over the model card's
    /// mode-keyed recommendation: a thinking request defaults to 1.0/20/0.95,
    /// a non-thinking one ("none", or a kwarg opt-out) to 0.7/20/0.80, and an
    /// explicit request or server value beats both.
    #[test]
    fn sampling_defaults_follow_the_resolved_thinking_mode() {
        let thinking = prepared(&format!(r#"{{{USER}}}"#));
        assert!(thinking.job.enable_thinking);
        assert_eq!(thinking.job.sampling.temperature, 1.0);
        assert_eq!(thinking.job.sampling.top_k, 20);
        assert_eq!(thinking.job.sampling.top_p, 0.95);

        let instruct = prepared(&format!(r#"{{"reasoning_effort":"none",{USER}}}"#));
        assert!(!instruct.job.enable_thinking);
        assert_eq!(instruct.job.sampling.temperature, 0.7);
        assert_eq!(instruct.job.sampling.top_k, 20);
        assert_eq!(instruct.job.sampling.top_p, 0.80);

        // A kwarg opt-out is the same mode switch.
        let via_kwarg = prepared(&format!(
            r#"{{"chat_template_kwargs":{{"enable_thinking":false}},{USER}}}"#
        ));
        assert_eq!(via_kwarg.job.sampling.temperature, 0.7);
        assert_eq!(via_kwarg.job.sampling.top_p, 0.80);

        // Server config beats the mode default; the request beats both.
        let mut pinned = settings();
        pinned.temperature = Some(0.5);
        let configured = prepare(
            parse(&format!(r#"{{"reasoning_effort":"none",{USER}}}"#)),
            &pinned,
            "m",
            target(),
            &crate::serve::testutil::vocab(),
        )
        .unwrap();
        assert_eq!(configured.job.sampling.temperature, 0.5);
        assert_eq!(
            configured.job.sampling.top_p, 0.80,
            "unpinned keys keep the mode default"
        );
        let explicit = prepare(
            parse(&format!(
                r#"{{"temperature":0.2,"reasoning_effort":"none",{USER}}}"#
            )),
            &pinned,
            "m",
            target(),
            &crate::serve::testutil::vocab(),
        )
        .unwrap();
        assert_eq!(explicit.job.sampling.temperature, 0.2);
    }

    /// An effort level whose budget does not fit the reply is lowered to one
    /// that does, or dropped for uncapped reasoning — the request still has to
    /// generate, since nothing about it was invalid.
    #[test]
    fn a_reasoning_budget_is_degraded_to_fit_the_reply() {
        // Room for the level's own budget: honored exactly.
        let request = prepared(&format!(
            r#"{{"max_completion_tokens":32768,"reasoning_effort":"medium",{USER}}}"#
        ));
        assert_eq!(request.job.max_think, Some(EFFORT_MEDIUM));

        // Not enough room: lowered, but still a ceiling.
        let request = prepared(&format!(
            r#"{{"max_completion_tokens":4096,"reasoning_effort":"medium",{USER}}}"#
        ));
        let lowered = request
            .job
            .max_think
            .expect("a 4096-token reply has room for some ceiling");
        assert!(lowered < EFFORT_MEDIUM, "{lowered}");
        assert_eq!(feasible_think_budget(EFFORT_MEDIUM, 4096), Some(lowered));

        // A reply too short for any expressible ceiling reasons uncapped rather
        // than failing at decode time.
        let request = prepared(&format!(
            r#"{{"max_completion_tokens":100,"reasoning_effort":"minimal",{USER}}}"#
        ));
        assert!(request.job.enable_thinking);
        assert_eq!(request.job.max_think, None);
    }

    #[test]
    fn anything_but_exactly_one_choice_is_rejected() {
        let error = rejected(&format!(r#"{{"n":2,{USER}}}"#));
        assert_eq!(error.status, StatusCode::BAD_REQUEST);
        assert!(
            message(&error).contains("one choice"),
            "{}",
            message(&error)
        );
        // Zero choices is no more servable than several.
        let error = rejected(&format!(r#"{{"n":0,{USER}}}"#));
        assert_eq!(error.status, StatusCode::BAD_REQUEST);
        assert_eq!(
            prepared(&format!(r#"{{"n":1,{USER}}}"#)).job.max_tokens,
            DEFAULT_MAX_OUTPUT_TOKENS
        );
    }

    #[test]
    fn tool_definitions_are_rejected_but_an_empty_list_is_not() {
        let rejecting = tools(ToolsMode::Reject);
        let reject = |body: &str| {
            prepare(
                parse(body),
                &rejecting,
                "laguna-s-2.1",
                target(),
                &crate::serve::testutil::vocab(),
            )
            .err()
            .unwrap_or_else(|| panic!("reject mode refuses {body}"))
        };

        let error = reject(&format!(
            r#"{{"tools":[{{"type":"function","function":{{"name":"f"}}}}],{USER}}}"#
        ));
        assert!(message(&error).contains("tool use"), "{}", message(&error));
        // A `tool_choice` that insists on a call is a tools request too: a reply
        // with no call in it is not what was asked for.
        let error = reject(&format!(r#"{{"tool_choice":"required",{USER}}}"#));
        assert!(message(&error).contains("tool use"), "{}", message(&error));

        // The forms that leave the model free not to call anything pass, since
        // not calling anything is exactly what it does.
        for body in [
            format!(r#"{{"tools":[],{USER}}}"#),
            format!(r#"{{"tool_choice":"auto",{USER}}}"#),
            format!(r#"{{"tool_choice":"none",{USER}}}"#),
        ] {
            let request = prepare(
                parse(&body),
                &rejecting,
                "laguna-s-2.1",
                target(),
                &crate::serve::testutil::vocab(),
            )
            .unwrap_or_else(|_| panic!("reject mode accepts {body}"));
            assert_eq!(shape(&request.job.messages), vec!["user:Hi"]);
            assert!(request.job.tools.is_empty());
        }
    }

    /// Strip mode answers a tools-bearing request exactly as if the tool
    /// parameters had never been sent: same conversation, same generation
    /// settings. The model simply never calls a tool.
    #[test]
    fn strip_mode_answers_a_tools_request_as_if_it_had_none() {
        let stripping = tools(ToolsMode::Strip);
        let stripped = prepare(
            parse(&format!(
                r#"{{"tools":[{{"type":"function","function":{{"name":"f"}}}}],
                    "tool_choice":"required",{USER}}}"#
            )),
            &stripping,
            "laguna-s-2.1",
            target(),
            &crate::serve::testutil::vocab(),
        )
        .expect("strip mode accepts tool definitions");
        let toolless = prepare(
            parse(&format!(r#"{{{USER}}}"#)),
            &stripping,
            "laguna-s-2.1",
            target(),
            &crate::serve::testutil::vocab(),
        )
        .expect("a request with no tools prepares");

        assert_eq!(shape(&stripped.job.messages), vec!["user:Hi"]);
        assert_eq!(shape(&stripped.job.messages), shape(&toolless.job.messages));
        assert_eq!(stripped.job.max_tokens, toolless.job.max_tokens);
        assert_eq!(stripped.job.enable_thinking, toolless.job.enable_thinking);
        assert_eq!(stripped.job.max_think, toolless.job.max_think);
        assert_eq!(stripped.job.stop_sequences, toolless.job.stop_sequences);
        assert_eq!(
            stripped.job.sampling.temperature,
            toolless.job.sampling.temperature
        );
        assert_eq!(stripped.job.sampling.top_k, toolless.job.sampling.top_k);
        assert_eq!(stripped.job.sampling.top_p, toolless.job.sampling.top_p);
        assert_eq!(stripped.job.sampling.seed, toolless.job.sampling.seed);
        assert_eq!(stripped.model, toolless.model);
        assert!(stripped.job.tools.is_empty());
    }

    /// A conversation the debug modes can still render byte-for-byte the way
    /// they did before this server rendered tools at all: no calls in it, and
    /// the reasoning the client echoed back dropped from every turn.
    #[test]
    fn the_debug_modes_render_a_conversation_as_they_did_before_tools() {
        const REPLAYED: &str = r#"{"messages":[
            {"role":"user","content":"first"},
            {"role":"assistant","content":"answered","reasoning_content":"old"},
            {"role":"user","content":"second"},
            {"role":"assistant","content":"again","reasoning_content":"fresh"},
            {"role":"tool","content":"result"}]}"#;
        // The same conversation as a client that never sent reasoning at all.
        const PLAIN: &str = r#"{"messages":[
            {"role":"user","content":"first"},
            {"role":"assistant","content":"answered"},
            {"role":"user","content":"second"},
            {"role":"assistant","content":"again"},
            {"role":"tool","content":"result"}]}"#;

        for mode in [ToolsMode::Reject, ToolsMode::Strip] {
            let replayed = prepared_with(mode, REPLAYED);
            let plain = prepared_with(mode, PLAIN);
            assert_eq!(shape(&replayed.job.messages), shape(&plain.job.messages));
            assert!(
                !shape(&replayed.job.messages)
                    .iter()
                    .any(|turn| turn.contains("think:")),
                "{:?}",
                shape(&replayed.job.messages)
            );
        }

        // Native passes every turn's reasoning through; the renderer's dialect
        // decides which turns actually render it.
        let native = prepared_with(ToolsMode::Native, REPLAYED);
        assert!(shape(&native.job.messages).contains(&"assistant:answered|think:old".to_string()));
        assert!(shape(&native.job.messages).contains(&"assistant:again|think:fresh".to_string()));
    }

    /// A history that already contains a call cannot be answered as if tools did
    /// not exist: dropping the calls would leave the results answering nothing.
    #[test]
    fn the_debug_modes_refuse_a_conversation_that_already_called_a_tool() {
        const CALLED: &str = r#"{"messages":[
            {"role":"user","content":"weather?"},
            {"role":"assistant","content":null,"tool_calls":[
                {"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"c1","content":"sunny"}]}"#;
        for mode in [ToolsMode::Reject, ToolsMode::Strip] {
            let error = rejected_with(mode, CALLED);
            assert_eq!(error.status, StatusCode::BAD_REQUEST);
            assert!(
                message(&error).contains("tool calls"),
                "{}",
                message(&error)
            );
        }
        // Native renders it.
        let native = prepared_with(ToolsMode::Native, CALLED);
        assert_eq!(calls_of(&native.job.messages, 1).len(), 1);
    }

    const WEATHER: &str = r#"{"type":"function","function":{"name":"get_weather",
        "description":"Look up the weather","parameters":{"type":"object",
        "properties":{"city":{"type":"string"}},"required":["city"]}}}"#;
    const CLOCK: &str = r#"{"type":"function","function":{"name":"now",
        "parameters":{"type":"object","properties":{}}}}"#;

    /// Native mode is the one that actually serves tools: the definitions reach
    /// the job untouched, since the prompt renders and the engine parses
    /// against this exact shape.
    #[test]
    fn native_mode_passes_the_tool_definitions_through_verbatim() {
        let request = prepared_with(
            ToolsMode::Native,
            &format!(r#"{{"tools":[{WEATHER}],"parallel_tool_calls":true,{USER}}}"#),
        );
        assert_eq!(request.job.tools.len(), 1);
        assert_eq!(
            request.job.tools[0],
            serde_json::from_str::<Value>(WEATHER).unwrap()
        );

        // An empty list is how several harnesses spell "no tools".
        let empty = prepared_with(ToolsMode::Native, &format!(r#"{{"tools":[],{USER}}}"#));
        assert!(empty.job.tools.is_empty());
    }

    /// `tool_choice` says whether a call is permitted, required, or forbidden.
    /// Only the first two can be honored: nothing here constrains decoding, so a
    /// required call would be a promise this server cannot keep.
    #[test]
    fn tool_choice_none_drops_the_tools_and_a_required_call_is_refused() {
        let allowed = prepared_with(
            ToolsMode::Native,
            &format!(r#"{{"tools":[{WEATHER}],"tool_choice":"auto",{USER}}}"#),
        );
        assert_eq!(allowed.job.tools.len(), 1);

        let forbidden = prepared_with(
            ToolsMode::Native,
            &format!(r#"{{"tools":[{WEATHER}],"tool_choice":"none",{USER}}}"#),
        );
        assert!(forbidden.job.tools.is_empty());
        assert_eq!(shape(&forbidden.job.messages), vec!["user:Hi"]);

        for choice in [
            r#""required""#,
            r#"{"type":"function","function":{"name":"get_weather"}}"#,
        ] {
            let error = rejected_with(
                ToolsMode::Native,
                &format!(r#"{{"tools":[{WEATHER}],"tool_choice":{choice},{USER}}}"#),
            );
            assert_eq!(error.status, StatusCode::BAD_REQUEST);
            assert!(
                message(&error).contains("tool_choice"),
                "{}",
                message(&error)
            );
        }
    }

    /// The object spellings: the ones Anthropic's clients use, the named
    /// function, and the newer `allowed_tools` list whose `mode` says whether a
    /// call is required. Anything unreadable is refused rather than guessed at.
    #[test]
    fn tool_choice_is_read_in_every_spelling() {
        let permitted = |choice: &str| {
            prepared_with(
                ToolsMode::Native,
                &format!(r#"{{"tools":[{WEATHER}],"tool_choice":{choice},{USER}}}"#),
            )
            .job
            .tools
            .len()
        };
        for choice in [
            r#""auto""#,
            r#"{"type":"auto"}"#,
            r#"{"type":"allowed_tools","mode":"auto","tools":[{"type":"function","function":{"name":"get_weather"}}]}"#,
        ] {
            assert_eq!(permitted(choice), 1, "{choice}");
        }
        for choice in [r#""none""#, r#"{"type":"none"}"#] {
            assert_eq!(permitted(choice), 0, "{choice}");
        }

        // Required in any spelling: refused for the same reason.
        for choice in [
            r#""required""#,
            r#"{"type":"function","function":{"name":"get_weather"}}"#,
            r#"{"type":"allowed_tools","mode":"required","tools":[]}"#,
        ] {
            let error = rejected_with(
                ToolsMode::Native,
                &format!(r#"{{"tools":[{WEATHER}],"tool_choice":{choice},{USER}}}"#),
            );
            assert!(
                message(&error).contains("cannot guarantee"),
                "{choice}: {}",
                message(&error)
            );
        }

        // Unreadable: named as unknown rather than silently treated as auto.
        for choice in [r#""banana""#, r#"{"type":"banana"}"#, "7"] {
            let error = rejected_with(
                ToolsMode::Native,
                &format!(r#"{{"tools":[{WEATHER}],"tool_choice":{choice},{USER}}}"#),
            );
            assert!(
                message(&error).contains("unknown tool_choice"),
                "{choice}: {}",
                message(&error)
            );
        }
    }

    /// `allowed_tools` narrows which functions the model may call. The prompt
    /// is the only place that narrowing can happen here — a tool the model is
    /// never shown is one it cannot call — so the job carries the intersection,
    /// and a narrowing that leaves nothing behind carries no tools at all.
    #[test]
    fn allowed_tools_narrows_the_declarations_to_the_named_functions() {
        let names = |tools: &[Value]| -> Vec<String> {
            tools
                .iter()
                .map(|tool| tool["function"]["name"].as_str().unwrap().to_string())
                .collect()
        };
        let narrowed = |allowed: &str| {
            prepared_with(
                ToolsMode::Native,
                &format!(
                    r#"{{"tools":[{WEATHER},{CLOCK}],
                        "tool_choice":{{"type":"allowed_tools","mode":"auto","tools":[{allowed}]}},
                        {USER}}}"#
                ),
            )
            .job
            .tools
        };

        assert_eq!(
            names(&narrowed(
                r#"{"type":"function","function":{"name":"now"}}"#
            )),
            vec!["now"]
        );
        // The bare spelling names a function just as unambiguously.
        assert_eq!(
            names(&narrowed(r#"{"name":"get_weather"}"#)),
            vec!["get_weather"]
        );
        assert_eq!(
            names(&narrowed(
                r#"{"name":"now"},{"type":"function","function":{"name":"get_weather"}}"#
            ))
            .len(),
            2
        );
        // A name no declaration answers to narrows to nothing that exists.
        assert!(narrowed(r#"{"name":"nonexistent"}"#).is_empty());
        assert!(narrowed("").is_empty());
    }

    /// This API pairs a result with its call by id; the template pairs them by
    /// position. A client that answers the calls in whatever order they
    /// completed gets them put back into call order.
    #[test]
    fn tool_results_are_reordered_onto_their_calls() {
        const CALLS: &str = r#"
            {"role":"user","content":"weather?"},
            {"role":"assistant","content":null,"tool_calls":[
                {"id":"a","type":"function","function":{"name":"first","arguments":"{}"}},
                {"id":"b","type":"function","function":{"name":"second","arguments":"{}"}}]}"#;

        // Answered out of order: the ids resolve, so the run is sorted.
        let sorted = prepared_with(
            ToolsMode::Native,
            &format!(
                r#"{{"messages":[{CALLS},
                    {{"role":"tool","tool_call_id":"b","content":"B"}},
                    {{"role":"tool","tool_call_id":"a","content":"A"}}]}}"#
            ),
        );
        assert_eq!(
            shape(&sorted.job.messages),
            vec!["user:weather?", "assistant:", "tool:A", "tool:B"]
        );

        // An id that names no call, and a result carrying no id at all: the
        // client's own order is kept rather than a partial reordering.
        for run in [
            r#"{"role":"tool","tool_call_id":"b","content":"B"},
               {"role":"tool","tool_call_id":"zzz","content":"A"}"#,
            r#"{"role":"tool","tool_call_id":"b","content":"B"},
               {"role":"tool","content":"A"}"#,
            // The same call answered twice resolves, but not to distinct calls.
            r#"{"role":"tool","tool_call_id":"b","content":"B"},
               {"role":"tool","tool_call_id":"b","content":"A"}"#,
        ] {
            let kept = prepared_with(
                ToolsMode::Native,
                &format!(r#"{{"messages":[{CALLS},{run}]}}"#),
            );
            assert_eq!(
                shape(&kept.job.messages),
                vec!["user:weather?", "assistant:", "tool:B", "tool:A"],
                "{run}"
            );
        }
    }

    /// Merging two turns of the same role is a join, not a concatenation with a
    /// blank line: an empty message contributes nothing, since a stray newline
    /// would change the tokens the model sees.
    #[test]
    fn merging_same_role_turns_never_introduces_a_blank_line() {
        let request = prepared_with(
            ToolsMode::Native,
            r#"{"messages":[
                {"role":"user","content":"a"},
                {"role":"user","content":""},
                {"role":"user","content":"b"},
                {"role":"assistant","content":"","reasoning_content":"why"},
                {"role":"assistant","content":"answer","reasoning_content":"more"}]}"#,
        );
        assert_eq!(
            shape(&request.job.messages),
            vec!["user:a\nb", "assistant:answer|think:why\nmore"]
        );
    }

    /// The calls an assistant turn made are replayed into the conversation with
    /// their arguments in the client's key order and their JSON types intact —
    /// the template renders strings raw and everything else as JSON.
    #[test]
    fn assistant_tool_calls_are_replayed_in_order() {
        let request = prepared_with(
            ToolsMode::Native,
            r#"{"messages":[
                {"role":"user","content":"weather?"},
                {"role":"assistant","content":null,"tool_calls":[
                    {"id":"call_00000001","type":"function","function":{
                        "name":"get_weather",
                        "arguments":"{\"city\":\"Oslo\",\"days\":3,\"units\":{\"temp\":\"C\"}}"}},
                    {"id":"call_00000002","type":"function","function":{
                        "name":"now","arguments":""}}]},
                {"role":"tool","tool_call_id":"call_00000001","content":"sunny"},
                {"role":"tool","tool_call_id":"call_00000002","content":"14:00"}]}"#,
        );
        assert_eq!(
            shape(&request.job.messages),
            vec!["user:weather?", "assistant:", "tool:sunny", "tool:14:00"]
        );

        let calls = calls_of(&request.job.messages, 1);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(
            calls[0].arguments,
            vec![
                ("city".to_string(), json!("Oslo")),
                ("days".to_string(), json!(3)),
                ("units".to_string(), json!({"temp": "C"})),
            ]
        );
        // An empty argument string is a call with no arguments, not a fault.
        assert_eq!(calls[1].name, "now");
        assert!(calls[1].arguments.is_empty());
    }

    /// The arguments arrive as a JSON *string*, so the client, not the model, is
    /// at fault when they do not parse into an object.
    #[test]
    fn tool_call_arguments_that_are_not_a_json_object_are_a_request_fault() {
        for arguments in [r#""{oops""#, r#""[1,2]""#, r#""\"text\"""#, "42"] {
            let error = rejected_with(
                ToolsMode::Native,
                &format!(
                    r#"{{"messages":[{{"role":"assistant","tool_calls":[
                        {{"function":{{"name":"f","arguments":{arguments}}}}}]}}]}}"#
                ),
            );
            assert_eq!(error.status, StatusCode::BAD_REQUEST);
            assert!(
                message(&error).contains("arguments"),
                "{arguments}: {}",
                message(&error)
            );
        }

        let unnamed = rejected_with(
            ToolsMode::Native,
            r#"{"messages":[{"role":"assistant","tool_calls":[{"function":{"arguments":"{}"}}]}]}"#,
        );
        assert!(message(&unnamed).contains("name"), "{}", message(&unnamed));

        // The object spelled inline is not this API's encoding, but it is
        // unambiguous, so it is understood rather than refused.
        let inline = prepared_with(
            ToolsMode::Native,
            r#"{"messages":[{"role":"assistant","tool_calls":[
                {"function":{"name":"f","arguments":{"city":"Oslo"}}}]}]}"#,
        );
        assert_eq!(
            calls_of(&inline.job.messages, 0)[0].arguments,
            vec![("city".to_string(), json!("Oslo"))]
        );
    }

    /// Reasoning is replayed for the turns since the last user message — the
    /// thinking behind the calls still being resolved — and dropped for
    /// everything the user has already answered.
    /// Native mode passes every assistant turn's reasoning to the renderer,
    /// superseded turns included: which turns render it is the template
    /// dialect's decision (3.6 drops pre-last-query reasoning, 3.8's
    /// `preserve_thinking` default keeps it), and normalization dropping any
    /// of it would overrule the template.
    #[test]
    fn reasoning_is_passed_through_on_every_assistant_turn() {
        let request = prepared_with(
            ToolsMode::Native,
            r#"{"messages":[
                {"role":"user","content":"first"},
                {"role":"assistant","content":"old","reasoning_content":"stale"},
                {"role":"user","content":"second"},
                {"role":"assistant","content":null,"reasoning_content":"fresh",
                 "tool_calls":[{"function":{"name":"f","arguments":"{}"}}]},
                {"role":"tool","content":"result"}]}"#,
        );
        assert_eq!(
            shape(&request.job.messages),
            vec![
                "user:first",
                "assistant:old|think:stale",
                "user:second",
                "assistant:|think:fresh",
                "tool:result"
            ]
        );
    }

    /// The retention rule, end to end: the same normalized history rendered
    /// under each dialect. 3.6 drops pre-last-query reasoning (the superseded
    /// turn shows its answer alone); 3.8's `preserve_thinking` default keeps
    /// every turn's; and the kwarg turns the 3.6 default around, which is
    /// exactly what normalization stripping the history would have made
    /// impossible.
    #[test]
    fn the_renderer_dialect_decides_which_replayed_reasoning_survives() {
        const HISTORY: &str = r#""messages":[
            {"role":"user","content":"first"},
            {"role":"assistant","content":"answered","reasoning_content":"stale"},
            {"role":"user","content":"second"}]"#;
        let job = prepared_with(ToolsMode::Native, &format!(r#"{{{HISTORY}}}"#)).job;
        let q36 = render(&job, crate::chat::ChatDialect::Qwen36);
        assert!(!q36.contains("stale"), "{q36}");
        let q38 = render(&job, crate::chat::ChatDialect::Qwen38);
        assert!(q38.contains("stale"), "{q38}");

        // preserve_thinking: true keeps the superseded reasoning on 3.6 too.
        let job = prepared_with(
            ToolsMode::Native,
            &format!(r#"{{"chat_template_kwargs":{{"preserve_thinking":true}},{HISTORY}}}"#),
        )
        .job;
        assert_eq!(job.preserve_thinking, Some(true));
        let q36 = render(&job, crate::chat::ChatDialect::Qwen36);
        assert!(q36.contains("stale"), "{q36}");
    }

    /// A history that opens on an assistant turn keeps that turn's reasoning
    /// like any other.
    #[test]
    fn reasoning_survives_a_conversation_with_no_user_message() {
        let request = prepared_with(
            ToolsMode::Native,
            r#"{"messages":[{"role":"assistant","content":"a","reasoning_content":"why"}]}"#,
        );
        assert_eq!(shape(&request.job.messages), vec!["assistant:a|think:why"]);
    }

    #[test]
    fn response_format_compiles_into_a_grammar() {
        // Plain text and an absent format constrain nothing.
        let text = prepared(&format!(
            r#"{{"response_format":{{"type":"text"}},{USER}}}"#
        ));
        assert!(text.job.grammar.is_none());
        assert!(prepared(&format!(r#"{{{USER}}}"#)).job.grammar.is_none());
        // json_object needs no schema; json_schema carries one.
        let object = prepared(&format!(
            r#"{{"response_format":{{"type":"json_object"}},{USER}}}"#
        ));
        assert!(object.job.grammar.is_some());
        let schema = prepared(&format!(
            r#"{{"response_format":{{"type":"json_schema","json_schema":{{"name":"x","strict":true,
                "schema":{{"type":"object","properties":{{"a":{{"type":"string"}}}},
                "required":["a"],"additionalProperties":false}}}}}},{USER}}}"#
        ));
        assert!(schema.job.grammar.is_some());
    }

    #[test]
    fn bad_response_formats_are_rejected() {
        // A json_schema request without the schema itself.
        let error = rejected(&format!(
            r#"{{"response_format":{{"type":"json_schema"}},{USER}}}"#
        ));
        assert_eq!(error.status, StatusCode::BAD_REQUEST);
        assert!(
            message(&error).contains("schema is required"),
            "{}",
            message(&error)
        );
        // A schema the compiler cannot enforce, refused with its message.
        let error = rejected(&format!(
            r#"{{"response_format":{{"type":"json_schema","json_schema":{{"schema":
                {{"not":{{"type":"string"}}}}}}}},{USER}}}"#
        ));
        assert!(
            message(&error).contains("json_schema rejected"),
            "{}",
            message(&error)
        );
        // An unrecognized type.
        let error = rejected(&format!(
            r#"{{"response_format":{{"type":"yaml"}},{USER}}}"#
        ));
        assert!(
            message(&error).contains("not supported"),
            "{}",
            message(&error)
        );
    }

    #[test]
    fn response_format_with_tools_is_rejected() {
        let body = format!(
            r#"{{"response_format":{{"type":"json_object"}},
                "tools":[{{"type":"function","function":{{"name":"f","parameters":{{}}}}}}],
                {USER}}}"#
        );
        let error = prepare(
            parse(&body),
            &tools(ToolsMode::Native),
            "m",
            target(),
            &crate::serve::testutil::vocab(),
        )
        .err()
        .expect("schema + tools must be refused");
        assert_eq!(error.status, StatusCode::BAD_REQUEST);
        assert!(
            message(&error).contains("cannot be combined"),
            "{}",
            message(&error)
        );
        // With tools stripped by policy, the same request is servable: nothing
        // reaches the prompt for the schema to conflict with.
        let stripped = prepare(
            parse(&body),
            &tools(ToolsMode::Strip),
            "m",
            target(),
            &crate::serve::testutil::vocab(),
        )
        .expect("stripped tools leave the schema free to apply");
        assert!(stripped.job.grammar.is_some());
    }

    #[test]
    fn stop_accepts_a_string_or_a_list() {
        let one = prepared(&format!(r#"{{"stop":"END",{USER}}}"#));
        assert_eq!(one.job.stop_sequences, vec!["END".to_string()]);
        let many = prepared(&format!(r#"{{"stop":["A","B"],{USER}}}"#));
        assert_eq!(
            many.job.stop_sequences,
            vec!["A".to_string(), "B".to_string()]
        );
        let none = prepared(&format!(r#"{{{USER}}}"#));
        assert!(none.job.stop_sequences.is_empty());
    }

    #[test]
    fn roles_map_onto_the_templates_turns() {
        let request = prepared(
            r#"{"messages":[
                {"role":"system","content":"Be brief."},
                {"role":"user","content":"weather?"},
                {"role":"assistant","content":null,"reasoning_content":"notes"},
                {"role":"tool","tool_call_id":"t1","content":"sunny"},
                {"role":"user","content":[{"type":"text","text":"thanks"}]}]}"#,
        );
        assert_eq!(
            shape(&request.job.messages),
            vec![
                "system:Be brief.",
                "user:weather?",
                "assistant:|think:notes",
                "tool:sunny",
                "user:thanks"
            ]
        );
    }

    #[test]
    fn developer_messages_are_system_messages() {
        let request = prepared(r#"{"messages":[{"role":"developer","content":"Be brief."}]}"#);
        assert_eq!(shape(&request.job.messages), vec!["system:Be brief."]);
    }

    /// Harnesses inject system turns mid-conversation (Claude Code's
    /// token-budget reminders). The template renders exactly one system block,
    /// ahead of the conversation, so a later system turn demotes to a user
    /// turn and merges into the user text around it.
    #[test]
    fn a_system_turn_past_the_head_demotes_to_a_user_turn() {
        let request = prepared(
            r#"{"messages":[
                {"role":"system","content":"Be brief."},
                {"role":"user","content":"Hi"},
                {"role":"system","content":"budget note"}]}"#,
        );
        assert_eq!(
            shape(&request.job.messages),
            vec!["system:Be brief.", "user:Hi\nbudget note"]
        );
    }

    #[test]
    fn image_parts_are_rejected_with_a_reason() {
        let error = rejected(
            r#"{"messages":[{"role":"user","content":[
                {"type":"image_url","image_url":{"url":"data:image/png;base64,x"}}]}]}"#,
        );
        assert!(message(&error).contains("text-only"), "{}", message(&error));
    }

    #[test]
    fn unsupported_knobs_are_accepted_and_dropped() {
        let request = prepared(&format!(
            r#"{{"frequency_penalty":0.5,"logprobs":true,
                 "min_p":0.05,"repeat_penalty":1.1,"user":"someone",{USER}}}"#
        ));
        assert_eq!(shape(&request.job.messages), vec!["user:Hi"]);
    }

    /// `presence_penalty` used to sit in the dropped list above. It is the one
    /// penalty this engine samples with, so a request that sends it gets it.
    #[test]
    fn the_presence_penalty_is_consumed_not_dropped() {
        let request = prepared(&format!(r#"{{"presence_penalty":0.25,{USER}}}"#));
        assert_eq!(request.job.sampling.presence_penalty, 0.25);
    }

    #[test]
    fn sampling_takes_the_request_then_the_server_defaults() {
        // Nothing pinned server-side: the default is the resolved mode's
        // recommendation (thinking here, since thinking_force is on).
        let defaults = prepared(&format!(r#"{{{USER}}}"#));
        let recommended = SamplerOptions::recommended_for(target().model, true);
        assert_eq!(defaults.job.sampling.temperature, recommended.temperature);
        assert_eq!(defaults.job.sampling.top_p, recommended.top_p);
        assert_eq!(defaults.job.sampling.top_k, recommended.top_k);
        assert_eq!(defaults.job.sampling.seed, recommended.seed);
        assert_eq!(
            defaults.job.sampling.presence_penalty,
            recommended.presence_penalty
        );

        let asked = prepared(&format!(
            r#"{{"temperature":0.3,"top_p":0.7,"top_k":8,"presence_penalty":1.25,"seed":1234,{USER}}}"#
        ));
        assert_eq!(asked.job.sampling.temperature, 0.3);
        assert_eq!(asked.job.sampling.top_p, 0.7);
        assert_eq!(asked.job.sampling.top_k, 8);
        assert_eq!(asked.job.sampling.presence_penalty, 1.25);
        assert_eq!(asked.job.sampling.seed, 1234);
    }

    /// The penalty default is the one sampling value keyed to the checkpoint
    /// as well as the mode, and this dialect resolves it from the TARGET the
    /// handler picked — not from the server's default model.
    #[test]
    fn the_penalty_default_follows_the_targeted_checkpoint_and_mode() {
        let body = format!(r#"{{{USER}}}"#);
        let thinking_38 = prepare(
            parse(&body),
            &settings(),
            "m",
            target(),
            &crate::serve::testutil::vocab(),
        )
        .expect("request prepares");
        assert_eq!(thinking_38.job.sampling.presence_penalty, 0.0);

        let a3b = crate::serve::types::Target::official(crate::hub::Model::Qwen35BA3B);
        let thinking_a3b = prepare(
            parse(&body),
            &settings(),
            "m",
            a3b,
            &crate::serve::testutil::vocab(),
        )
        .expect("request prepares");
        assert_eq!(thinking_a3b.job.sampling.presence_penalty, 1.5);

        // Thinking off: every card asks for 1.5.
        let no_think = format!(r#"{{"chat_template_kwargs":{{"enable_thinking":false}},{USER}}}"#);
        let instruct = prepare(
            parse(&no_think),
            &settings(),
            "m",
            target(),
            &crate::serve::testutil::vocab(),
        )
        .expect("request prepares");
        assert_eq!(instruct.job.sampling.presence_penalty, 1.5);

        // A server-wide pin beats the card in both modes, and a request beats
        // the pin.
        let mut pinned = settings();
        pinned.presence_penalty = Some(0.25);
        let served = prepare(
            parse(&body),
            &pinned,
            "m",
            a3b,
            &crate::serve::testutil::vocab(),
        )
        .expect("request prepares");
        assert_eq!(served.job.sampling.presence_penalty, 0.25);
        let asked = prepare(
            parse(&format!(r#"{{"presence_penalty":0.0,{USER}}}"#)),
            &pinned,
            "m",
            a3b,
            &crate::serve::testutil::vocab(),
        )
        .expect("request prepares");
        assert_eq!(asked.job.sampling.presence_penalty, 0.0);
    }

    /// `prepare` echoes the `model` string it is handed, and the handler is what
    /// decides that string: it resolves the client's name to a checkpoint this
    /// server serves and writes the CANONICAL spelling back before preparing, so
    /// a name that could not resolve never reaches here (it was a 400). The two
    /// cases left for `prepare` are the canonical name and an absent field.
    #[test]
    fn the_model_prepare_is_handed_is_the_one_echoed() {
        assert_eq!(
            prepared(&format!(r#"{{"model":"Qwen3.8-27B",{USER}}}"#)).model,
            "Qwen3.8-27B"
        );
        assert_eq!(prepared(&format!(r#"{{{USER}}}"#)).model, "laguna-s-2.1");
    }

    #[test]
    fn include_usage_is_read_from_stream_options() {
        assert!(!prepared(&format!(r#"{{"stream":true,{USER}}}"#)).include_usage);
        let asked = prepared(&format!(
            r#"{{"stream":true,"stream_options":{{"include_usage":true}},{USER}}}"#
        ));
        assert!(asked.stream && asked.include_usage);
    }

    fn completion(thinking: &str, text: &str, stop: StopKind) -> Completion {
        Completion {
            input_tokens: 100,
            cached_tokens: 40,
            thinking: thinking.to_string(),
            text: text.to_string(),
            tool_calls: Vec::new(),
            stop,
            output_tokens: 25,
            thinking_tokens: 10,
        }
    }

    fn completed_call(name: &str, arguments: &str) -> CompletedToolCall {
        CompletedToolCall {
            name: name.to_string(),
            arguments: arguments.to_string(),
        }
    }

    /// The `call_NNNNNNNN` shape, without pinning the counter: it is
    /// process-wide, so its value depends on what else ran first.
    fn assert_call_id(id: &Value) {
        let id = id.as_str().unwrap_or_else(|| panic!("{id:?} is a string"));
        let digits = id.strip_prefix("call_").unwrap_or_else(|| panic!("{id}"));
        assert_eq!(digits.len(), 8, "{id}");
        assert!(digits.chars().all(|c| c.is_ascii_digit()), "{id}");
    }

    #[test]
    fn the_response_body_has_the_documented_field_names() {
        let body = completion_body(
            "chatcmpl-1",
            "gpt-4o",
            1_700_000_000,
            &completion("why", "answer", StopKind::EndTurn),
        );
        assert_eq!(body["id"], "chatcmpl-1");
        assert_eq!(body["object"], "chat.completion");
        assert_eq!(body["created"], 1_700_000_000u64);
        assert_eq!(body["model"], "gpt-4o");
        assert_eq!(body["choices"][0]["index"], 0);
        assert_eq!(body["choices"][0]["message"]["role"], "assistant");
        assert_eq!(body["choices"][0]["message"]["content"], "answer");
        assert_eq!(body["choices"][0]["message"]["reasoning_content"], "why");
        assert_eq!(body["choices"][0]["finish_reason"], "stop");
        assert_eq!(body["choices"][0]["logprobs"], Value::Null);
        assert_eq!(body["usage"]["prompt_tokens"], 100);
        assert_eq!(body["usage"]["completion_tokens"], 25);
        assert_eq!(body["usage"]["total_tokens"], 125);
        assert_eq!(body["usage"]["prompt_tokens_details"]["cached_tokens"], 40);
        assert_eq!(
            body["usage"]["completion_tokens_details"]["reasoning_tokens"],
            10
        );
    }

    #[test]
    fn reasoning_content_is_absent_rather_than_null_when_there_was_none() {
        let body = completion_body("id", "m", 0, &completion("", "answer", StopKind::EndTurn));
        assert!(
            body["choices"][0]["message"]
                .get("reasoning_content")
                .is_none()
        );
    }

    /// A turn that called tools carries them on the message, with the arguments
    /// as the JSON string this API encodes them in, and finishes for the reason
    /// the client dispatches on.
    #[test]
    fn the_response_body_carries_tool_calls() {
        let mut completion = completion("why", "", StopKind::ToolUse);
        completion.tool_calls = vec![
            completed_call("get_weather", r#"{"city":"Oslo"}"#),
            completed_call("now", "{}"),
        ];
        let body = completion_body("chatcmpl-1", "m", 0, &completion);
        let message = &body["choices"][0]["message"];

        // No words were spoken this turn because it was spent calling tools,
        // which this API spells as null rather than an empty string.
        assert_eq!(message["content"], Value::Null);
        assert_eq!(message["reasoning_content"], "why");
        assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");

        let calls = message["tool_calls"].as_array().expect("a call array");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0]["type"], "function");
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        assert_eq!(calls[0]["function"]["arguments"], r#"{"city":"Oslo"}"#);
        assert_eq!(calls[1]["function"]["name"], "now");
        assert_eq!(calls[1]["function"]["arguments"], "{}");
        assert_call_id(&calls[0]["id"]);
        assert_call_id(&calls[1]["id"]);
        assert_ne!(calls[0]["id"], calls[1]["id"]);
    }

    /// A turn that called nothing says so by omission, not with an empty array.
    /// Null content is reserved for tool turns: a turn that just came out empty
    /// still answers with the empty string, which is the difference clients read
    /// to tell the two apart.
    #[test]
    fn tool_calls_are_absent_when_the_turn_made_none() {
        let body = completion_body("id", "m", 0, &completion("", "answer", StopKind::EndTurn));
        assert!(body["choices"][0]["message"].get("tool_calls").is_none());
        assert_eq!(body["choices"][0]["message"]["content"], "answer");

        let wordless = completion_body("id", "m", 0, &completion("why", "", StopKind::EndTurn));
        assert_eq!(wordless["choices"][0]["message"]["content"], "");
    }

    #[test]
    fn finish_reasons_fold_a_stop_sequence_into_stop() {
        for (stop, expected) in [
            (StopKind::EndTurn, "stop"),
            (StopKind::StopSequence("END".into()), "stop"),
            (StopKind::MaxTokens, "length"),
            (StopKind::ToolUse, "tool_calls"),
        ] {
            let body = completion_body("id", "m", 0, &completion("", "a", stop));
            assert_eq!(body["choices"][0]["finish_reason"], expected);
        }
    }

    #[test]
    fn the_chunk_sequence_opens_with_a_role_and_ends_with_the_sentinel() {
        let mut stream =
            ChunkStream::new("chatcmpl-1".into(), "gpt-4o".into(), 1_700_000_000, false);
        let frames = encode_all(
            &mut stream,
            vec![
                EngineEvent::Start {
                    input_tokens: 100,
                    cached_tokens: 40,
                },
                EngineEvent::Thinking("why".into()),
                EngineEvent::Text("ans".into()),
                EngineEvent::Text("wer".into()),
                EngineEvent::Done {
                    stop: StopKind::EndTurn,
                    output_tokens: 25,
                    thinking_tokens: 10,
                },
            ],
        );
        assert_eq!(frames.len(), 6);
        // Every chunk on this API is an unnamed event.
        assert!(frames.iter().all(|frame| frame.name.is_none()));

        let role = payload(&frames[0]);
        assert_eq!(role["object"], "chat.completion.chunk");
        assert_eq!(role["id"], "chatcmpl-1");
        assert_eq!(role["model"], "gpt-4o");
        assert_eq!(role["created"], 1_700_000_000u64);
        assert_eq!(role["choices"][0]["delta"]["role"], "assistant");
        assert_eq!(role["choices"][0]["finish_reason"], Value::Null);

        // Reasoning streams before content, in its own field.
        assert_eq!(
            payload(&frames[1])["choices"][0]["delta"]["reasoning_content"],
            "why"
        );
        assert_eq!(payload(&frames[2])["choices"][0]["delta"]["content"], "ans");
        assert_eq!(payload(&frames[3])["choices"][0]["delta"]["content"], "wer");

        let finish = payload(&frames[4]);
        assert_eq!(finish["choices"][0]["delta"], json!({}));
        assert_eq!(finish["choices"][0]["finish_reason"], "stop");

        assert_eq!(frames[5].data, "[DONE]");
    }

    /// A reply on a template where the MODEL opens its own reasoning block
    /// separates into the two channels exactly as a seeded one does — and, when
    /// the model declines to reason at all, produces no reasoning channel.
    ///
    /// That second case is what `ThinkingEntry::ModelOpens` makes newly
    /// reachable: on the 3.6 templates a thinking-enabled request ALWAYS opens a
    /// block, because the prompt already did. On a Qwen3 template the reply's
    /// first token decides, so a thinking-enabled request can legitimately come
    /// back with nothing to put in the reasoning channel, and a client that got
    /// an empty `reasoning_content` instead of none would show an empty thought.
    #[test]
    fn a_model_opened_reply_separates_its_channels_and_may_have_neither() {
        let stream = |events: Vec<EngineEvent>| {
            let mut encoder =
                ChunkStream::new("chatcmpl-9".into(), "Qwen3-4B".into(), 1_700_000_000, false);
            encode_all(&mut encoder, events)
        };
        let done = EngineEvent::Done {
            stop: StopKind::EndTurn,
            output_tokens: 4,
            thinking_tokens: 2,
        };
        let start = EngineEvent::Start {
            input_tokens: 10,
            cached_tokens: 0,
        };

        // The model opened a block: reasoning first, then the answer.
        let frames = stream(vec![
            start.clone(),
            EngineEvent::Thinking("weighing it".into()),
            EngineEvent::Text("yes".into()),
            done.clone(),
        ]);
        let delta = |frames: &[SseFrame], index: usize| {
            payload(&frames[index])["choices"][0]["delta"].clone()
        };
        assert_eq!(delta(&frames, 0)["role"], "assistant");
        assert_eq!(delta(&frames, 1)["reasoning_content"], "weighing it");
        assert!(delta(&frames, 1)["content"].is_null());
        assert_eq!(delta(&frames, 2)["content"], "yes");
        assert!(delta(&frames, 2)["reasoning_content"].is_null());

        // The model answered directly. The reasoning channel is absent, not
        // empty: a client renders an empty thought for the second and nothing
        // for the first.
        let frames = stream(vec![start, EngineEvent::Text("yes".into()), done]);
        assert_eq!(delta(&frames, 1)["content"], "yes");
        // The `[DONE]` sentinel is not JSON, so it is not a chunk to inspect.
        for frame in frames.iter().filter(|frame| frame.data != "[DONE]") {
            let delta = payload(frame)["choices"][0]["delta"].clone();
            assert!(
                delta["reasoning_content"].is_null(),
                "a reply that never reasoned must open no reasoning channel: {delta}"
            );
        }
    }
    /// The same sequence with tool calls in it: each call opens with its
    /// identity and an empty argument string, its argument fragments follow
    /// verbatim under the same index, and the next call gets the next index.
    #[test]
    fn tool_calls_stream_as_indexed_delta_entries() {
        let mut stream =
            ChunkStream::new("chatcmpl-2".into(), "gpt-4o".into(), 1_700_000_000, false);
        let frames = encode_all(
            &mut stream,
            vec![
                EngineEvent::Start {
                    input_tokens: 100,
                    cached_tokens: 40,
                },
                EngineEvent::Thinking("why".into()),
                EngineEvent::Text("checking".into()),
                EngineEvent::ToolCallStart {
                    name: "get_weather".into(),
                },
                EngineEvent::ToolCallDelta(r#"{"city":"#.into()),
                EngineEvent::ToolCallDelta(r#""Oslo"}"#.into()),
                EngineEvent::ToolCallEnd,
                EngineEvent::ToolCallStart { name: "now".into() },
                EngineEvent::ToolCallDelta("{}".into()),
                EngineEvent::ToolCallEnd,
                EngineEvent::Done {
                    stop: StopKind::ToolUse,
                    output_tokens: 25,
                    thinking_tokens: 10,
                },
            ],
        );
        // Role, reasoning, content, three chunks for the first call, two for
        // the second, finish, sentinel. The two ends produce no chunk.
        assert_eq!(frames.len(), 10);
        let delta = |index: usize| payload(&frames[index])["choices"][0]["delta"].clone();
        assert_eq!(delta(0)["role"], "assistant");
        assert_eq!(delta(1)["reasoning_content"], "why");
        assert_eq!(delta(2)["content"], "checking");

        let opening = delta(3)["tool_calls"][0].clone();
        assert_eq!(opening["index"], 0);
        assert_eq!(opening["type"], "function");
        assert_eq!(opening["function"]["name"], "get_weather");
        assert_eq!(opening["function"]["arguments"], "");
        assert_call_id(&opening["id"]);

        // Argument fragments carry the index and nothing else identifying: the
        // client appends them to the call it already opened.
        assert_eq!(
            delta(4)["tool_calls"],
            json!([{"index": 0, "function": {"arguments": r#"{"city":"#}}])
        );
        assert_eq!(
            delta(5)["tool_calls"],
            json!([{"index": 0, "function": {"arguments": r#""Oslo"}"#}}])
        );

        let second = delta(6)["tool_calls"][0].clone();
        assert_eq!(second["index"], 1);
        assert_eq!(second["function"]["name"], "now");
        assert_ne!(second["id"], opening["id"]);
        assert_eq!(
            delta(7)["tool_calls"],
            json!([{"index": 1, "function": {"arguments": "{}"}}])
        );

        let finish = payload(&frames[8]);
        assert_eq!(finish["choices"][0]["delta"], json!({}));
        assert_eq!(finish["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(frames[9].data, "[DONE]");
    }

    #[test]
    fn include_usage_adds_a_choiceless_usage_chunk_before_the_sentinel() {
        let mut stream = ChunkStream::new("id".into(), "m".into(), 0, true);
        let frames = encode_all(
            &mut stream,
            vec![
                EngineEvent::Start {
                    input_tokens: 100,
                    cached_tokens: 40,
                },
                EngineEvent::Text("hi".into()),
                EngineEvent::Done {
                    stop: StopKind::MaxTokens,
                    output_tokens: 25,
                    thinking_tokens: 10,
                },
            ],
        );
        assert_eq!(frames.len(), 5);
        assert_eq!(payload(&frames[2])["choices"][0]["finish_reason"], "length");

        let usage = payload(&frames[3]);
        assert_eq!(usage["choices"], json!([]));
        assert_eq!(usage["usage"]["prompt_tokens"], 100);
        assert_eq!(usage["usage"]["completion_tokens"], 25);
        assert_eq!(usage["usage"]["total_tokens"], 125);
        assert_eq!(usage["usage"]["prompt_tokens_details"]["cached_tokens"], 40);
        assert_eq!(
            usage["usage"]["completion_tokens_details"]["reasoning_tokens"],
            10
        );

        assert_eq!(frames[4].data, "[DONE]");
    }

    #[test]
    fn a_mid_stream_engine_error_is_delivered_then_the_sentinel() {
        let mut stream = ChunkStream::new("id".into(), "m".into(), 0, true);
        let frames = encode_all(
            &mut stream,
            vec![
                EngineEvent::Start {
                    input_tokens: 5,
                    cached_tokens: 0,
                },
                EngineEvent::Error {
                    message: "Metal command buffer failed".into(),
                    request_fault: false,
                },
                EngineEvent::Text("unreachable".into()),
            ],
        );
        assert_eq!(frames.len(), 3);
        let error = payload(&frames[1]);
        assert_eq!(error["error"]["message"], "Metal command buffer failed");
        assert_eq!(error["error"]["type"], "server_error");
        assert_eq!(error["error"]["code"], Value::Null);
        assert_eq!(frames[2].data, "[DONE]");
    }

    /// The engine says whose fault a failure was; the envelope follows that flag
    /// rather than anything about the wording of the message.
    #[test]
    fn the_engines_fault_flag_picks_the_error_envelope() {
        let mut stream = ChunkStream::new("id".into(), "m".into(), 0, false);
        let frames = encode_all(
            &mut stream,
            vec![EngineEvent::Error {
                message: "the prompt is too long".into(),
                request_fault: true,
            }],
        );
        assert_eq!(
            payload(&frames[0])["error"]["type"],
            "invalid_request_error"
        );
        assert_eq!(
            payload(&frames[0])["error"]["code"],
            "context_length_exceeded"
        );

        let request = engine_error("anything at all", true);
        assert_eq!(request.status, StatusCode::BAD_REQUEST);
        assert_eq!(request.body["error"]["code"], "context_length_exceeded");
        // A server failure whose message happens to mention the context is still
        // a server failure.
        let server = engine_error("the context buffer could not be allocated", false);
        assert_eq!(server.status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(server.body["error"]["type"], "server_error");
    }

    #[test]
    fn empty_deltas_produce_no_chunks() {
        let mut stream = ChunkStream::new("id".into(), "m".into(), 0, false);
        let frames = encode_all(
            &mut stream,
            vec![
                EngineEvent::Start {
                    input_tokens: 1,
                    cached_tokens: 0,
                },
                // The decode stream withholds partial UTF-8, so a token can
                // arrive carrying no text.
                EngineEvent::Text(String::new()),
                EngineEvent::Done {
                    stop: StopKind::EndTurn,
                    output_tokens: 1,
                    thinking_tokens: 0,
                },
            ],
        );
        assert_eq!(frames.len(), 3);
        assert_eq!(
            payload(&frames[0])["choices"][0]["delta"]["role"],
            "assistant"
        );
        assert_eq!(payload(&frames[1])["choices"][0]["finish_reason"], "stop");
    }
}
