//! Wrapper around the HF `tokenizers` runtime for the byte-level BPE
//! vocabularies: the Qwen ones and Flint's. What follows describes the Qwen
//! (ChatML) layout; Flint's differs in its markers and stops, which
//! [`Specials`] resolves per vocabulary.
//!
//! There is no BOS token and nothing is ever prepended to a prompt: the
//! conversation begins with the chat template's first `<|im_start|>`. A turn
//! ends on either end-of-generation id — `<|im_end|>` closes a chat turn and
//! `<|endoftext|>` ends the document — and a loop that watches only one of them
//! decodes straight through the turn boundary.
//!
//! The chat template (see `chat.rs`) emits every structural marker as literal
//! text: `<|im_start|>`, `<|im_end|>`, `<think>`/`</think>`, `<tool_call>` and
//! `<tool_response>` with their closers. All of them are entries in the
//! tokenizer's added vocabulary, so `encode` maps each to its single id — the
//! ChatML control ids the model was trained on. Note that the thinking and tool
//! markers carry `special: false` in the Qwen 3.6 and Qwen3 vocabulary files
//! and `special: true` in Qwen4's; that flag governs rendering under
//! `skip_special_tokens`, not matching, so they resolve to their ids exactly
//! like the `<|…|>` specials do. Nothing here decodes with specials skipped,
//! so a marker reads back as its literal text under either flag, and code that
//! recognizes one by id behaves the same on every vocabulary.
//!
//! That mapping is a capability the model's own template deserves but client
//! content must not have: a user message containing the literal text `<think>`
//! would otherwise inject a real control token. `encode_prompt` takes the byte
//! ranges of client content (reported by `chat::build_prompt_parts_with_spans`)
//! and encodes any added-token string found there as plain byte-level BPE
//! instead.

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{Result, anyhow, bail};

/// The checkpoint `tokenizer.json`, embedded verbatim. Shared with
/// `constrain.rs`, which parses it a second time through llguidance's own
/// (older) `tokenizers` copy to build the grammar token trie — sharing the
/// bytes keeps the two views pinned to the same snapshot and embeds the file
/// once.
pub(crate) static EMBEDDED_TOKENIZER_JSON: &[u8] = include_bytes!("../reference/tokenizer.json");

/// Flint's `tokenizer.json`, embedded verbatim for the same reasons as the
/// Qwen 3.6 one: its checkpoint ships as a GGUF, which carries no
/// `tokenizer.json`, and the vocabulary is a compile-time input. Byte-identical
/// to the file in `RecursiveSI/flint`; its tokens match the GGUF's own
/// `tokenizer.ggml.tokens` one for one (`tests::the_embedded_flint_vocabulary_is_the_gguf_one`).
pub(crate) static EMBEDDED_FLINT_TOKENIZER_JSON: &[u8] =
    include_bytes!("../reference/flint/tokenizer.json");

/// Qwen4's `tokenizer.json`, embedded verbatim: its checkpoint ships as a GGUF,
/// which carries no `tokenizer.json`. Byte-identical to
/// `tokenizer-compat/tokenizer.json` in `Qwen/Qwen4-35B-A3B`.
///
/// The base vocabulary, the merge table and the pre-tokenizer are the Qwen 3.6
/// file's, entry for entry. Four things differ, and each one changes ids:
/// `ignore_merges` is on, so a pre-token that is a whole vocabulary entry is
/// that one token whatever the merge table would have built; there is no NFC
/// normalizer, so a decomposed spelling stays decomposed; seven audio and TTS
/// markers are added at 248070-248076; and the thinking and tool markers are
/// flagged special. `tests::the_qwen4_file_differs_from_the_36_one_in_four_ways`
/// holds that list against the two files.
pub(crate) static EMBEDDED_QWEN4_TOKENIZER_JSON: &[u8] =
    include_bytes!("../reference/qwen4/tokenizer.json");

/// The byte-level BPE alphabet, inverted: each of the 256 printable stand-in
/// characters a BPE vocab entry spells a byte with, mapped back to that byte.
/// This is GPT-2's `bytes_to_unicode` reversed — the three printable Latin-1
/// ranges (`!`..=`~`, `¡`..=`¬`, `®`..=`ÿ`) stand for themselves, and every
/// other byte takes the next code point from U+0100 up, in ascending byte
/// order (`Ġ` is space, `Ċ` is newline). Qwen's tokenizer is byte-level BPE,
/// so every non-added vocab entry is a string over exactly this alphabet.
fn byte_level_inverse() -> std::collections::HashMap<char, u8> {
    let mut inverse = std::collections::HashMap::with_capacity(256);
    let mut fallback = 0x100u32;
    for byte in 0u32..256 {
        let kept = matches!(byte, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF);
        let ch = if kept {
            char::from_u32(byte).expect("Latin-1 range is valid chars")
        } else {
            let ch = char::from_u32(fallback).expect("U+0100.. is valid chars");
            fallback += 1;
            ch
        };
        inverse.insert(ch, byte as u8);
    }
    inverse
}

/// The ids of the structural markers a vocabulary is built around, resolved
/// from the tokenizer's own added vocabulary by token TEXT.
///
/// Two layouts exist. The Qwen vocabularies are ChatML: `<|im_start|>` and
/// `<|im_end|>` bracket every turn and `<|endoftext|>` ends the document, and
/// the ids differ between families (Qwen 3.6/3.8 number them in the 248k range,
/// Qwen3 in the 151k one). Flint's is GLM-style: a role marker opens each turn,
/// nothing closes one, and a reply ends on `<|end_of_text|>` or on any marker
/// that would hand the turn to someone else. The reasoning and tool markers are
/// spelled the same in both. Code that recognizes a marker by id therefore reads
/// it from the tokenizer it is running against rather than from a compile-time
/// constant. The struct is `Copy`, so a caller that needs the ids past the
/// tokenizer's borrow takes a copy and carries it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Specials {
    /// The document terminator — `<|endoftext|>` in ChatML, `<|end_of_text|>`
    /// in Flint's vocabulary — and the id used wherever a slot must be filled
    /// with something inert. Always an EOG id.
    pub endoftext: u32,
    /// `<|im_start|>` — opens a ChatML turn header. `None` in a vocabulary
    /// without ChatML.
    pub im_start: Option<u32>,
    /// `<|im_end|>` — closes a ChatML turn, and an EOG id. `None` in a
    /// vocabulary without ChatML.
    pub im_end: Option<u32>,
    /// `<think>` — opens the reasoning block.
    pub think_open: u32,
    /// `</think>` — closes it. Generation code gates on this by id (the think
    /// budget's exit, the grammar's activation edge, the reasoning/answer
    /// split), which is why it must be the running vocabulary's own.
    pub think_close: u32,
    /// `<tool_call>` / `</tool_call>` — bracket one function call the assistant
    /// wrote. The call's body is ordinary text in ChatML; in Flint's vocabulary
    /// its `<arg_key>` / `<arg_value>` delimiters are added tokens of their own.
    pub tool_call_open: u32,
    pub tool_call_close: u32,
    /// `<tool_response>` / `</tool_response>` — bracket one tool result.
    pub tool_response_open: u32,
    pub tool_response_close: u32,
    /// The end-of-generation ids, in [`Specials::eog`]'s order; the first
    /// `eog_len` entries are live.
    eog: [u32; Specials::MAX_EOG],
    eog_len: usize,
}

impl Specials {
    const MAX_EOG: usize = 4;

    /// The markers a ChatML vocabulary must carry. `<|im_end|>` ends the
    /// assistant's turn and `<|endoftext|>` ends the document; generation stops
    /// on EITHER, and watching only one lets decoding run past the turn boundary
    /// and continue the conversation on its own. That order is
    /// [`LagunaTokenizer::EOG`]'s, which callers that compare the two rely on.
    const CHATML_EOG: [&'static str; 2] = ["<|im_end|>", "<|endoftext|>"];

    /// Flint's stop markers, in `generation_config.json`'s order: the document
    /// end and the three role markers that hand the turn to someone other than
    /// the assistant. The vocabulary has no end-of-turn token, so a reply that
    /// is done writes the next turn's opener; stopping on only the first of
    /// these runs straight on into a user turn the model invented.
    const FLINT_EOG: [&'static str; 4] = [
        "<|end_of_text|>",
        "<|user|>",
        "<|observation|>",
        "<|developer|>",
    ];

    /// The markers both layouts share, by text.
    const SHARED: [&'static str; 6] = [
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
    ];

    /// End-of-generation ids. Generation stops on any of them.
    pub fn eog(&self) -> &[u32] {
        &self.eog[..self.eog_len]
    }

    /// Padding / fallback id. No vocabulary here has a dedicated pad entry, so
    /// the document terminator serves (Flint's `pad_token_id` is that id too).
    pub fn pad(&self) -> u32 {
        self.endoftext
    }

    /// Resolve every marker through an added-vocabulary lookup.
    ///
    /// The layout is read off the vocabulary: `<|im_start|>` makes it ChatML,
    /// otherwise `<|assistant|>` makes it Flint's. Two ways a vocabulary is
    /// refused rather than run with, both by name. A missing marker has no
    /// rendering for the chat template at all. Two markers sharing one id is
    /// worse than useless: the decode loop tells sections apart BY id, so a
    /// vocabulary where (say) `<think>` and `</think>` collide would close a
    /// reasoning block the moment it opened, and one where an EOG id collides
    /// with anything would stop generation on ordinary output. Neither failure
    /// is visible in the token stream.
    ///
    /// A single text mapping to two ids cannot happen — the lookup is a map
    /// keyed by text — so the check that remains is the other direction.
    fn resolve(lookup: impl Fn(&str) -> Option<u32>) -> Result<Self> {
        let chatml = lookup("<|im_start|>").is_some() || lookup("<|assistant|>").is_none();
        let id = |text: &str| -> Result<u32> {
            lookup(text)
                .ok_or_else(|| anyhow!("the tokenizer's added vocabulary has no {text:?} token"))
        };
        let (eog_texts, extra): (&[&str], &[&str]) = if chatml {
            (&Self::CHATML_EOG, &["<|im_start|>"])
        } else {
            (&Self::FLINT_EOG, &["<|assistant|>"])
        };
        let mut checked: Vec<(&str, u32)> = Vec::new();
        for text in eog_texts.iter().chain(extra).chain(&Self::SHARED) {
            checked.push((text, id(text)?));
        }
        for (i, (text, id)) in checked.iter().enumerate() {
            if let Some((other, _)) = checked[..i].iter().find(|(_, seen)| seen == id) {
                bail!(
                    "the tokenizer's added vocabulary maps {other:?} and {text:?} to the same id \
                     {id}; the structural markers have to be distinct tokens"
                );
            }
        }
        let of = |text: &str| {
            checked
                .iter()
                .find(|(seen, _)| *seen == text)
                .map(|&(_, id)| id)
                .expect("every checked text was resolved above")
        };
        let mut eog = [0; Self::MAX_EOG];
        for (slot, text) in eog.iter_mut().zip(eog_texts) {
            *slot = of(text);
        }
        Ok(Self {
            endoftext: of(if chatml {
                "<|endoftext|>"
            } else {
                "<|end_of_text|>"
            }),
            im_start: chatml.then(|| of("<|im_start|>")),
            im_end: chatml.then(|| of("<|im_end|>")),
            think_open: of("<think>"),
            think_close: of("</think>"),
            tool_call_open: of("<tool_call>"),
            tool_call_close: of("</tool_call>"),
            tool_response_open: of("<tool_response>"),
            tool_response_close: of("</tool_response>"),
            eog,
            eog_len: eog_texts.len(),
        })
    }
}

pub struct LagunaTokenizer {
    inner: tokenizers::Tokenizer,
    /// This vocabulary's structural marker ids. Resolved once at load.
    specials: Specials,
    /// Added-token strings with their ids, sorted longest-first so a scan that
    /// takes the first hit at a position implements the same leftmost-longest
    /// discipline as the added-vocabulary matcher inside `inner`.
    markers: Vec<(String, u32)>,
    /// Bytes any marker starts with, so the scan skips most positions cheaply.
    marker_first_bytes: [bool; 256],
    /// Lazily built copy of `inner` with an empty added vocabulary: pure
    /// byte-level BPE, under which no added-token string is reachable (no merge
    /// path builds one — `plain_bpe_cannot_reach_any_added_token_id` pins it).
    plain: OnceLock<tokenizers::Tokenizer>,
    /// Lazily built raw BYTES of every encodable id, for sweeps that classify
    /// the whole vocabulary by token content (the scored batch path's escape
    /// measure). Bytes rather than decoded strings deliberately: byte-level
    /// BPE tokens are free to hold part of a multi-byte UTF-8 character, and
    /// `decode` on such an id is lossy (U+FFFD), which would misclassify the
    /// canonical opener of any non-ASCII option value. Built once per
    /// tokenizer on first use.
    decoded: OnceLock<Vec<Vec<u8>>>,
    /// The `tokenizer.json` this was parsed from, or `None` for the copy
    /// compiled into the binary.
    ///
    /// Kept because a token trie has to be built over the SAME file — a trie
    /// is a second view of one vocabulary, and two views that came from
    /// different files agree about nothing. Anything that needs one asks
    /// [`crate::constrain::for_tokenizer`] rather than being handed a path
    /// separately and hoping it matches.
    source: Option<PathBuf>,
    /// The compiled-in bytes this was parsed from, or `None` for a file. The
    /// embedded counterpart of `source`, for the same reason.
    embedded: Option<&'static [u8]>,
}

impl LagunaTokenizer {
    // The embedded (Qwen 3.6/3.8) vocabulary's marker ids, as compile-time
    // constants. They are the numbers `specials()` resolves for that
    // vocabulary and no other, so decode-time code reads [`Specials`] instead;
    // these serve the checks that pin the embedded file's numbering and the
    // GGUF metadata fold in `config.rs`, which runs before any tokenizer is
    // loaded.
    /// `<|endoftext|>` — the document terminator, and the id used wherever a
    /// slot must be filled with something inert (padding, an out-of-range
    /// fallback). It is one of the two end-of-generation ids.
    pub const ENDOFTEXT: u32 = 248_044;
    /// Padding / fallback id. The vocabulary has no dedicated pad entry, so
    /// `<|endoftext|>` serves.
    pub const PAD: u32 = Self::ENDOFTEXT;
    /// `<|im_start|>` — opens a ChatML turn header.
    pub const IM_START: u32 = 248_045;
    /// `<|im_end|>` — closes a ChatML turn.
    pub const IM_END: u32 = 248_046;
    /// End-of-generation tokens: `<|im_end|>` ends the assistant's turn,
    /// `<|endoftext|>` ends the document. Generation stops on EITHER; watching
    /// only one lets decoding run past the turn boundary and continue the
    /// conversation on its own.
    pub const EOG: [u32; 2] = [Self::IM_END, Self::ENDOFTEXT];
    /// `<think>` — opens the reasoning block. The generation prompt already
    /// contains it, so the model does not emit it; it is here for code that
    /// recognizes a replayed reasoning span by id.
    pub const THINK_OPEN: u32 = 248_068;
    /// `</think>` — closes the reasoning block the generation prompt opens with
    /// `<|im_start|>assistant\n<think>\n`. A single added token, so generation
    /// code can gate on it by id (e.g. to force a minimum reasoning length).
    pub const THINK_CLOSE: u32 = 248_069;
    /// `<tool_call>` / `</tool_call>` — wrap one function call the assistant
    /// writes. The call's own body (`<function=…>`, `<parameter=…>`) is
    /// ordinary text, not vocabulary entries.
    pub const TOOL_CALL_OPEN: u32 = 248_058;
    pub const TOOL_CALL_CLOSE: u32 = 248_059;
    /// `<tool_response>` / `</tool_response>` — wrap one tool result inside the
    /// user turn that carries results back to the model.
    pub const TOOL_RESPONSE_OPEN: u32 = 248_066;
    pub const TOOL_RESPONSE_CLOSE: u32 = 248_067;

    /// The checkpoint tokenizer, compiled into the binary from
    /// `reference/tokenizer.json` at build time. This is the default vocabulary
    /// everywhere (the binary runs from any working directory, offline), and it
    /// pins the exact bytes the parity fixtures were validated against. An
    /// upstream repo can revise its tokenizer file in place — a flipped
    /// `special` flag alone changes how a prompt tokenizes — so the vocabulary
    /// is a compile-time input, not a runtime download. Changing the embedded
    /// file changes the token stream: bump `chat::TOKENIZATION_RULES_VERSION`.
    pub fn embedded() -> Result<Self> {
        Self::from_embedded(EMBEDDED_TOKENIZER_JSON)
    }

    /// Flint's tokenizer, compiled into the binary from
    /// `reference/flint/tokenizer.json` (see [`EMBEDDED_FLINT_TOKENIZER_JSON`]).
    pub fn embedded_flint() -> Result<Self> {
        Self::from_embedded(EMBEDDED_FLINT_TOKENIZER_JSON)
    }

    /// Qwen4's tokenizer, compiled into the binary from
    /// `reference/qwen4/tokenizer.json` (see [`EMBEDDED_QWEN4_TOKENIZER_JSON`]).
    pub fn embedded_qwen4() -> Result<Self> {
        Self::from_embedded(EMBEDDED_QWEN4_TOKENIZER_JSON)
    }

    /// The tokenizer compiled into the binary for this vocabulary, or `None`
    /// for a family whose checkpoints ship their `tokenizer.json` beside the
    /// weights.
    ///
    /// Asked by FAMILY and never by architecture: `qwen4exp` is the graph of
    /// two checkpoints with two tokenizers, which share every id and split a
    /// minority of words differently, so the wrong one encodes fluently into
    /// ids the model was not trained on.
    pub fn embedded_for(family: crate::hub::VocabFamily) -> Result<Option<Self>> {
        use crate::hub::VocabFamily;
        Ok(match family {
            VocabFamily::Qwen36 => Some(Self::embedded()?),
            VocabFamily::Qwen4 => Some(Self::embedded_qwen4()?),
            VocabFamily::Flint => Some(Self::embedded_flint()?),
            VocabFamily::Qwen3 => None,
        })
    }

    fn from_embedded(bytes: &'static [u8]) -> Result<Self> {
        let inner = tokenizers::Tokenizer::from_bytes(bytes)
            .map_err(|e| anyhow!("failed to parse the embedded tokenizer: {e}"))?;
        let mut tokenizer = Self::from_inner_at(inner, None)?;
        tokenizer.embedded = Some(bytes);
        Ok(tokenizer)
    }

    /// Any checkpoint's `tokenizer.json`. Nothing here is specific to one
    /// vocabulary: the marker ids come out of the file's own added vocabulary
    /// ([`Specials`]) and the token count out of the model itself, so a
    /// checkpoint that ships its tokenizer alongside its weights loads through
    /// this and needs nothing embedded in the binary.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let inner = tokenizers::Tokenizer::from_file(path.as_ref())
            .map_err(|e| anyhow!("failed to load tokenizer from {:?}: {e}", path.as_ref()))?;
        Self::from_inner_at(inner, Some(path.as_ref().to_path_buf()))
            .map_err(|e| e.context(format!("tokenizer {:?}", path.as_ref().display())))
    }

    fn from_inner_at(inner: tokenizers::Tokenizer, source: Option<PathBuf>) -> Result<Self> {
        let vocab = inner.get_added_vocabulary().get_vocab();
        let specials = Specials::resolve(|text| vocab.get(text).copied())?;
        let mut markers: Vec<(String, u32)> =
            vocab.iter().map(|(text, &id)| (text.clone(), id)).collect();
        // Longest first (ties broken lexically for determinism): the scanner
        // takes the first match at a position, which must be the longest one.
        markers.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));
        let mut marker_first_bytes = [false; 256];
        for (text, _) in &markers {
            if let Some(&byte) = text.as_bytes().first() {
                marker_first_bytes[byte as usize] = true;
            }
        }
        Ok(Self {
            inner,
            specials,
            markers,
            marker_first_bytes,
            plain: OnceLock::new(),
            decoded: OnceLock::new(),
            source,
            embedded: None,
        })
    }

    /// The `tokenizer.json` this vocabulary was read from, or `None` for the
    /// embedded one. See the field.
    pub fn source(&self) -> Option<&Path> {
        self.source.as_deref()
    }

    /// The compiled-in `tokenizer.json` bytes this vocabulary was parsed from,
    /// or `None` when it came from a file.
    pub(crate) fn embedded_json(&self) -> Option<&'static [u8]> {
        self.embedded
    }

    /// This vocabulary's structural marker ids. Anything that recognizes a
    /// marker by id reads it from here, so the same code runs against any Qwen
    /// vocabulary; the `LagunaTokenizer` constants are the embedded 3.6/3.8
    /// vocabulary's copy of the same numbers and exist for the checks that pin
    /// them.
    pub fn specials(&self) -> &Specials {
        &self.specials
    }

    /// Load the vocab embedded in the GGUF metadata (no tokenizer.json needed).
    pub fn from_gguf(content: &candle_core::quantized::gguf_file::Content) -> Result<Self> {
        let _ = content;
        // Reconstructing the byte-level BPE model (merges, byte-level pre-tokenizer
        // and decoder, and the 26-entry added vocabulary) from the flat
        // `tokenizer.ggml.*` arrays would duplicate a large slice of the
        // `tokenizers` builders for no parity benefit while `tokenizer.json` ships
        // alongside every checkpoint. Use `--tokenizer <tokenizer.json>` instead.
        Err(anyhow!(
            "building the tokenizer from GGUF metadata is not supported; \
             pass the tokenizer.json path via --tokenizer"
        ))
    }

    /// Encode prompt text into token ids.
    ///
    /// `add_special_tokens` is `false`: nothing is prepended or appended to the
    /// caller's text. The vocabulary carries no BOS and its post-processor is a
    /// plain byte-level one, so the flag has nothing to add here — it is passed
    /// explicitly so a future vocabulary that does define a template processor
    /// cannot start injecting tokens the chat renderer did not ask for.
    ///
    /// The added-vocabulary matcher is a separate mechanism and stays on: any
    /// literal added-token string in the text maps to its single id (gated by
    /// `encode_special_tokens`, left at its default `false`), so `<|im_start|>`,
    /// `</think>`, `<tool_call>`, … resolve to 248045/248069/248058/….
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let encoding = self
            .inner
            .encode(text, false)
            .map_err(|e| anyhow!("encode failed: {e}"))?;
        Ok(encoding.get_ids().to_vec())
    }

    /// Encode a rendered prompt without letting client-supplied content mint
    /// control tokens.
    ///
    /// `content_ranges` are the byte ranges of `text` that hold client content
    /// (as reported by `chat::build_prompt_parts_with_spans`). Added-token
    /// occurrences are located with the same leftmost-longest, non-overlapping
    /// discipline the tokenizer's own matcher uses; an occurrence that BEGINS
    /// inside a content range encodes as plain byte-level BPE — never as its
    /// added-token id — while everything else encodes exactly as `encode`
    /// would. The cuts this introduces fall precisely where the added-token
    /// matcher already cuts (it BPE-encodes the fragments between occurrences
    /// independently), so the token stream outside the demoted markers is
    /// unchanged; with no ranges, or with marker-free content, the result is
    /// bit-identical to `encode`.
    ///
    /// Seam rule: demotion keys on where an occurrence begins. A marker whose
    /// first byte is client content stays inert even if it runs past the
    /// range's end (client bytes must not become a control token by borrowing
    /// template bytes); a marker beginning outside every range is structural.
    /// The template never emits a proper prefix of an added token immediately
    /// before client content — content follows a newline, `<function=`,
    /// `<parameter=` or `<tools>`, and no vocabulary entry begins with any of
    /// those — so the structural case cannot absorb client bytes either. Flint's
    /// template puts client content right after whole added tokens (a role
    /// marker, `<think>`, `<tool_call>`, `<arg_key>`, `<arg_value>`,
    /// `<tool_response>`) or a newline, which holds the same.
    pub fn encode_prompt(&self, text: &str, content_ranges: &[Range<usize>]) -> Result<Vec<u32>> {
        if content_ranges.is_empty() {
            return self.encode(text);
        }
        let mut ids = Vec::new();
        // Start of the pending fragment that will go through the normal
        // encoder (structural markers inside it still map to their ids there).
        let mut fragment_start = 0;
        let mut scan = 0;
        while let Some((start, end)) = self.find_marker(text, scan) {
            let in_content = content_ranges
                .iter()
                .any(|r| r.start <= start && start < r.end);
            if in_content {
                if start > fragment_start {
                    ids.extend(self.encode(&text[fragment_start..start])?);
                }
                ids.extend(self.encode_plain(&text[start..end])?);
                fragment_start = end;
            }
            scan = end;
        }
        if fragment_start < text.len() {
            ids.extend(self.encode(&text[fragment_start..])?);
        }
        Ok(ids)
    }

    /// The next added-token occurrence at or after byte `from`, as
    /// `(start, end)`. Leftmost position wins, longest marker at that position
    /// wins, and callers resume past `end` — the exact semantics of the
    /// leftmost-longest, non-overlapping AhoCorasick matcher `encode` uses, so
    /// the occurrences seen here are the ones `encode` would turn into ids.
    fn find_marker(&self, text: &str, from: usize) -> Option<(usize, usize)> {
        let bytes = text.as_bytes();
        for start in from..bytes.len() {
            if !self.marker_first_bytes[bytes[start] as usize] {
                continue;
            }
            // `markers` is sorted longest-first: take the first hit.
            for (marker, _) in &self.markers {
                if bytes[start..].starts_with(marker.as_bytes()) {
                    return Some((start, start + marker.len()));
                }
            }
        }
        None
    }

    /// Encode through the added-vocabulary-free tokenizer: the same model,
    /// pre-tokenizer and byte-level vocab, but no string maps to an added
    /// token, so marker text ends up as ordinary byte-BPE pieces that decode
    /// back to the literal characters.
    fn encode_plain(&self, text: &str) -> Result<Vec<u32>> {
        if self.plain.get().is_none() {
            let spec = self
                .inner
                .to_string(false)
                .map_err(|e| anyhow!("serialize tokenizer: {e}"))?;
            let mut spec: serde_json::Value = serde_json::from_str(&spec)?;
            spec["added_tokens"] = serde_json::Value::Array(Vec::new());
            let plain = tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&spec)?)
                .map_err(|e| anyhow!("build added-vocabulary-free tokenizer: {e}"))?;
            let _ = self.plain.set(plain);
        }
        let encoding = self
            .plain
            .get()
            .expect("initialized above")
            .encode(text, false)
            .map_err(|e| anyhow!("plain encode failed: {e}"))?;
        Ok(encoding.get_ids().to_vec())
    }

    /// Decode ids back to text. Special tokens are rendered verbatim (lossless):
    /// the generation loop stops on an EOG before it would decode one, and the
    /// structural markers callers care about (`<think>` etc.) render as their
    /// literal text whether their vocabulary flags them special (Qwen4) or not.
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.inner
            .decode(ids, false)
            .map_err(|e| anyhow!("decode failed: {e}"))
    }

    /// The checkpoint's logit width — the output layer's row count, which is
    /// padded well past the last encodable token. Both checkpoints share it.
    ///
    /// This is the OTHER vocabulary size, and the two are not interchangeable
    /// (see [`LagunaTokenizer::vocab_size`]). Anything indexed by logit — an
    /// allow-mask handed to the sampler, a bias vector — must span this many
    /// ids or it silently bans the tail it fails to cover. Anything that reads
    /// a token's text must stop at `vocab_size()` instead, since the ids
    /// between the two have no text at all.
    ///
    /// It is named rather than derived because the consumers that need it
    /// (the grammar trie in `constrain.rs`) are built before any model is
    /// loaded. `config.rs` reads the same number out of the GGUF for the model
    /// it actually loaded, which is the copy to trust if the two ever disagree.
    pub const PADDED_VOCAB: usize = 248_320;

    /// Number of ids this tokenizer can encode to or decode from, added tokens
    /// included. Ids `0..n` are the scannable range for sweeps that need a
    /// token's TEXT (decoded-substring blacklists and the like).
    ///
    /// This is deliberately not the model's logit width — see
    /// [`LagunaTokenizer::PADDED_VOCAB`] for the distinction and which side
    /// each kind of caller belongs on.
    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }

    /// Ids of the added-vocabulary entries, sorted. This is where every
    /// structural marker lives — `<|im_start|>`, `<|im_end|>`, `<think>`,
    /// `<tool_call>`, … — so it is the set a logit mask must never touch, and
    /// reading it from the tokenizer beats hand-listing ids that the next
    /// checkpoint may renumber.
    pub fn added_token_ids(&self) -> Vec<u32> {
        let mut ids: Vec<u32> = self
            .inner
            .get_added_vocabulary()
            .get_vocab()
            .values()
            .copied()
            .collect();
        ids.sort_unstable();
        ids
    }

    /// The literal string for a token id, or `None` if out of range.
    pub fn id_to_token(&self, id: u32) -> Option<String> {
        self.inner.id_to_token(id)
    }

    /// Raw bytes of every encodable id, indexed by id, materialized once per
    /// tokenizer on first use and cached (the walk over the ~248k-entry
    /// vocabulary is too slow to repeat per call site).
    ///
    /// A BPE entry's stored string is in the byte-level ALPHABET (`Ġ` for
    /// space, `Ċ` for newline, one printable char per byte), so it is mapped
    /// back through the alphabet's inverse — never through `decode`, which is
    /// lossy (U+FFFD) for a token holding part of a multi-byte UTF-8 character
    /// and would misclassify exactly the ids a byte-precise sweep exists to
    /// classify. An added token has no byte-level form and contributes its
    /// literal text's bytes; an id with no entry at all contributes nothing.
    /// `token_bytes_reverse_the_byte_level_alphabet` pins the mapping against
    /// `encode` on ASCII, whitespace-led and multi-byte-UTF-8 text alike.
    pub fn decoded_vocab(&self) -> &[Vec<u8>] {
        self.decoded.get_or_init(|| {
            let inverse = byte_level_inverse();
            let added: std::collections::HashMap<u32, &str> = self
                .markers
                .iter()
                .map(|(text, id)| (*id, text.as_str()))
                .collect();
            (0..self.vocab_size() as u32)
                .map(|id| {
                    if let Some(text) = added.get(&id) {
                        return text.as_bytes().to_vec();
                    }
                    let Some(token) = self.inner.id_to_token(id) else {
                        return Vec::new();
                    };
                    token
                        .chars()
                        .filter_map(|c| inverse.get(&c).copied())
                        .collect()
                })
                .collect()
        })
    }

    /// Incremental decoder for streaming (handles multi-token UTF-8).
    pub fn decode_stream(&self) -> DecodeStream<'_> {
        DecodeStream {
            tokenizer: self,
            ids: Vec::new(),
            prefix: String::new(),
            prefix_index: 0,
        }
    }
}

/// Streaming, UTF-8-safe decoder.
///
/// Mirrors the prefix-diff algorithm of `tokenizers::DecodeStream`: it keeps a
/// rolling suffix of ids around the last emitted `prefix` so a decode of the buffer
/// always reproduces `prefix` as a leading substring; the freshly finalized text is
/// whatever the current decode adds beyond `prefix`. Bytes that would land mid
/// UTF-8 sequence decode to the replacement char `U+FFFD` and are withheld (return
/// `None`) until a later token completes them.
pub struct DecodeStream<'a> {
    tokenizer: &'a LagunaTokenizer,
    ids: Vec<u32>,
    prefix: String,
    prefix_index: usize,
}

impl DecodeStream<'_> {
    /// Feed one token; returns text newly finalized by it, if any.
    pub fn step(&mut self, id: u32) -> Result<Option<String>> {
        if self.prefix.is_empty() && !self.ids.is_empty() {
            let new_prefix = self.tokenizer.decode(&self.ids)?;
            if !new_prefix.ends_with('\u{fffd}') {
                self.prefix = new_prefix;
                self.prefix_index = self.ids.len();
            }
        }

        self.ids.push(id);
        let string = self.tokenizer.decode(&self.ids)?;
        if string.len() > self.prefix.len() && !string.ends_with('\u{fffd}') {
            if !string.starts_with(&self.prefix) {
                return Err(anyhow!(
                    "streaming decode produced {string:?}, which does not extend prefix {:?}",
                    self.prefix
                ));
            }
            let new_text = string[self.prefix.len()..].to_string();
            let new_prefix_index = self.ids.len() - self.prefix_index;
            self.ids = self.ids.split_off(self.prefix_index);
            self.prefix = self.tokenizer.decode(&self.ids)?;
            self.prefix_index = new_prefix_index;
            Ok(Some(new_text))
        } else {
            Ok(None)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokenizer() -> LagunaTokenizer {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/reference/tokenizer.json");
        LagunaTokenizer::from_file(path).expect("load reference tokenizer")
    }

    /// The Qwen3 `tokenizer.json`, from the HF cache, through the shared
    /// skip rule ([`crate::test_support`]): absent means a visible skip, or a
    /// failure under `XWEN_REQUIRE_HF_CACHE=1`.
    ///
    /// The base release's copy, and any of the three would do — they are
    /// sha256-identical, which
    /// `serve::vocab::tests::every_qwen3_release_ships_the_same_tokenizer` is
    /// what pins rather than what assumes.
    fn qwen3_tokenizer_path() -> Option<std::path::PathBuf> {
        crate::test_support::tokenizer_or_skip(crate::hub::Model::Qwen34B)
    }

    /// The embedded vocabulary's markers resolve to exactly the constants that
    /// named them before the ids became per-tokenizer data. This is what makes
    /// the migration to [`Specials`] a no-op for the shipped checkpoints: the
    /// two sources have to agree, id for id.
    #[test]
    fn the_embedded_vocabulary_resolves_to_the_named_constants() {
        let t = tokenizer();
        let s = *t.specials();
        assert_eq!(s.endoftext, LagunaTokenizer::ENDOFTEXT);
        assert_eq!(s.im_start, Some(LagunaTokenizer::IM_START));
        assert_eq!(s.im_end, Some(LagunaTokenizer::IM_END));
        assert_eq!(s.think_open, LagunaTokenizer::THINK_OPEN);
        assert_eq!(s.think_close, LagunaTokenizer::THINK_CLOSE);
        assert_eq!(s.tool_call_open, LagunaTokenizer::TOOL_CALL_OPEN);
        assert_eq!(s.tool_call_close, LagunaTokenizer::TOOL_CALL_CLOSE);
        assert_eq!(s.tool_response_open, LagunaTokenizer::TOOL_RESPONSE_OPEN);
        assert_eq!(s.tool_response_close, LagunaTokenizer::TOOL_RESPONSE_CLOSE);
        assert_eq!(s.eog(), LagunaTokenizer::EOG);
        assert_eq!(s.pad(), LagunaTokenizer::PAD);
    }

    /// The Qwen3 vocabulary numbers the same markers in its own range, and
    /// nothing in the loader assumes the 248k one. These are the ids
    /// `Qwen/Qwen3-4B`'s `tokenizer.json` declares.
    #[test]
    fn the_qwen3_vocabulary_resolves_to_its_own_ids() {
        let Some(path) = qwen3_tokenizer_path() else {
            return;
        };
        let t = LagunaTokenizer::from_file(&path).expect("load the Qwen3 tokenizer");
        let s = *t.specials();
        assert_eq!(s.endoftext, 151_643);
        assert_eq!(s.im_start, Some(151_644));
        assert_eq!(s.im_end, Some(151_645));
        assert_eq!(s.tool_call_open, 151_657);
        assert_eq!(s.tool_call_close, 151_658);
        assert_eq!(s.tool_response_open, 151_665);
        assert_eq!(s.tool_response_close, 151_666);
        assert_eq!(s.think_open, 151_667);
        assert_eq!(s.think_close, 151_668);
        assert_eq!(s.eog(), [151_645, 151_643]);
    }

    /// Flint's vocabulary resolves to the GLM-style layout: no ChatML markers,
    /// the document end as the pad, and four stops in `generation_config.json`'s
    /// order. These are the ids `RecursiveSI/flint`'s `tokenizer.json` declares.
    #[test]
    fn the_flint_vocabulary_resolves_to_its_own_ids() {
        let t = LagunaTokenizer::embedded_flint().expect("the embedded Flint tokenizer");
        let s = *t.specials();
        assert_eq!(s.endoftext, 150_001);
        assert_eq!(s.pad(), 150_001);
        assert_eq!(s.im_start, None);
        assert_eq!(s.im_end, None);
        assert_eq!(s.think_open, 150_006);
        assert_eq!(s.think_close, 150_007);
        assert_eq!(s.tool_call_open, 150_010);
        assert_eq!(s.tool_call_close, 150_011);
        assert_eq!(s.tool_response_open, 150_016);
        assert_eq!(s.tool_response_close, 150_017);
        assert_eq!(s.eog(), [150_001, 150_003, 150_005, 150_018]);
        assert_eq!(t.vocab_size(), crate::hub::VocabFamily::Flint.logit_width());
        assert!(t.embedded_json().is_some() && t.source().is_none());
        // The role markers are single tokens.
        assert_eq!(t.encode("<|user|>hi<|assistant|>").unwrap()[0], 150_003);
        assert_eq!(
            *t.encode("<|user|>hi<|assistant|>").unwrap().last().unwrap(),
            150_004
        );
    }

    /// The embedded Flint tokenizer is the GGUF's vocabulary, token for token.
    /// The GGUF carries no `tokenizer.json`, so this is what licenses running
    /// it with the embedded one: every id spells the same byte-level string in
    /// both, the added tokens included.
    #[test]
    fn the_embedded_flint_vocabulary_is_the_gguf_one() {
        let Some(path) = crate::test_support::repo_file_or_skip(
            "ggml-org/Flint-GGUF",
            "Flint-Q4_K_M.gguf",
            "xwen fetch --model flint",
        ) else {
            return;
        };
        let mut file = std::fs::File::open(&path).unwrap();
        let content = candle_core::quantized::gguf_file::Content::read(&mut file).unwrap();
        let tokens = content.metadata["tokenizer.ggml.tokens"]
            .to_vec()
            .expect("the GGUF lists its tokens");
        let t = LagunaTokenizer::embedded_flint().unwrap();
        assert_eq!(tokens.len(), t.vocab_size());
        for (id, token) in tokens.iter().enumerate() {
            let token = token.to_string().expect("a token is a string");
            assert_eq!(
                t.id_to_token(id as u32).as_deref(),
                Some(token.as_str()),
                "id {id}"
            );
        }
        let pre = content.metadata["tokenizer.ggml.pre"].to_string().unwrap();
        assert_eq!(pre.as_str(), "flint");
    }

    /// The Flint fixture prompts encode to exactly the ids llama.cpp's own
    /// tokenizer assigns them (`scripts/flint-fixtures.ts` regenerates the
    /// file), and decode back to their text. The vocabulary declares no
    /// normalizer, so a decomposed spelling is in the corpus too: unlike the
    /// Qwen vocabularies, the two pipelines agree on it.
    #[test]
    fn the_flint_fixture_prompts_round_trip_against_the_oracles_ids() {
        let t = LagunaTokenizer::embedded_flint().unwrap();
        let fixtures: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/flint-prompts.json"))
                .expect("the fixture file is JSON");
        let prompts = fixtures["prompts"].as_array().unwrap();
        assert!(prompts.len() >= 24, "the fixture corpus shrank");
        let mut longest = 0;
        for prompt in prompts {
            let id = prompt["id"].as_str().unwrap();
            let text = prompt["text"].as_str().unwrap();
            let expected: Vec<u32> = prompt["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            longest = longest.max(expected.len());
            assert_eq!(t.encode(text).unwrap(), expected, "encode differs on {id}");
            assert_eq!(t.decode(&expected).unwrap(), text, "decode differs on {id}");
        }
        assert!(longest > 1000, "longest is {longest} tokens");
    }

    /// The grammar crate parses the same file through its own (older)
    /// `tokenizers`, Flint's pre-tokenizer sequence included, and its trie
    /// agrees with this tokenizer on what a token's bytes are.
    #[test]
    fn the_grammar_trie_reads_the_flint_tokenizer() {
        let t = LagunaTokenizer::embedded_flint().unwrap();
        let factory =
            crate::constrain::for_tokenizer(&t, crate::hub::VocabFamily::Flint.logit_width())
                .expect("the trie builds over the Flint vocabulary");
        // The second call is the process-shared one.
        let again =
            crate::constrain::for_tokenizer(&t, crate::hub::VocabFamily::Flint.logit_width())
                .unwrap();
        assert!(std::sync::Arc::ptr_eq(&factory, &again));
        assert!(crate::constrain::for_tokenizer(&t, LagunaTokenizer::PADDED_VOCAB).is_err());
    }

    /// A vocabulary that maps two markers to one id is refused by name.
    ///
    /// The failure it prevents is silent: the decode loop tells reasoning from
    /// answer by comparing ids, so colliding `<think>` and `</think>` would
    /// close a block on the token that opened it, and any collision with
    /// `<|im_end|>` would stop generation on ordinary output. Nothing in the
    /// token stream would look wrong.
    #[test]
    fn a_vocabulary_that_reuses_a_marker_id_is_refused() {
        let good = |text: &str| match text {
            "<|endoftext|>" => Some(0),
            "<|im_start|>" => Some(1),
            "<|im_end|>" => Some(2),
            "<think>" => Some(3),
            "</think>" => Some(4),
            "<tool_call>" => Some(5),
            "</tool_call>" => Some(6),
            "<tool_response>" => Some(7),
            "</tool_response>" => Some(8),
            _ => None,
        };
        Specials::resolve(good).expect("nine distinct ids resolve");

        // `</think>` reusing `<think>`'s id.
        let collided = |text: &str| {
            if text == "</think>" {
                Some(3)
            } else {
                good(text)
            }
        };
        let err = Specials::resolve(collided).unwrap_err().to_string();
        assert!(err.contains("<think>"), "{err}");
        assert!(err.contains("</think>"), "{err}");
        assert!(err.contains("same id 3"), "{err}");

        // A missing marker is still named on its own.
        let missing = |text: &str| {
            if text == "<tool_response>" {
                None
            } else {
                good(text)
            }
        };
        let err = Specials::resolve(missing).unwrap_err().to_string();
        assert!(err.contains("<tool_response>"), "{err}");
    }

    /// Every fixture prompt encodes to the ids llama.cpp's own tokenizer gave
    /// it, and decodes back to the text it came from.
    ///
    /// The ids are the ORACLE's, produced by
    /// `llama-tokenize -m Qwen3-4B-BF16.gguf --ids --no-bos --stdin`
    /// (`scripts/qwen3-fixtures.ts` regenerates the file), so this is a
    /// cross-implementation check and not xwen agreeing with itself. The corpus
    /// covers prose, code, JSON, dense punctuation, whitespace runs, CJK,
    /// emoji with zero-width joiners, right-to-left script, the chat markers as
    /// literal text, and one prompt past a thousand tokens.
    #[test]
    fn the_qwen3_fixture_prompts_round_trip_against_the_oracles_ids() {
        let Some(path) = qwen3_tokenizer_path() else {
            return;
        };
        let t = LagunaTokenizer::from_file(&path).expect("load the Qwen3 tokenizer");
        let fixtures = include_str!("../tests/fixtures/qwen3-prompts.json");
        let fixtures: serde_json::Value =
            serde_json::from_str(fixtures).expect("the fixture file is JSON");
        let prompts = fixtures["prompts"]
            .as_array()
            .expect("the fixture file holds a prompt array");
        assert_eq!(prompts.len(), 20, "the fixture corpus is twenty prompts");
        let mut longest = 0;
        for prompt in prompts {
            let id = prompt["id"].as_str().expect("every prompt has an id");
            let text = prompt["text"].as_str().expect("every prompt has text");
            let expected: Vec<u32> = prompt["ids"]
                .as_array()
                .expect("every prompt has ids")
                .iter()
                .map(|v| v.as_u64().expect("an id is a number") as u32)
                .collect();
            longest = longest.max(expected.len());
            assert_eq!(t.encode(text).unwrap(), expected, "encode differs on {id}");
            assert_eq!(t.decode(&expected).unwrap(), text, "decode differs on {id}");
        }
        assert!(
            longest > 1000,
            "the corpus must exercise a long input; longest is {longest} tokens"
        );
    }

    /// Every Qwen `tokenizer.json` declares an NFC normalizer, which the HF
    /// `tokenizers` runtime this wrapper is built on applies before the
    /// pre-tokenizer. llama.cpp's GGUF tokenizer implements no normalizers at
    /// all, so on text that is not already in NFC the two disagree — and there
    /// the model's own training pipeline, which is the HF one, is what xwen
    /// follows.
    ///
    /// The consequence for callers: `encode` is not injective over
    /// canonically-equivalent spellings, so `decode(encode(text))` returns the
    /// NFC form and not necessarily `text`. Prompt fixtures are therefore held
    /// in NFC (`scripts/qwen3-fixtures.ts` refuses anything else), because an
    /// oracle comparison on decomposed text would be measuring this and not the
    /// vocabulary.
    ///
    /// Checked on the embedded vocabulary, whose normalizer is the same one, so
    /// this holds with or without a Qwen3 checkpoint in the cache.
    #[test]
    fn the_hf_pipeline_normalizes_where_llama_cpp_does_not() {
        let t = tokenizer();
        let composed = "é";
        let decomposed = "e\u{301}";
        assert_ne!(composed, decomposed, "the two spellings differ as bytes");
        assert_eq!(
            t.encode(decomposed).unwrap(),
            t.encode(composed).unwrap(),
            "the NFC normalizer must fold the decomposed spelling"
        );
        let ids = t.encode(decomposed).unwrap();
        assert_eq!(t.decode(&ids).unwrap(), composed);
    }

    /// `decoded_vocab` must reverse the byte-level alphabet exactly: for any
    /// text, the concatenated bytes of its encoded ids are the text's own
    /// UTF-8 bytes. Checked across the three regimes that differ — plain
    /// ASCII, whitespace-led spellings (`Ġ`-class stand-ins), and a character
    /// whose UTF-8 spans multiple tokens, where `decode(&[id])` per id is
    /// lossy (U+FFFD) and this table must not be.
    #[test]
    fn token_bytes_reverse_the_byte_level_alphabet() {
        let t = tokenizer();
        let table = t.decoded_vocab();
        assert_eq!(table.len(), t.vocab_size());
        for text in [
            "true",
            " true",
            "{\"urgent\":",
            "h\u{00e9}llo \u{1F9FF}!",
            "\u{1F9FF}",
        ] {
            let ids = t.encode(text).unwrap();
            let bytes: Vec<u8> = ids
                .iter()
                .flat_map(|&id| table[id as usize].iter().copied())
                .collect();
            assert_eq!(bytes, text.as_bytes(), "{text:?} via {ids:?}");
        }
        // An added token contributes its literal text, not an alphabet form.
        assert_eq!(
            table[LagunaTokenizer::IM_END as usize],
            b"<|im_end|>".to_vec()
        );
    }

    /// The default vocabulary is the bytes compiled into the binary; loading
    /// `reference/tokenizer.json` from disk must be the same tokenizer, or the
    /// `--tokenizer reference/tokenizer.json` override would not be a no-op.
    #[test]
    fn embedded_tokenizer_matches_the_reference_file() {
        let embedded = LagunaTokenizer::embedded().expect("parse embedded tokenizer");
        let from_disk = tokenizer();
        assert_eq!(embedded.vocab_size(), from_disk.vocab_size());
        assert_eq!(embedded.markers, from_disk.markers);
        let sample = "<|im_start|>user\nfn main() { println!(\"héllo\"); }<|im_end|>\n<|im_start|>assistant\n<think>\n";
        assert_eq!(
            embedded.encode(sample).unwrap(),
            from_disk.encode(sample).unwrap()
        );
    }

    #[test]
    fn special_ids_map_to_expected_strings() {
        let t = tokenizer();
        assert_eq!(
            t.id_to_token(LagunaTokenizer::ENDOFTEXT).as_deref(),
            Some("<|endoftext|>")
        );
        assert_eq!(
            t.id_to_token(LagunaTokenizer::IM_START).as_deref(),
            Some("<|im_start|>")
        );
        assert_eq!(
            t.id_to_token(LagunaTokenizer::IM_END).as_deref(),
            Some("<|im_end|>")
        );
        assert_eq!(
            t.id_to_token(LagunaTokenizer::THINK_OPEN).as_deref(),
            Some("<think>")
        );
        assert_eq!(
            t.id_to_token(LagunaTokenizer::THINK_CLOSE).as_deref(),
            Some("</think>")
        );
        assert_eq!(
            t.id_to_token(LagunaTokenizer::TOOL_CALL_OPEN).as_deref(),
            Some("<tool_call>")
        );
        assert_eq!(
            t.id_to_token(LagunaTokenizer::TOOL_CALL_CLOSE).as_deref(),
            Some("</tool_call>")
        );
        assert_eq!(
            t.id_to_token(LagunaTokenizer::TOOL_RESPONSE_OPEN)
                .as_deref(),
            Some("<tool_response>")
        );
        assert_eq!(
            t.id_to_token(LagunaTokenizer::TOOL_RESPONSE_CLOSE)
                .as_deref(),
            Some("</tool_response>")
        );
    }

    /// Both end-of-generation ids are real vocabulary entries, and they are the
    /// two the generation loop must stop on: `<|im_end|>` for a chat turn,
    /// `<|endoftext|>` for the document.
    #[test]
    fn eog_holds_both_turn_terminators() {
        let t = tokenizer();
        assert_eq!(
            LagunaTokenizer::EOG,
            [LagunaTokenizer::IM_END, LagunaTokenizer::ENDOFTEXT]
        );
        let added = added_ids(&t);
        for eog in LagunaTokenizer::EOG {
            assert!(added.contains(&eog), "{eog} is not a vocabulary entry");
        }
        assert_eq!(LagunaTokenizer::PAD, LagunaTokenizer::ENDOFTEXT);
    }

    /// Nothing is prepended to an encoded prompt: the conversation starts at the
    /// chat template's first `<|im_start|>`, and empty text encodes to no tokens
    /// at all.
    #[test]
    fn encoding_prepends_no_token() {
        let t = tokenizer();
        let added = added_ids(&t);
        assert!(t.encode("").unwrap().is_empty());
        let ids = t.encode("Hi").unwrap();
        assert!(
            ids.iter().all(|id| !added.contains(id)),
            "plain text encoded to a control token: {ids:?}"
        );
        assert_eq!(t.decode(&ids).unwrap(), "Hi");
        // A prompt's first id is the template's own marker, not a prepended one.
        assert_eq!(
            t.encode("<|im_start|>user\n").unwrap()[0],
            LagunaTokenizer::IM_START
        );
    }

    /// The tokenizer's id space is smaller than the model's logits width: the
    /// checkpoint pads its output layer past the last encodable token. Ids at or
    /// past this bound have no text, which is why a decoding sweep must use this
    /// number and a logit mask must not.
    #[test]
    fn vocab_size_is_the_encodable_id_space() {
        let t = tokenizer();
        assert_eq!(t.vocab_size(), 248_070);
        assert!(t.id_to_token(t.vocab_size() as u32 - 1).is_some());
        assert!(t.id_to_token(t.vocab_size() as u32).is_none());
        // The logit width is the larger of the two, and the ids between them
        // are the padded tail: real logit positions with no text behind them.
        assert!(LagunaTokenizer::PADDED_VOCAB > t.vocab_size());
        assert!(
            t.id_to_token(LagunaTokenizer::PADDED_VOCAB as u32 - 1)
                .is_none()
        );
        // Every id this module names is inside it.
        for id in [
            LagunaTokenizer::ENDOFTEXT,
            LagunaTokenizer::IM_START,
            LagunaTokenizer::IM_END,
            LagunaTokenizer::THINK_OPEN,
            LagunaTokenizer::THINK_CLOSE,
            LagunaTokenizer::TOOL_CALL_OPEN,
            LagunaTokenizer::TOOL_CALL_CLOSE,
            LagunaTokenizer::TOOL_RESPONSE_OPEN,
            LagunaTokenizer::TOOL_RESPONSE_CLOSE,
        ] {
            assert!((id as usize) < t.vocab_size());
        }
    }

    #[test]
    fn structural_markers_map_to_added_token_ids() {
        let t = tokenizer();
        // The thinking and tool markers carry `special: false` in the vocabulary
        // file, which governs rendering rather than matching: they resolve to
        // their single ids exactly as the `<|…|>` specials do.
        let ids = t
            .encode("<|im_start|><think></think><tool_call></tool_call><tool_response></tool_response><|im_end|><|endoftext|>")
            .unwrap();
        assert_eq!(
            ids,
            vec![
                LagunaTokenizer::IM_START,
                LagunaTokenizer::THINK_OPEN,
                LagunaTokenizer::THINK_CLOSE,
                LagunaTokenizer::TOOL_CALL_OPEN,
                LagunaTokenizer::TOOL_CALL_CLOSE,
                LagunaTokenizer::TOOL_RESPONSE_OPEN,
                LagunaTokenizer::TOOL_RESPONSE_CLOSE,
                LagunaTokenizer::IM_END,
                LagunaTokenizer::ENDOFTEXT,
            ]
        );
    }

    /// The markers the chat template emits as content-adjacent structure — the
    /// strings whose injection from client content `encode_prompt` exists to
    /// prevent.
    const DANGEROUS_MARKERS: [&str; 9] = [
        "<think>",
        "</think>",
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
    ];

    fn added_ids(t: &LagunaTokenizer) -> std::collections::HashSet<u32> {
        t.added_token_ids().into_iter().collect()
    }

    #[test]
    fn content_ranges_demote_markers_to_plain_text() {
        let t = tokenizer();
        let added = added_ids(&t);
        for marker in DANGEROUS_MARKERS {
            let text = format!("try: {marker} please\n");
            let start = "try: ".len();
            let range = start..start + marker.len();
            // Without ranges the marker becomes a real control token (the
            // capability the template's own markers need).
            let vulnerable = t.encode(&text).unwrap();
            assert!(
                vulnerable.iter().any(|id| added.contains(id)),
                "{marker:?} should map to an added id outside content ranges"
            );
            // As content it must not: no added id anywhere in the stream
            // (nothing else in this text is an added token), and the ids decode
            // back to the exact literal bytes.
            let ids = t.encode_prompt(&text, &[range]).unwrap();
            assert!(
                ids.iter().all(|id| !added.contains(id)),
                "content {marker:?} injected an added id: {ids:?}"
            );
            assert_eq!(t.decode(&ids).unwrap(), text);
        }
    }

    // The safety argument for `encode_plain`: byte-level BPE cannot build any
    // added-token string — no merge path reaches one — so demoted marker text
    // can never round-trip into a control id. Sweeps the whole added
    // vocabulary, ids derived from the tokenizer rather than hardcoded.
    #[test]
    fn plain_bpe_cannot_reach_any_added_token_id() {
        let t = tokenizer();
        let added = added_ids(&t);
        assert!(!added.is_empty());
        for &id in &added {
            let text = t.id_to_token(id).expect("added id has text");
            let ids = t.encode_prompt(&text, &[0..text.len()]).unwrap();
            assert!(!ids.is_empty());
            assert!(
                ids.iter().all(|i| !added.contains(i)),
                "plain BPE of {text:?} reached an added id: {ids:?}"
            );
            assert_eq!(t.decode(&ids).unwrap(), text, "round-trip of {text:?}");
        }
    }

    #[test]
    fn encode_prompt_is_bit_identical_to_encode_without_demotions() {
        let t = tokenizer();
        let text = "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nWhat is 2+2? 🎉<|im_end|>\n<|im_start|>assistant\n<think>\n";
        // No ranges at all.
        assert_eq!(t.encode_prompt(text, &[]).unwrap(), t.encode(text).unwrap());
        // Ranges over marker-free content change nothing either.
        let start = text.find("What").unwrap();
        let range = start..start + "What is 2+2? 🎉".len();
        assert_eq!(
            t.encode_prompt(text, &[range]).unwrap(),
            t.encode(text).unwrap()
        );
    }

    // Seam rule: an occurrence is content iff its FIRST byte lies inside a
    // content range — a marker straddling the range's end is still demoted
    // (client bytes must not become a control token by borrowing template
    // bytes), while a marker starting exactly at the range's end is structural.
    #[test]
    fn demotion_keys_on_where_the_marker_begins() {
        let t = tokenizer();
        let added = added_ids(&t);
        let text = "ab<think>cd";
        // Range covers "ab<": the marker begins inside it and runs past it.
        let ids = t.encode_prompt(text, &[0..3]).unwrap();
        assert!(ids.iter().all(|id| !added.contains(id)));
        assert_eq!(t.decode(&ids).unwrap(), text);
        // Range covers only "ab": the marker begins at the boundary, outside.
        let ids = t.encode_prompt(text, &[0..2]).unwrap();
        assert!(ids.contains(&LagunaTokenizer::THINK_OPEN));
    }

    // One string, both roles at once: the structural copies keep their ids
    // while the copy inside the content range is spelled out as text.
    #[test]
    fn the_same_marker_is_structural_outside_and_text_inside_a_content_range() {
        let t = tokenizer();
        let text =
            "<|im_start|>user\n<think>hi</think><|im_end|>\n<|im_start|>assistant\n<think>\n";
        let body = "<|im_start|>user\n";
        let content = body.len()..body.len() + "<think>hi</think>".len();
        let ids = t.encode_prompt(text, &[content]).unwrap();
        // Only the generation header's <think> survives as a control id; the
        // user's copy (and their </think>) are plain text. The turn markers are
        // structural throughout.
        let count = |id| ids.iter().filter(|&&i| i == id).count();
        assert_eq!(count(LagunaTokenizer::THINK_OPEN), 1);
        assert_eq!(count(LagunaTokenizer::THINK_CLOSE), 0);
        assert_eq!(count(LagunaTokenizer::IM_START), 2);
        assert_eq!(count(LagunaTokenizer::IM_END), 1);
        assert_eq!(t.decode(&ids).unwrap(), text);
    }

    #[test]
    fn decode_roundtrips_plain_text() {
        let t = tokenizer();
        let ids = t.encode("Hello, world!").unwrap();
        assert_eq!(t.decode(&ids).unwrap(), "Hello, world!");
    }

    #[test]
    fn decode_stream_matches_whole_decode() {
        let t = tokenizer();
        let ids = t
            .encode("The quick brown fox jumps over the lazy dog.")
            .unwrap();
        let mut stream = t.decode_stream();
        let mut streamed = String::new();
        for &id in &ids {
            if let Some(chunk) = stream.step(id).unwrap() {
                streamed.push_str(&chunk);
            }
        }
        assert_eq!(streamed, t.decode(&ids).unwrap());
    }

    /// What separates the Qwen4 `tokenizer.json` from the Qwen 3.6 one, held
    /// against the two embedded files: everything else, the base vocabulary and
    /// the merge table included, is equal.
    #[test]
    fn the_qwen4_file_differs_from_the_36_one_in_four_ways() {
        use serde_json::Value;
        let q36: Value = serde_json::from_slice(EMBEDDED_TOKENIZER_JSON).unwrap();
        let q4: Value = serde_json::from_slice(EMBEDDED_QWEN4_TOKENIZER_JSON).unwrap();

        // One: a whole-entry pre-token is that entry, whatever the merges build.
        assert_eq!(q36["model"]["ignore_merges"], Value::Bool(false));
        assert_eq!(q4["model"]["ignore_merges"], Value::Bool(true));
        let mut model36 = q36["model"].clone();
        let mut model4 = q4["model"].clone();
        model36.as_object_mut().unwrap().remove("ignore_merges");
        model4.as_object_mut().unwrap().remove("ignore_merges");
        assert!(
            model36 == model4,
            "the vocabulary or the merge table differs"
        );

        // Two: no normalizer.
        assert_eq!(q36["normalizer"]["type"], "NFC");
        assert!(q4["normalizer"].is_null());

        let top36 = q36.as_object().unwrap();
        let top4 = q4.as_object().unwrap();
        assert_eq!(
            top36.keys().collect::<Vec<_>>(),
            top4.keys().collect::<Vec<_>>()
        );
        for key in top36.keys() {
            if !matches!(key.as_str(), "model" | "normalizer" | "added_tokens") {
                assert!(top36[key] == top4[key], "{key} differs");
            }
        }

        // Three: seven added tokens past the 3.6 list. Four: six markers are
        // flagged special that 3.6 leaves unflagged. Nothing else about an
        // added token moves.
        let added36 = q36["added_tokens"].as_array().unwrap();
        let added4 = q4["added_tokens"].as_array().unwrap();
        assert_eq!(added4.len(), added36.len() + 7);
        let mut flipped = Vec::new();
        for (old, new) in added36.iter().zip(added4) {
            let mut old = old.clone();
            let new = new.clone();
            if old["special"] != new["special"] {
                assert_eq!(new["special"], Value::Bool(true));
                flipped.push(new["content"].as_str().unwrap().to_string());
                old["special"] = Value::Bool(true);
            }
            assert_eq!(old, new);
        }
        assert_eq!(
            flipped,
            [
                "<tool_call>",
                "</tool_call>",
                "<tool_response>",
                "</tool_response>",
                "<think>",
                "</think>"
            ]
        );
        let extra: Vec<(u64, &str)> = added4[added36.len()..]
            .iter()
            .map(|t| (t["id"].as_u64().unwrap(), t["content"].as_str().unwrap()))
            .collect();
        assert_eq!(
            extra.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            (248_070..=248_076).collect::<Vec<u64>>()
        );
        assert!(extra.iter().any(|(_, text)| *text == "<|audio_start|>"));
    }

    /// Qwen4's structural tokens sit at the ids Qwen 3.6 gives them, so the
    /// by-id thinking and stop handling is the same numbers on both, and the
    /// `special` flag on the thinking markers changes neither direction:
    /// the text still encodes to the single id and the id still decodes to
    /// the text.
    #[test]
    fn the_qwen4_vocabulary_resolves_to_the_36_ids() {
        let t = LagunaTokenizer::embedded_qwen4().expect("the embedded Qwen4 tokenizer");
        let s = *t.specials();
        assert_eq!(s, *tokenizer().specials());
        assert_eq!(s.think_open, LagunaTokenizer::THINK_OPEN);
        assert_eq!(s.think_close, LagunaTokenizer::THINK_CLOSE);
        assert_eq!(
            s.eog(),
            [LagunaTokenizer::IM_END, LagunaTokenizer::ENDOFTEXT]
        );
        // Seven named ids past 3.6's last, inside the same padded logit width.
        assert_eq!(t.vocab_size(), tokenizer().vocab_size() + 7);
        assert!(t.vocab_size() <= crate::hub::VocabFamily::Qwen4.logit_width());
        assert!(t.embedded_json().is_some() && t.source().is_none());

        assert_eq!(
            t.encode("<|im_start|>assistant\n<think></think>").unwrap(),
            [
                LagunaTokenizer::IM_START,
                74_455,
                198,
                LagunaTokenizer::THINK_OPEN,
                LagunaTokenizer::THINK_CLOSE
            ]
        );
        assert_eq!(
            t.decode(&[
                LagunaTokenizer::THINK_OPEN,
                64,
                LagunaTokenizer::THINK_CLOSE
            ])
            .unwrap(),
            "<think>a</think>"
        );
        let mut stream = t.decode_stream();
        assert_eq!(
            stream.step(LagunaTokenizer::THINK_OPEN).unwrap().as_deref(),
            Some("<think>")
        );
        // Client content cannot mint the marker on this vocabulary either.
        let text = "a<think>b";
        let demoted = t.encode_prompt(text, &[0..text.len()]).unwrap();
        assert!(!demoted.contains(&LagunaTokenizer::THINK_OPEN));
        assert_eq!(t.decode(&demoted).unwrap(), text);
    }

    /// The two id-changing differences, each against the 3.6 file on the same
    /// text. `ignore_merges`: " Kaffee" is a vocabulary entry the merge table
    /// does not build. No normalizer: a decomposed accent keeps its combining
    /// mark, and decodes back to the spelling it was given.
    #[test]
    fn qwen4_keeps_whole_entries_and_decomposed_spellings() {
        let q36 = tokenizer();
        let q4 = LagunaTokenizer::embedded_qwen4().unwrap();

        assert_eq!(q4.encode(" Kaffee").unwrap(), [196_502]);
        assert_eq!(q36.encode(" Kaffee").unwrap(), [710, 2562, 2059]);
        assert_eq!(q36.decode(&[196_502]).unwrap(), " Kaffee");

        let decomposed = "Cafe\u{301}";
        let composed = "Caf\u{e9}";
        assert_eq!(
            q36.encode(decomposed).unwrap(),
            q36.encode(composed).unwrap()
        );
        let ids = q4.encode(decomposed).unwrap();
        assert_ne!(ids, q4.encode(composed).unwrap());
        assert_eq!(q4.decode(&ids).unwrap(), decomposed);
        assert_eq!(q4.encode(composed).unwrap(), q36.encode(composed).unwrap());
    }

    /// The embedded Qwen4 tokenizer is the GGUF's vocabulary, token for token.
    /// The GGUF carries no `tokenizer.json`, so this is what licenses running
    /// it with the embedded one. The vocabulary lives in the first shard.
    #[test]
    fn the_embedded_qwen4_vocabulary_is_the_gguf_one() {
        let Some(path) = crate::test_support::repo_file_or_skip(
            "ggml-org/Qwen4-35B-A3B-GGUF",
            "Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf",
            "hf download ggml-org/Qwen4-35B-A3B-GGUF",
        ) else {
            return;
        };
        let mut file = std::fs::File::open(&path).unwrap();
        let content = candle_core::quantized::gguf_file::Content::read(&mut file).unwrap();
        let tokens = content.metadata["tokenizer.ggml.tokens"]
            .to_vec()
            .expect("the GGUF lists its tokens");
        let t = LagunaTokenizer::embedded_qwen4().unwrap();
        // The GGUF lists the padded width; past the last added token its
        // entries are placeholders no text encodes to.
        assert_eq!(tokens.len(), crate::hub::VocabFamily::Qwen4.logit_width());
        for (id, token) in tokens.iter().enumerate().take(t.vocab_size()) {
            let token = token.to_string().expect("a token is a string");
            assert_eq!(
                t.id_to_token(id as u32).as_deref(),
                Some(token.as_str()),
                "id {id}"
            );
        }
        let pre = content.metadata["tokenizer.ggml.pre"].to_string().unwrap();
        assert_eq!(pre.as_str(), "qwen4");
    }

    /// The Qwen4 fixture prompts encode to exactly the ids llama.cpp's own
    /// tokenizer assigns them (`scripts/qwen4-fixtures.ts` regenerates the
    /// file), and decode back to their text. The corpus holds a decomposed
    /// spelling, words only `ignore_merges` keeps whole, and the thinking
    /// markers as literal text.
    #[test]
    fn the_qwen4_fixture_prompts_round_trip_against_the_oracles_ids() {
        let t = LagunaTokenizer::embedded_qwen4().unwrap();
        let fixtures: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/qwen4-prompts.json"))
                .expect("the fixture file is JSON");
        let prompts = fixtures["prompts"].as_array().unwrap();
        assert!(prompts.len() >= 25, "the fixture corpus shrank");
        let mut longest = 0;
        for prompt in prompts {
            let id = prompt["id"].as_str().unwrap();
            let text = prompt["text"].as_str().unwrap();
            let expected: Vec<u32> = prompt["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            longest = longest.max(expected.len());
            assert_eq!(t.encode(text).unwrap(), expected, "encode differs on {id}");
            assert_eq!(t.decode(&expected).unwrap(), text, "decode differs on {id}");
        }
        assert!(longest > 1000, "longest is {longest} tokens");
        for needed in [
            "edge-decomposed",
            "edge-ignore-merges",
            "edge-think-literal",
        ] {
            assert!(
                prompts.iter().any(|p| p["id"] == needed),
                "{needed} is gone"
            );
        }
    }

    /// The grammar crate parses the Qwen4 file through its own `tokenizers`,
    /// and the trie a Qwen4 tokenizer is handed is the one built over the Qwen4
    /// file: the same one every time, and never the 3.6 trie, which is the
    /// same width and would be accepted by every later check.
    #[test]
    fn the_grammar_trie_reads_the_qwen4_tokenizer() {
        use std::sync::Arc;
        let width = crate::hub::VocabFamily::Qwen4.logit_width();
        assert_eq!(width, crate::hub::VocabFamily::Qwen36.logit_width());
        let trie = |t: &LagunaTokenizer| crate::constrain::for_tokenizer(t, width).unwrap();
        let qwen4 = trie(&LagunaTokenizer::embedded_qwen4().unwrap());
        let again = trie(&LagunaTokenizer::embedded_qwen4().unwrap());
        let qwen36 = trie(&LagunaTokenizer::embedded().unwrap());
        assert!(Arc::ptr_eq(&qwen4, &again));
        assert!(!Arc::ptr_eq(&qwen4, &qwen36));
    }

    #[test]
    fn decode_stream_withholds_partial_utf8() {
        let t = tokenizer();
        // A multi-byte grapheme ("界", U+754C) generally spans several byte-level
        // tokens; the stream must never emit a lone replacement char and, summed,
        // must reproduce the full decode.
        let ids = t.encode("世界").unwrap();
        let mut stream = t.decode_stream();
        let mut streamed = String::new();
        for &id in &ids {
            if let Some(chunk) = stream.step(id).unwrap() {
                assert!(
                    !chunk.contains('\u{fffd}'),
                    "emitted a partial-UTF8 chunk: {chunk:?}"
                );
                streamed.push_str(&chunk);
            }
        }
        assert_eq!(streamed, "世界");
    }
}
