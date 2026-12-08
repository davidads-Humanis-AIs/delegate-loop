#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::{future::Future, time::Duration};
use tokio::time::Instant;

#[cfg(feature = "chat")]
pub mod chat;
#[cfg(feature = "local-files")]
pub mod files;
mod run;
pub use run::{run, run_with_cancel, ConfigError};

pub type Arguments = Map<String, Value>;

#[derive(Clone, Debug, Serialize)]
pub struct ToolDefinition {
    pub name: String,
    pub description: String,
    /// The model-facing JSON Schema. The executor still validates actual calls.
    pub parameters: Value,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// Exact UTF-8 JSON argument string from the model; hashed before parsing.
    pub arguments: String,
}

#[derive(Debug)]
pub struct ToolTurn {
    pub content: Option<String>,
    pub calls: Vec<ToolCall>,
    /// Opaque adapter state carried back to the same model, not reported.
    pub continuation: Option<Value>,
}

#[derive(Debug)]
pub enum Message {
    System(String),
    User(String),
    Assistant(ToolTurn),
    /// A previous unverified final response, included when requesting repair.
    AssistantFinal(String),
    Tool {
        call_id: String,
        result: ToolResult,
    },
}

#[derive(Clone, Copy)]
pub struct ModelRequest<'a> {
    pub messages: &'a [Message],
    pub tools: &'a [ToolDefinition],
    /// Explicitly prohibit tool calls, for example on the final model round.
    pub tool_choice_none: bool,
}

#[derive(Debug)]
pub enum ModelTurn {
    Tools(ToolTurn),
    Final(String),
    Stopped { reason: ModelStop, detail: String },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelStop {
    Refused,
    Truncated,
    InvalidReply,
    ProviderError,
}

#[derive(Debug)]
pub struct ModelReply {
    pub turn: ModelTurn,
    pub usage: RoundUsage,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct RoundUsage {
    /// Input plus output, including any cached or reasoning tokens as reported.
    pub tokens: Option<u64>,
    pub cost_usd: Option<f64>,
}

/// Adapters should yield, honor the deadline, and return only safe diagnostics.
/// Dropping an adapter future does not guarantee cancellation of its effects.
#[derive(Clone, Copy, Debug)]
pub struct CallContext {
    pub deadline: Instant,
}

impl CallContext {
    pub fn remaining(self) -> Duration {
        self.deadline.saturating_duration_since(Instant::now())
    }
}

pub trait ModelClient: Sync {
    fn reply(
        &self,
        request: ModelRequest<'_>,
        context: CallContext,
    ) -> impl Future<Output = Result<ModelReply, String>> + Send;
}

/// Core-issued identifiers for a call. The executor gets the prospective first
/// observation ID; the evidence sink gets the exact ID of each observation.
#[derive(Clone, Copy, Debug)]
pub struct CallInfo<'a> {
    pub round: u32,
    pub call_id: &'a str,
    pub citation_id: &'a str,
}

pub trait ToolExecutor: Sync {
    fn definitions(&self) -> Vec<ToolDefinition>;

    /// The executor must authorize each call; schemas are not permission checks.
    fn execute(
        &self,
        tool: &str,
        args: Arguments,
        info: CallInfo<'_>,
        context: CallContext,
    ) -> impl Future<Output = Result<ToolOutput, ToolError>> + Send;
}

#[derive(Debug)]
pub struct ToolOutput {
    /// Explicit model-facing data. Untrusted data should stay in this field,
    /// not be interpolated into system instructions or tool schemas.
    pub view: Value,
    /// Raw observations passed only to the evidence sink, not sent to the model.
    pub observations: Vec<Observation>,
}

#[derive(Debug)]
pub enum ToolError {
    Refused(String),
    InvalidArguments(String),
    Failed(String),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ByteRange {
    pub start: u64,
    pub end_exclusive: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LineRange {
    pub first: u64,
    pub last: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceSpan {
    /// Application-defined, shareable source label (e.g. `0:after.log`).
    pub source: String,
    pub bytes: Option<ByteRange>,
    pub lines: Option<LineRange>,
}

#[derive(Debug)]
pub struct Observation {
    pub span: SourceSpan,
    pub bytes: Vec<u8>,
}

pub struct EvidenceWrite<'a> {
    pub info: CallInfo<'a>,
    pub tool: &'a str,
    pub args_sha256: &'a str,
    pub observation: &'a Observation,
    pub sha256: &'a str,
}

pub trait EvidenceSink: Sync {
    /// A successful return attests that the exact bytes are available at this
    /// locator. The locator stays out of the model-facing conversation.
    fn save(
        &self,
        evidence: EvidenceWrite<'_>,
        context: CallContext,
    ) -> impl Future<Output = Result<String, String>> + Send;
}

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub max_rounds: u32,
    pub max_tool_calls: usize,
    pub max_parallel_calls: usize,
    /// Maximum serialized JSON bytes in a single executor view.
    pub max_view_bytes: usize,
    pub wall_timeout: Duration,
    pub max_tokens: Option<u64>,
    pub max_cost_usd: Option<f64>,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_rounds: 6,
            max_tool_calls: 32,
            max_parallel_calls: 4,
            max_view_bytes: 64 * 1024,
            wall_timeout: Duration::from_secs(90),
            max_tokens: None,
            max_cost_usd: None,
        }
    }
}

pub trait BudgetPolicy: Sync {
    fn limits(&self) -> Limits;

    /// Called immediately before each model request, after the local limits.
    /// Implementations can reserve for the entire in-flight request here.
    fn before_request(
        &self,
        _request: ModelRequest<'_>,
        _usage: &Usage,
        _context: CallContext,
    ) -> impl Future<Output = Result<(), String>> + Send {
        std::future::ready(Ok(()))
    }
}

impl BudgetPolicy for Limits {
    fn limits(&self) -> Limits {
        *self
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Usage {
    pub rounds: u32,
    /// Calls admitted to the tool budget, including errors or cancelled calls.
    pub calls: usize,
    /// Subtotal of rounds reporting tokens, null when none reported.
    pub tokens: Option<u64>,
    pub token_rounds: u32,
    /// Subtotal of rounds reporting cost, null when none reported.
    pub cost_usd: Option<f64>,
    pub cost_rounds: u32,
    pub elapsed_ms: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Citation {
    pub id: String,
    #[serde(flatten)]
    pub span: SourceSpan,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceRef {
    #[serde(flatten)]
    pub citation: Citation,
    pub tool: String,
    pub args_sha256: String,
    pub sha256: String,
    pub locator: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum FailureKind {
    Refused,
    InvalidArguments,
    UnknownTool,
    ToolFailed,
    EvidenceFailed,
    Timeout,
    Cancelled,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CallError {
    pub kind: FailureKind,
    pub message: String,
}

#[derive(Debug, Serialize)]
pub struct ToolResult {
    pub ok: bool,
    pub view: Option<Value>,
    pub evidence: Vec<Citation>,
    pub errors: Vec<CallError>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CallReceipt {
    pub round: u32,
    pub id: String,
    pub tool: String,
    pub args_sha256: String,
    pub ok: bool,
    pub refs: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Failure {
    pub round: u32,
    pub call_id: String,
    #[serde(flatten)]
    pub error: CallError,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Claim {
    pub text: String,
    pub refs: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum StopReason {
    RoundLimit,
    ToolCallLimit,
    WallTimeout,
    TokenLimit,
    CostLimit,
    UsageUnavailable,
    BudgetDeclined,
    ModelRefused,
    ModelTruncated,
    ModelError,
    Protocol,
    WorkerIncomplete,
    Cancelled,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
#[non_exhaustive]
pub enum Status {
    Complete,
    Incomplete { reason: StopReason, detail: String },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RejectedClaim {
    pub text: String,
    pub refs: Vec<String>,
    pub bad_refs: Vec<String>,
    pub reason: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Report {
    pub status: Status,
    /// Rendered cited claims. On an interruption this is the last valid draft.
    pub answer: String,
    pub claims: Vec<Claim>,
    /// Invalid claims are excluded from `claims` and recorded for inspection.
    #[serde(default)]
    pub rejected_claims: Vec<RejectedClaim>,
    /// Raw final replies are unverified model output, including failed drafts.
    #[serde(default)]
    pub unverified_finals: Vec<String>,
    /// Accounting gaps or limits detected after a final reply was received.
    #[serde(default)]
    pub warnings: Vec<String>,
    pub evidence: Vec<EvidenceRef>,
    pub calls: Vec<CallReceipt>,
    pub failures: Vec<Failure>,
    pub usage: Usage,
}

pub(crate) fn sha256(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut hex = String::with_capacity(64);
    for &byte in Sha256::digest(bytes).iter() {
        hex.push(HEX[(byte >> 4) as usize] as char);
        hex.push(HEX[(byte & 15) as usize] as char);
    }
    hex
}
