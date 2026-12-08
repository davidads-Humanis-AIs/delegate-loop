//! Reference client for OpenAI-compatible chat/completions.

use crate::*;
use reqwest::{Client, Url};

pub const OPENROUTER_ENDPOINT: &str = "https://openrouter.ai/api/v1/chat/completions";
const MAX_REPLY_BYTES: usize = 2 * 1024 * 1024;

pub struct ChatConfig {
    /// Full URL ending in the chat completions resource.
    pub endpoint: String,
    pub model: String,
    pub api_key: Option<String>,
    /// Optional OpenRouter provider preferences, e.g. `{"zdr":true}`.
    pub provider: Option<Arguments>,
    /// Optional per-request ceiling, separate from the run's reported token cap.
    pub max_completion_tokens: Option<u32>,
}

pub struct ChatClient {
    http: Client,
    endpoint: Url,
    config: ChatConfig,
}

pub fn is_openrouter(endpoint: &str) -> bool {
    Url::parse(endpoint).is_ok_and(|url| {
        url.scheme() == "https" && url.host_str() == Some("openrouter.ai") && url.port().is_none()
    })
}

impl ChatClient {
    pub fn new(config: ChatConfig) -> Result<Self, String> {
        let endpoint = Url::parse(&config.endpoint).map_err(|_| "Invalid chat endpoint URL.")?;
        let trusted_transport = endpoint.scheme() == "https"
            || (endpoint.scheme() == "http"
                && endpoint.host_str().is_some_and(|h| {
                    h == "localhost"
                        || h.trim_matches(['[', ']'])
                            .parse::<std::net::IpAddr>()
                            .is_ok_and(|ip| ip.is_loopback())
                }));
        if !trusted_transport
            || endpoint.host().is_none()
            || !endpoint.username().is_empty()
            || endpoint.password().is_some()
            || endpoint.query().is_some()
            || endpoint.fragment().is_some()
        {
            return Err("Use a full HTTPS endpoint, or HTTP on loopback, with no URL credentials, query or fragment.".into());
        }
        if config.model.trim().is_empty() || config.max_completion_tokens == Some(0) {
            return Err(
                "A nonempty model and a positive completion cap (if set) are required.".into(),
            );
        }
        let http = Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .retry(reqwest::retry::never())
            .build()
            .map_err(|_| "Could not initialize the HTTP client.")?;
        Ok(Self {
            http,
            endpoint,
            config,
        })
    }
}

// The response is untrusted. In particular a filter/length stop can contain
// parseable tool calls; those bytes must not become a ToolTurn.
fn decode_reply(response: Value) -> ModelReply {
    let accounting = &response["usage"];
    let usage = RoundUsage {
        tokens: accounting["total_tokens"].as_u64().or_else(|| {
            accounting["prompt_tokens"]
                .as_u64()?
                .checked_add(accounting["completion_tokens"].as_u64()?)
        }),
        cost_usd: accounting["cost"].as_f64(),
    };
    let stopped = |reason, detail: &str| ModelReply {
        turn: ModelTurn::Stopped {
            reason,
            detail: detail.into(),
        },
        usage,
    };
    if !response["error"].is_null() {
        let code = &response["error"]["code"];
        if code == "content_filter" || code == "moderation" {
            return stopped(ModelStop::Refused, "The provider filtered the request.");
        }
        return stopped(
            ModelStop::ProviderError,
            "The provider returned an error in the response body.",
        );
    }
    let Some([choice]) = response["choices"].as_array().map(Vec::as_slice) else {
        return stopped(
            ModelStop::InvalidReply,
            "The response did not contain exactly one choice.",
        );
    };
    let message = &choice["message"];
    let finish = choice["finish_reason"].as_str();
    let native = choice["native_finish_reason"].as_str();
    if finish == Some("content_filter")
        || matches!(native, Some("content_filter" | "refusal"))
        || message.get("refusal").is_some_and(|r| match r {
            Value::Null => false,
            Value::String(s) => !s.is_empty(),
            _ => true,
        })
    {
        return stopped(
            ModelStop::Refused,
            "The model refused or the provider filtered its reply.",
        );
    }
    match finish {
        Some("length") => {
            return stopped(
                ModelStop::Truncated,
                "The reply reached the provider's output limit.",
            )
        }
        Some("error") => {
            return stopped(
                ModelStop::ProviderError,
                "The provider marked the reply as an error.",
            )
        }
        _ => (),
    }
    if !choice["error"].is_null() {
        return stopped(
            ModelStop::ProviderError,
            "The provider marked the choice as an error.",
        );
    }
    if message["role"] != "assistant" {
        return stopped(ModelStop::InvalidReply, "Expected an assistant message.");
    }
    let content = message["content"].as_str().map(str::to_owned);
    let calls = &message["tool_calls"];
    let turn = match finish {
        Some("stop") if calls.is_null() || calls.as_array().is_some_and(Vec::is_empty) => {
            match content {
                Some(text) => ModelTurn::Final(text),
                None => return stopped(ModelStop::InvalidReply, "No final text was returned."),
            }
        }
        Some("tool_calls" | "stop") => {
            let Some(calls) = calls.as_array().filter(|v| !v.is_empty()) else {
                return stopped(
                    ModelStop::InvalidReply,
                    "The provider marked an empty tool batch.",
                );
            };
            let mut parsed = Vec::with_capacity(calls.len());
            for call in calls {
                let (Some(id), Some(name), Some(arguments)) = (
                    call["id"].as_str(),
                    call["function"]["name"].as_str(),
                    call["function"]["arguments"].as_str(),
                ) else {
                    return stopped(
                        ModelStop::InvalidReply,
                        "A tool call is missing its ID, name, or argument string.",
                    );
                };
                if call.get("type").is_some_and(|kind| kind != "function") {
                    return stopped(
                        ModelStop::InvalidReply,
                        "Only function tool calls are supported.",
                    );
                }
                parsed.push(ToolCall {
                    id: id.into(),
                    name: name.into(),
                    arguments: arguments.into(),
                });
            }
            ModelTurn::Tools(ToolTurn {
                content,
                calls: parsed,
                continuation: message
                    .get("reasoning_details")
                    .filter(|v| !v.is_null())
                    .cloned(),
            })
        }
        _ => {
            return stopped(
                ModelStop::InvalidReply,
                "Unexpected finish reason or call shape; no tools were run.",
            )
        }
    };
    ModelReply { turn, usage }
}

#[derive(Serialize)]
struct Function<'a> {
    name: &'a str,
    arguments: &'a str,
}

#[derive(Serialize)]
struct WireTool<T> {
    #[serde(rename = "type")]
    kind: &'static str,
    function: T,
}

#[derive(Serialize)]
struct WireCall<'a> {
    id: &'a str,
    #[serde(flatten)]
    tool: WireTool<Function<'a>>,
}

#[derive(Serialize)]
#[serde(tag = "role", rename_all = "snake_case")]
enum WireMessage<'a> {
    System {
        content: &'a str,
    },
    User {
        content: &'a str,
    },
    #[serde(rename = "assistant")]
    AssistantText {
        content: &'a str,
    },
    Assistant {
        content: Option<&'a str>,
        tool_calls: Vec<WireCall<'a>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        reasoning_details: Option<&'a Value>,
    },
    Tool {
        tool_call_id: &'a str,
        content: String,
    },
}

#[derive(Serialize)]
struct WireRequest<'a> {
    model: &'a str,
    messages: Vec<WireMessage<'a>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<WireTool<&'a ToolDefinition>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    parallel_tool_calls: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    provider: Option<&'a Arguments>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_completion_tokens: Option<u32>,
}

impl<'a> WireRequest<'a> {
    fn new(config: &'a ChatConfig, request: ModelRequest<'a>) -> Result<Self, serde_json::Error> {
        let messages = request
            .messages
            .iter()
            .map(|m| {
                Ok(match m {
                    Message::System(s) => WireMessage::System { content: s },
                    Message::User(s) => WireMessage::User { content: s },
                    Message::AssistantFinal(s) => WireMessage::AssistantText { content: s },
                    Message::Assistant(t) => WireMessage::Assistant {
                        content: t.content.as_deref(),
                        tool_calls: t
                            .calls
                            .iter()
                            .map(|c| WireCall {
                                id: &c.id,
                                tool: WireTool {
                                    kind: "function",
                                    function: Function {
                                        name: &c.name,
                                        arguments: &c.arguments,
                                    },
                                },
                            })
                            .collect(),
                        reasoning_details: t.continuation.as_ref(),
                    },
                    Message::Tool { call_id, result } => WireMessage::Tool {
                        tool_call_id: call_id,
                        content: serde_json::to_string(result)?,
                    },
                })
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            model: &config.model,
            messages,
            tools: request
                .tools
                .iter()
                .map(|d| WireTool {
                    kind: "function",
                    function: d,
                })
                .collect(),
            parallel_tool_calls: (!request.tools.is_empty() && !request.tool_choice_none)
                .then_some(true),
            tool_choice: request.tool_choice_none.then_some("none"),
            usage: is_openrouter(&config.endpoint).then(|| serde_json::json!({"include":true})),
            provider: config.provider.as_ref(),
            max_completion_tokens: config.max_completion_tokens,
        })
    }
}

impl ModelClient for ChatClient {
    async fn reply(
        &self,
        request: ModelRequest<'_>,
        context: CallContext,
    ) -> Result<ModelReply, String> {
        let wire = WireRequest::new(&self.config, request)
            .map_err(|_| "Could not encode chat messages.")?;
        let mut attempts = 0u32;
        let mut response = loop {
            let remaining = context.remaining();
            if remaining.is_zero() {
                return Err("Deadline expired before sending the model request.".into());
            }
            let mut req = self
                .http
                .post(self.endpoint.clone())
                .timeout(remaining)
                .json(&wire);
            if let Some(key) = &self.config.api_key {
                req = req.bearer_auth(key);
            }
            match req.send().await {
                Ok(response) if response.status().is_success() => break response,
                Ok(response) => {
                    let status = response.status();
                    let retryable = status.as_u16() == 408
                        || status.as_u16() == 429
                        || status.is_server_error();
                    if !retryable || attempts >= 2 {
                        return Err(format!("Chat endpoint returned HTTP {}.", status.as_u16()));
                    }
                    let delay =
                        retry_after(response.headers()).unwrap_or_else(|| backoff(attempts));
                    wait_retry(delay, context).await?;
                }
                Err(error) => {
                    if attempts >= 2 || !(error.is_connect() || error.is_timeout()) {
                        return Err("Chat request failed (connect, transport, or timeout).".into());
                    }
                    wait_retry(backoff(attempts), context).await?;
                }
            }
            attempts += 1;
        };
        let mut body = Vec::new();
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|_| "Chat response body could not be read.")?
        {
            if chunk.len() > MAX_REPLY_BYTES - body.len() {
                return Err("Chat response exceeded the 2 MiB safety cap.".into());
            }
            body.extend_from_slice(&chunk);
        }
        let value =
            serde_json::from_slice(&body).map_err(|_| "Chat response body was not valid JSON.")?;
        Ok(decode_reply(value))
    }
}

fn backoff(attempt: u32) -> std::time::Duration {
    std::time::Duration::from_millis(100 * (1u64 << attempt.min(4)))
}

fn retry_after(headers: &reqwest::header::HeaderMap) -> Option<std::time::Duration> {
    let value = headers
        .get(reqwest::header::RETRY_AFTER)?
        .to_str()
        .ok()?
        .trim();
    if let Ok(seconds) = value.parse::<u64>() {
        return Some(std::time::Duration::from_secs(seconds));
    }
    let date = httpdate::parse_http_date(value).ok()?;
    Some(
        date.duration_since(std::time::SystemTime::now())
            .unwrap_or_default(),
    )
}

async fn wait_retry(delay: std::time::Duration, context: CallContext) -> Result<(), String> {
    let remaining = context.remaining();
    // A retry cannot start once the requested delay consumes the deadline.
    if remaining.is_zero() || delay >= remaining {
        return Err("Retry delay exceeds the remaining deadline.".into());
    }
    tokio::time::sleep(delay).await;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn refuses_parseable_tool_calls_on_filter_length_and_unknown_finish() {
        let call = json!({"id":"valid","type":"function","function":{"name":"list_dir","arguments":"{\"path\":\".\"}"}});
        for (reason, expected) in [
            ("content_filter", ModelStop::Refused),
            ("length", ModelStop::Truncated),
            ("future_reason", ModelStop::InvalidReply),
        ] {
            let reply = decode_reply(
                json!({"choices":[{"finish_reason":reason,"message":{"role":"assistant","tool_calls":[call]}}],"usage":{"total_tokens":19}}),
            );
            assert!(matches!(reply.turn, ModelTurn::Stopped { reason, .. } if reason == expected));
            assert_eq!(reply.usage.tokens, Some(19));
        }
    }
    #[test]
    fn wire_requests_openrouter_accounting_and_last_round_none() {
        let config = ChatConfig {
            endpoint: OPENROUTER_ENDPOINT.into(),
            model: "fixture".into(),
            api_key: None,
            provider: None,
            max_completion_tokens: None,
        };
        let messages = vec![Message::User("task".into())];
        let req = ModelRequest {
            messages: &messages,
            tools: &[],
            tool_choice_none: true,
        };
        let wire = serde_json::to_value(WireRequest::new(&config, req).unwrap()).unwrap();
        assert_eq!(wire["usage"]["include"], true);
        assert_eq!(wire["tool_choice"], "none");
        assert!(wire.get("tools").is_none());
        let custom = ChatConfig {
            endpoint: "http://127.0.0.1:1/v1/chat/completions".into(),
            ..config
        };
        assert!(
            serde_json::to_value(WireRequest::new(&custom, req).unwrap())
                .unwrap()
                .get("usage")
                .is_none()
        );
    }

    #[test]
    fn accepts_empty_refusal_stop_with_tools_and_missing_type() {
        let base = json!({"choices":[{"finish_reason":"stop","message":{"role":"assistant","refusal":"","tool_calls":[{"id":"c1","function":{"name":"read_file","arguments":"{}"}}]}}]});
        assert!(matches!(
            decode_reply(base.clone()).turn,
            ModelTurn::Tools(_)
        ));
        let mut denied = base.clone();
        denied["choices"][0]["message"]["refusal"] = "no".into();
        assert!(matches!(
            decode_reply(denied).turn,
            ModelTurn::Stopped {
                reason: ModelStop::Refused,
                ..
            }
        ));
        let mut wrong = base;
        wrong["choices"][0]["message"]["tool_calls"][0]["type"] = "other".into();
        assert!(matches!(
            decode_reply(wrong).turn,
            ModelTurn::Stopped {
                reason: ModelStop::InvalidReply,
                ..
            }
        ));
    }

    fn read_request(mut socket: &std::net::TcpStream) {
        use std::io::{BufRead, BufReader, Read};
        socket
            .set_read_timeout(Some(std::time::Duration::from_secs(2)))
            .unwrap();
        let mut read = BufReader::new(&mut socket);
        let mut line = String::new();
        read.read_line(&mut line).unwrap();
        let mut length = 0usize;
        loop {
            line.clear();
            assert_ne!(read.read_line(&mut line).unwrap(), 0);
            if line == "\r\n" {
                break;
            }
            if let Some((name, value)) = line.split_once(':') {
                if name.eq_ignore_ascii_case("content-length") {
                    length = value.trim().parse().unwrap();
                }
            }
        }
        let mut body = vec![0; length];
        read.read_exact(&mut body).unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&body).unwrap()["model"],
            "fixture"
        );
    }

    #[tokio::test]
    async fn retries_429_and_503_but_never_retries_a_refusal() {
        use std::io::Write;
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!(
            "http://{}/v1/chat/completions",
            listener.local_addr().unwrap()
        );
        let server = std::thread::spawn(move || {
            for (status,body) in [
                ("429 Too Many Requests", "{}".to_owned()),
                ("503 Service Unavailable", "{}".to_owned()),
                ("200 OK", json!({"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"done"}}],"usage":{"total_tokens":1}}).to_string()),
            ] {
                let (mut socket,_) = listener.accept().unwrap(); read_request(&socket);
                write!(socket,"HTTP/1.1 {status}\r\nRetry-After: 0\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len()).unwrap();
            }
        });
        let client = ChatClient::new(ChatConfig {
            endpoint,
            model: "fixture".into(),
            api_key: None,
            provider: None,
            max_completion_tokens: None,
        })
        .unwrap();
        let messages = vec![Message::User("task".into())];
        let result = client
            .reply(
                ModelRequest {
                    messages: &messages,
                    tools: &[],
                    tool_choice_none: true,
                },
                CallContext {
                    deadline: Instant::now() + std::time::Duration::from_secs(5),
                },
            )
            .await
            .unwrap();
        assert!(matches!(result.turn,ModelTurn::Final(ref s) if s == "done"));
        server.join().unwrap();
        let refusal = decode_reply(
            json!({"choices":[{"finish_reason":"content_filter","message":{"role":"assistant","content":"x"}}]}),
        );
        assert!(matches!(
            refusal.turn,
            ModelTurn::Stopped {
                reason: ModelStop::Refused,
                ..
            }
        ));
    }

    #[tokio::test]
    async fn retry_after_is_bounded_and_http_date_is_parsed() {
        let mut h = reqwest::header::HeaderMap::new();
        h.insert(reqwest::header::RETRY_AFTER, "123".parse().unwrap());
        assert_eq!(retry_after(&h), Some(std::time::Duration::from_secs(123)));
        let date = httpdate::fmt_http_date(
            std::time::SystemTime::now() + std::time::Duration::from_secs(60),
        );
        h.insert(reqwest::header::RETRY_AFTER, date.parse().unwrap());
        assert!(retry_after(&h).unwrap().as_secs() >= 58);
        let context = CallContext {
            deadline: Instant::now() + std::time::Duration::from_millis(10),
        };
        assert!(wait_retry(std::time::Duration::from_secs(1), context)
            .await
            .is_err());
    }
}
