use delegate_loop::*;
use serde_json::json;
use std::{
    collections::VecDeque,
    sync::{
        atomic::{AtomicUsize, Ordering::SeqCst},
        Mutex,
    },
    time::Duration,
};

type Step = Box<dyn for<'a> FnOnce(ModelRequest<'a>) -> ModelReply + Send>;

struct Script(Mutex<VecDeque<Step>>);

impl Script {
    fn new(steps: Vec<Step>) -> Self {
        Self(Mutex::new(steps.into()))
    }
    fn left(&self) -> usize {
        self.0.lock().unwrap().len()
    }
}

impl ModelClient for Script {
    async fn reply(&self, req: ModelRequest<'_>, _: CallContext) -> Result<ModelReply, String> {
        let next = self
            .0
            .lock()
            .unwrap()
            .pop_front()
            .expect("unexpected model round");
        Ok(next(req))
    }
}

fn call(id: &str, delay: u64) -> ToolCall {
    ToolCall {
        id: id.into(),
        name: "observe".into(),
        arguments: json!({"label":id, "delay_ms":delay}).to_string(),
    }
}

fn reply(turn: ModelTurn) -> ModelReply {
    ModelReply {
        turn,
        usage: RoundUsage {
            tokens: Some(100),
            cost_usd: Some(0.01),
        },
    }
}

fn batch(calls: Vec<ToolCall>, content: Option<String>) -> ModelReply {
    reply(ModelTurn::Tools(ToolTurn {
        content,
        calls,
        continuation: None,
    }))
}

fn draft(text: &str, refs: &[&str]) -> String {
    json!({"claims":[{"text":text,"refs":refs}]}).to_string()
}

fn results(request: ModelRequest<'_>) -> Vec<(&str, &ToolResult)> {
    request
        .messages
        .iter()
        .filter_map(|m| {
            if let Message::Tool { call_id, result } = m {
                Some((&**call_id, result))
            } else {
                None
            }
        })
        .collect()
}

#[derive(Default)]
struct Fixture {
    started: Mutex<Vec<String>>,
    finished: Mutex<Vec<String>>,
    active: AtomicUsize,
    peak: AtomicUsize,
}

struct Active<'a>(&'a AtomicUsize);
impl Drop for Active<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, SeqCst);
    }
}

const RAW: &[u8] = b"local fixture bytes\0\xff";

impl ToolExecutor for Fixture {
    fn definitions(&self) -> Vec<ToolDefinition> {
        vec![ToolDefinition {
            name: "observe".into(),
            description: "Observe one fixture".into(),
            parameters: json!({"type":"object"}),
        }]
    }

    async fn execute(
        &self,
        _: &str,
        args: Arguments,
        _: CallInfo<'_>,
        _: CallContext,
    ) -> Result<ToolOutput, ToolError> {
        let label = args["label"].as_str().unwrap().to_owned();
        self.started.lock().unwrap().push(label.clone());
        self.peak
            .fetch_max(self.active.fetch_add(1, SeqCst) + 1, SeqCst);
        let _active = Active(&self.active);
        if let Some(delay) = args["delay_ms"].as_u64().filter(|&x| x > 0) {
            tokio::time::sleep(Duration::from_millis(delay)).await;
        }
        self.finished.lock().unwrap().push(label.clone());
        if label == "denied" {
            return Err(ToolError::Refused("Not granted in this task.".into()));
        }
        let make = |source| Observation {
            span: SourceSpan {
                source,
                bytes: None,
                lines: None,
            },
            bytes: RAW.to_vec(),
        };
        let mut observations = vec![make(label.clone())];
        if label == "two_observations" {
            observations.push(make("sink_refuses".into()));
        }
        Ok(ToolOutput {
            view: json!({"label":label}),
            observations,
        })
    }
}

#[derive(Default)]
struct Sink(Mutex<Vec<Vec<u8>>>);

impl EvidenceSink for Sink {
    async fn save(&self, e: EvidenceWrite<'_>, _: CallContext) -> Result<String, String> {
        if e.observation.span.source == "sink_refuses" {
            return Err("Evidence write was refused.".into());
        }
        self.0.lock().unwrap().push(e.observation.bytes.clone());
        Ok(format!("local-only:{}", e.sha256))
    }
}

#[tokio::test(start_paused = true)]
async fn bounded_parallel_calls_return_in_request_order_and_feed_the_next_round() {
    let tools = Fixture::default();
    let model = Script::new(vec![
        Box::new(|req| {
            assert_eq!(req.messages.len(), 2);
            batch(
                vec![call("first", 10), call("second", 1), call("denied", 1)],
                None,
            )
        }),
        Box::new(|req| {
            let results = results(req);
            assert_eq!(
                results.iter().map(|x| x.0).collect::<Vec<_>>(),
                ["first", "second", "denied"]
            );
            assert!(!results[2].1.ok);
            assert_eq!(results[2].1.errors[0].kind, FailureKind::Refused);
            assert!(!serde_json::to_string(results[0].1)
                .unwrap()
                .contains("local-only"));
            let prerequisite = results[1].1.view.as_ref().unwrap()["label"]
                .as_str()
                .unwrap();
            batch(vec![call(&format!("follow_{prerequisite}"), 0)], None)
        }),
        Box::new(|req| {
            let results = results(req);
            assert_eq!(results.last().unwrap().0, "follow_second");
            let id = &results[3].1.evidence[0].id;
            reply(ModelTurn::Final(draft("Follow-up observed.", &[id])))
        }),
    ]);
    let sink = Sink::default();
    let report = run(
        "Observe and follow up.",
        &model,
        &tools,
        &Limits {
            max_parallel_calls: 2,
            ..Limits::default()
        },
        &sink,
    )
    .await
    .unwrap();
    assert_eq!(report.status, Status::Complete);
    assert_eq!(model.left(), 0);
    assert_eq!(tools.peak.load(SeqCst), 2);
    assert_eq!(
        *tools.finished.lock().unwrap(),
        ["second", "denied", "first", "follow_second"]
    );
    assert_eq!(report.usage.rounds, 3);
    assert_eq!(report.usage.calls, 4);
    assert_eq!(report.usage.tokens, Some(300));
    assert_eq!(report.usage.cost_rounds, 3);
    assert_eq!(report.failures[0].call_id, "denied");
    assert_eq!(report.evidence.len(), 3);
    assert_eq!(*sink.0.lock().unwrap(), vec![RAW; 3]);
    assert!(!serde_json::to_string(&report)
        .unwrap()
        .contains("local fixture bytes"));
    assert_eq!(report.claims[0].refs, ["e2.1.1"]);
}

#[tokio::test]
async fn round_limit_keeps_checkpoint_and_later_observations() {
    let model = Script::new(vec![
        Box::new(|_| batch(vec![call("first", 0)], None)),
        Box::new(|req| {
            batch(
                vec![call("second", 0)],
                Some(draft(
                    "Saw the first result.",
                    &[&results(req)[0].1.evidence[0].id],
                )),
            )
        }),
        Box::new(|req| {
            assert!(req.tools.is_empty());
            assert!(req.tool_choice_none);
            batch(vec![call("not_run", 0)], None)
        }),
    ]);
    let report = run(
        "Task",
        &model,
        &Fixture::default(),
        &Limits {
            max_rounds: 3,
            ..Limits::default()
        },
        &Sink::default(),
    )
    .await
    .unwrap();
    assert!(matches!(
        report.status,
        Status::Incomplete {
            reason: StopReason::RoundLimit,
            ..
        }
    ));
    assert_eq!(model.left(), 0);
    assert_eq!(report.answer, "Saw the first result. [e1.1.1]");
    assert_eq!(report.evidence.len(), 2);
    assert_eq!(report.usage.rounds, 3);
}

#[tokio::test(start_paused = true)]
async fn deadline_keeps_fast_sibling_and_does_not_start_queued_call() {
    let tools = Fixture::default();
    let model = Script::new(vec![Box::new(|_| {
        batch(
            vec![
                call("slow_a", 2000),
                call("fast", 1),
                call("slow_b", 2000),
                call("queued", 0),
            ],
            None,
        )
    })]);
    let report = run(
        "Observe",
        &model,
        &tools,
        &Limits {
            max_parallel_calls: 2,
            wall_timeout: Duration::from_millis(20),
            ..Limits::default()
        },
        &Sink::default(),
    )
    .await
    .unwrap();
    assert!(matches!(
        report.status,
        Status::Incomplete {
            reason: StopReason::WallTimeout,
            ..
        }
    ));
    assert_eq!(report.evidence[0].citation.span.source, "fast");
    assert_eq!(
        report
            .failures
            .iter()
            .map(|f| f.call_id.as_str())
            .collect::<Vec<_>>(),
        ["slow_a", "slow_b", "queued"]
    );
    assert!(report
        .failures
        .iter()
        .all(|f| f.error.kind == FailureKind::Timeout));
    assert_eq!(*tools.started.lock().unwrap(), ["slow_a", "fast", "slow_b"]);
    assert_eq!(tools.active.load(SeqCst), 0);
}

#[tokio::test]
async fn malformed_arguments_unknown_tool_and_failed_save_leave_valid_siblings() {
    let model = Script::new(vec![
        Box::new(|_| {
            let mut bad_args = call("bad_args", 0);
            bad_args.arguments = "[1]".into();
            let mut bad_name = call("bad_name", 0);
            bad_name.name = "not_offered".into();
            batch(vec![bad_args, bad_name, call("two_observations", 0)], None)
        }),
        Box::new(|req| {
            let r = results(req);
            assert!(r.iter().all(|(_, result)| !result.ok));
            assert_eq!(r[2].1.evidence.len(), 1);
            reply(ModelTurn::Final(draft(
                "The saved observation is sufficient.",
                &[&r[2].1.evidence[0].id],
            )))
        }),
    ]);
    let tools = Fixture::default();
    let report = run(
        "One required observation",
        &model,
        &tools,
        &Limits::default(),
        &Sink::default(),
    )
    .await
    .unwrap();
    assert_eq!(report.status, Status::Complete);
    assert_eq!(*tools.started.lock().unwrap(), ["two_observations"]);
    assert_eq!(
        report
            .failures
            .into_iter()
            .map(|f| f.error.kind)
            .collect::<Vec<_>>(),
        [
            FailureKind::InvalidArguments,
            FailureKind::UnknownTool,
            FailureKind::EvidenceFailed
        ]
    );
}

#[tokio::test]
async fn token_cost_and_missing_usage_limits_stop_before_new_tools() {
    for (limits, observed, expected) in [
        (
            Limits {
                max_tokens: Some(99),
                ..Limits::default()
            },
            RoundUsage {
                tokens: Some(100),
                cost_usd: None,
            },
            StopReason::TokenLimit,
        ),
        (
            Limits {
                max_cost_usd: Some(0.001),
                ..Limits::default()
            },
            RoundUsage {
                tokens: None,
                cost_usd: Some(0.002),
            },
            StopReason::CostLimit,
        ),
        (
            Limits {
                max_cost_usd: Some(0.001),
                ..Limits::default()
            },
            RoundUsage::default(),
            StopReason::UsageUnavailable,
        ),
    ] {
        let model = Script::new(vec![Box::new(move |_| {
            let mut reply = batch(vec![call("expensive", 0)], None);
            reply.usage = observed;
            reply
        })]);
        let tools = Fixture::default();
        let report = run("Bounded", &model, &tools, &limits, &Sink::default())
            .await
            .unwrap();
        assert!(matches!(report.status, Status::Incomplete { reason, .. } if reason == expected));
        assert_eq!(report.usage.rounds, 1);
        assert_eq!(report.usage.cost_usd, observed.cost_usd);
        assert!(tools.started.lock().unwrap().is_empty());
    }
}

#[tokio::test]
async fn application_budget_can_decline_before_a_request() {
    struct Decline;
    impl BudgetPolicy for Decline {
        fn limits(&self) -> Limits {
            Limits::default()
        }
        async fn before_request(
            &self,
            _: ModelRequest<'_>,
            usage: &Usage,
            _: CallContext,
        ) -> Result<(), String> {
            assert_eq!(usage.rounds, 0);
            Err("No reservation.".into())
        }
    }
    let report = run(
        "Bounded",
        &Script::new(vec![]),
        &Fixture::default(),
        &Decline,
        &Sink::default(),
    )
    .await
    .unwrap();
    assert!(matches!(
        report.status,
        Status::Incomplete {
            reason: StopReason::BudgetDeclined,
            ..
        }
    ));
    assert_eq!(report.usage.rounds, 0);
}

#[tokio::test]
async fn rejects_ambiguous_batches_and_unissued_citations() {
    let tools = Fixture::default();
    let sink = Sink::default();
    for turn in [
        batch(vec![call("dup", 0), call("dup", 0)], None),
        reply(ModelTurn::Final(draft("Fabricated", &["e42.1.1"]))),
    ] {
        let rounds = if matches!(&turn.turn, ModelTurn::Final(_)) {
            1
        } else {
            2
        };
        let model = Script::new(vec![Box::new(move |_| turn)]);
        let report = run(
            "Task",
            &model,
            &tools,
            &Limits {
                max_rounds: rounds,
                ..Limits::default()
            },
            &sink,
        )
        .await
        .unwrap();
        assert!(matches!(
            report.status,
            Status::Incomplete {
                reason: StopReason::Protocol,
                ..
            }
        ));
        assert!(report.claims.is_empty());
        assert!(tools.started.lock().unwrap().is_empty());
    }
}
