use delegate_loop::*;
use serde_json::{json, Value};
use std::{collections::VecDeque, sync::Mutex, time::Duration};

type Step = Box<dyn for<'a> FnOnce(ModelRequest<'a>) -> ModelReply + Send>;
struct Script(Mutex<VecDeque<Step>>);
impl Script {
    fn new(steps: Vec<Step>) -> Self {
        Self(Mutex::new(steps.into()))
    }
}
impl ModelClient for Script {
    async fn reply(&self, req: ModelRequest<'_>, _: CallContext) -> Result<ModelReply, String> {
        Ok(self
            .0
            .lock()
            .unwrap()
            .pop_front()
            .expect("unexpected request")(req))
    }
}
fn reply(turn: ModelTurn, cost: Option<f64>) -> ModelReply {
    ModelReply {
        turn,
        usage: RoundUsage {
            tokens: Some(100),
            cost_usd: cost,
        },
    }
}
fn call(id: &str, delay: u64) -> ToolCall {
    ToolCall {
        id: id.into(),
        name: "observe".into(),
        arguments: json!({"delay": delay, "id":id}).to_string(),
    }
}
fn batch(calls: Vec<ToolCall>, content: Option<String>) -> ModelReply {
    reply(
        ModelTurn::Tools(ToolTurn {
            content,
            calls,
            continuation: None,
        }),
        Some(0.01),
    )
}
fn claims(items: Value) -> String {
    json!({"claims": items}).to_string()
}
fn tools_results(req: ModelRequest<'_>) -> Vec<&ToolResult> {
    req.messages
        .iter()
        .filter_map(|m| match m {
            Message::Tool { result, .. } => Some(result),
            _ => None,
        })
        .collect()
}
#[derive(Default)]
struct Fixture {
    infos: Mutex<Vec<(u32, String, String)>>,
}
impl ToolExecutor for Fixture {
    fn definitions(&self) -> Vec<ToolDefinition> {
        vec![ToolDefinition {
            name: "observe".into(),
            description: "fixture".into(),
            parameters: json!({"type":"object"}),
        }]
    }
    async fn execute(
        &self,
        _: &str,
        args: Arguments,
        info: CallInfo<'_>,
        _: CallContext,
    ) -> Result<ToolOutput, ToolError> {
        self.infos
            .lock()
            .unwrap()
            .push((info.round, info.call_id.into(), info.citation_id.into()));
        if let Some(delay) = args["delay"].as_u64().filter(|x| *x > 0) {
            tokio::time::sleep(Duration::from_millis(delay)).await;
        }
        let observation = |name: &str| Observation {
            span: SourceSpan {
                source: name.into(),
                bytes: None,
                lines: None,
            },
            bytes: name.as_bytes().to_vec(),
        };
        let id = args["id"].as_str().unwrap();
        let observations = if id == "multi" {
            vec![observation("one"), observation("two")]
        } else {
            vec![observation(id)]
        };
        Ok(ToolOutput {
            view: json!({"id":id,"large":"x".repeat(256)}),
            observations,
        })
    }
}
#[derive(Default)]
struct Sink(Mutex<Vec<(u32, String, String)>>);
impl EvidenceSink for Sink {
    async fn save(&self, e: EvidenceWrite<'_>, _: CallContext) -> Result<String, String> {
        self.0.lock().unwrap().push((
            e.info.round,
            e.info.call_id.into(),
            e.info.citation_id.into(),
        ));
        Ok(format!("fixture:{}", e.sha256))
    }
}

#[tokio::test]
async fn bad_refs_are_isolated_repaired_once_and_fenced_prose_is_read() {
    let model = Script::new(vec![
        Box::new(|_| batch(vec![call("one", 0)], None)),
        Box::new(|_| {
            reply(
                ModelTurn::Final(format!(
                    "Prelude {{\"other\":true}}\n```\n{}\n```",
                    claims(json!([
            {"text":"valid","refs":["e1.1.1"]},{"text":"invented","refs":["e9.9.9"]}]))
                )),
                Some(0.01),
            )
        }),
        Box::new(|req| {
            assert!(req
                .messages
                .iter()
                .any(|m| matches!(m, Message::AssistantFinal(s) if s.contains("invented"))));
            assert!(req.messages.iter().any(
                |m| matches!(m, Message::User(s) if s.contains("e9.9.9") && s.contains("JSON only"))
            ));
            reply(
                ModelTurn::Final(format!(
                    "Here is the result:\n```\n{}\n```",
                    claims(json!([{"text":"valid repaired","refs":["e1.1.1"]}]))
                )),
                Some(0.01),
            )
        }),
    ]);
    let report = run(
        "task",
        &model,
        &Fixture::default(),
        &Limits::default(),
        &Sink::default(),
    )
    .await
    .unwrap();
    assert_eq!(report.status, Status::Complete);
    assert_eq!(report.claims[0].text, "valid repaired");
    assert_eq!(report.rejected_claims[0].text, "invented");
    assert_eq!(report.rejected_claims[0].bad_refs, ["e9.9.9"]);
    assert_eq!(report.unverified_finals.len(), 2);
    assert!(report.unverified_finals[0].contains("Prelude"));
    assert_eq!(model.0.lock().unwrap().len(), 0);
}

#[tokio::test]
async fn unrepaired_final_retains_valid_claims_and_raw() {
    let raw = claims(json!([{"text":"valid","refs":["e1.1.1"]},{"text":"bad","refs":["bogus"]}]));
    let final_raw = raw.clone();
    let model = Script::new(vec![
        Box::new(|_| batch(vec![call("one", 0)], None)),
        Box::new(move |_| reply(ModelTurn::Final(final_raw), Some(0.01))),
    ]);
    let report = run(
        "task",
        &model,
        &Fixture::default(),
        &Limits {
            max_rounds: 2,
            ..Limits::default()
        },
        &Sink::default(),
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
    assert_eq!(report.claims[0].text, "valid");
    assert_eq!(report.rejected_claims[0].bad_refs, ["bogus"]);
    assert_eq!(report.unverified_finals, [raw]);
}

#[tokio::test]
async fn final_completion_wins_over_limits_and_unknown_accounting() {
    for (token_cap, cost_cap, final_cost, warning) in [
        (Some(150), None, Some(0.01), "TokenLimit"),
        (None, Some(0.015), Some(0.01), "CostLimit"),
        (None, Some(0.02), None, "UsageUnavailable"),
        (None, None, None, "Cost is unknown"),
    ] {
        let model = Script::new(vec![
            Box::new(|_| batch(vec![call("one", 0)], None)),
            Box::new(move |_| {
                reply(
                    ModelTurn::Final(claims(json!([{"text":"ok","refs":["e1.1.1"]}]))),
                    final_cost,
                )
            }),
        ]);
        let report = run(
            "task",
            &model,
            &Fixture::default(),
            &Limits {
                max_tokens: token_cap,
                max_cost_usd: cost_cap,
                ..Limits::default()
            },
            &Sink::default(),
        )
        .await
        .unwrap();
        assert_eq!(report.status, Status::Complete, "{warning}");
        assert!(
            report.warnings.iter().any(|s| s.contains(warning)),
            "{:?}",
            report.warnings
        );
        assert_eq!(report.claims[0].text, "ok");
    }
}

#[tokio::test]
async fn call_budget_preserves_first_calls_and_last_round_for_answer() {
    let model = Script::new(vec![
        Box::new(|_| {
            batch(
                vec![call("a", 0), call("b", 0), call("c", 0), call("d", 0)],
                None,
            )
        }),
        Box::new(|req| {
            assert!(req.tools.is_empty());
            assert!(req.tool_choice_none);
            assert!(req
                .messages
                .iter()
                .any(|m| matches!(m, Message::User(s) if s.contains("answer now"))));
            let r = tools_results(req);
            assert_eq!(r.len(), 4);
            assert!(r[0].ok && r[1].ok);
            assert!(r[2..]
                .iter()
                .all(|r| r.errors[0].kind == FailureKind::Refused
                    && r.errors[0].message.contains("budget")));
            reply(
                ModelTurn::Final(claims(
                    json!([{"text":"two observations","refs":["e1.1.1","e1.2.1"]}]),
                )),
                Some(0.01),
            )
        }),
    ]);
    let fixture = Fixture::default();
    let report = run(
        "task",
        &model,
        &fixture,
        &Limits {
            max_rounds: 2,
            max_tool_calls: 2,
            ..Limits::default()
        },
        &Sink::default(),
    )
    .await
    .unwrap();
    assert_eq!(report.status, Status::Complete);
    assert_eq!(report.usage.calls, 2);
    assert_eq!(report.calls.len(), 4);
    assert_eq!(report.evidence.len(), 2);
    assert_eq!(fixture.infos.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn empty_checkpoint_does_not_erase_prior_valid_claim() {
    let model = Script::new(vec![
        Box::new(|_| batch(vec![call("one", 0)], None)),
        Box::new(|_| {
            batch(
                vec![call("two", 0)],
                Some(claims(json!([{"text":"kept","refs":["e1.1.1"]}]))),
            )
        }),
        Box::new(|_| {
            batch(
                vec![call("three", 0)],
                Some(json!({"claims":[],"remaining":"still working"}).to_string()),
            )
        }),
        Box::new(|_| batch(vec![call("not_run", 0)], None)),
    ]);
    let report = run(
        "task",
        &model,
        &Fixture::default(),
        &Limits {
            max_rounds: 4,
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
    assert_eq!(report.claims[0].text, "kept");
    assert_eq!(report.evidence.len(), 3);
}

#[tokio::test(start_paused = true)]
async fn cancellation_keeps_checkpoint_and_finished_sibling_evidence() {
    let model = Script::new(vec![
        Box::new(|_| batch(vec![call("one", 0)], None)),
        Box::new(|_| {
            batch(
                vec![call("fast", 1), call("slow", 1000)],
                Some(claims(json!([{"text":"first","refs":["e1.1.1"]}]))),
            )
        }),
    ]);
    let report = run_with_cancel(
        "task",
        &model,
        &Fixture::default(),
        &Limits::default(),
        &Sink::default(),
        tokio::time::sleep(Duration::from_millis(10)),
    )
    .await
    .unwrap();
    assert!(matches!(
        report.status,
        Status::Incomplete {
            reason: StopReason::Cancelled,
            ..
        }
    ));
    assert_eq!(report.claims[0].text, "first");
    assert_eq!(
        report
            .evidence
            .iter()
            .map(|r| r.citation.id.as_str())
            .collect::<Vec<_>>(),
        ["e1.1.1", "e2.1.1"]
    );
    assert_eq!(report.calls.len(), 3);
    assert_eq!(report.failures[0].call_id, "slow");
    assert_eq!(report.failures[0].error.kind, FailureKind::Cancelled);
}

#[tokio::test]
async fn callinfo_identifies_executor_call_and_each_exact_evidence() {
    let model = Script::new(vec![
        Box::new(|_| batch(vec![call("multi", 0)], None)),
        Box::new(|_| {
            reply(
                ModelTurn::Final(claims(json!([{"text":"two","refs":["e1.1.2"]}]))),
                Some(0.01),
            )
        }),
    ]);
    let fixture = Fixture::default();
    let sink = Sink::default();
    let report = run("task", &model, &fixture, &Limits::default(), &sink)
        .await
        .unwrap();
    assert_eq!(report.status, Status::Complete);
    assert_eq!(
        *fixture.infos.lock().unwrap(),
        [(1, "multi".into(), "e1.1.1".into())]
    );
    assert_eq!(
        *sink.0.lock().unwrap(),
        [
            (1, "multi".into(), "e1.1.1".into()),
            (1, "multi".into(), "e1.1.2".into())
        ]
    );
}

#[tokio::test]
async fn oversized_view_is_a_per_call_failure_not_a_batch_failure() {
    let model = Script::new(vec![
        Box::new(|_| batch(vec![call("one", 0)], None)),
        Box::new(|req| {
            let r = tools_results(req);
            assert!(!r[0].ok);
            assert!(r[0].view.is_none());
            assert_eq!(r[0].evidence.len(), 1);
            reply(
                ModelTurn::Final(claims(json!([{"text":"evidence kept","refs":["e1.1.1"]}]))),
                Some(0.01),
            )
        }),
    ]);
    let report = run(
        "task",
        &model,
        &Fixture::default(),
        &Limits {
            max_view_bytes: 32,
            ..Limits::default()
        },
        &Sink::default(),
    )
    .await
    .unwrap();
    assert_eq!(report.status, Status::Complete);
    assert_eq!(report.failures[0].error.kind, FailureKind::ToolFailed);
}

#[tokio::test(start_paused = true)]
async fn cancellation_preserves_evidence_saved_mid_call() {
    struct SlowSecond;
    impl EvidenceSink for SlowSecond {
        async fn save(&self, e: EvidenceWrite<'_>, _: CallContext) -> Result<String, String> {
            if e.info.citation_id.ends_with(".2") {
                tokio::time::sleep(Duration::from_secs(3)).await;
            }
            Ok(format!("saved:{}", e.sha256))
        }
    }
    let model = Script::new(vec![Box::new(|_| batch(vec![call("multi", 0)], None))]);
    let report = run_with_cancel(
        "task",
        &model,
        &Fixture::default(),
        &Limits::default(),
        &SlowSecond,
        tokio::time::sleep(Duration::from_millis(5)),
    )
    .await
    .unwrap();
    assert!(matches!(
        report.status,
        Status::Incomplete {
            reason: StopReason::Cancelled,
            ..
        }
    ));
    assert_eq!(report.evidence.len(), 1);
    assert_eq!(report.evidence[0].citation.id, "e1.1.1");
    assert_eq!(report.calls[0].refs, ["e1.1.1"]);
    assert_eq!(report.failures[0].error.kind, FailureKind::Cancelled);
}

#[tokio::test]
async fn missing_cost_in_nonfinal_round_without_cap_allows_the_next_request() {
    let model = Script::new(vec![
        Box::new(|_| {
            let mut r = batch(vec![call("one", 0)], None);
            r.usage.cost_usd = None;
            r
        }),
        Box::new(|_| {
            reply(
                ModelTurn::Final(claims(json!([{"text":"ok","refs":["e1.1.1"]}]))),
                Some(0.01),
            )
        }),
    ]);
    let report = run(
        "task",
        &model,
        &Fixture::default(),
        &Limits::default(),
        &Sink::default(),
    )
    .await
    .unwrap();
    assert_eq!(report.status, Status::Complete);
    assert_eq!(report.usage.cost_rounds, 1);
    assert_eq!(report.usage.rounds, 2);
    assert!(report
        .warnings
        .iter()
        .any(|s| s.contains("Cost is unknown")));
}

#[tokio::test]
async fn late_ready_final_is_retained_with_wall_warning() {
    let model = Script::new(vec![
        Box::new(|_| batch(vec![call("one", 0)], None)),
        Box::new(|_| {
            // A non-yielding adapter simulates an answer becoming ready after
            // the deadline; timeout_at polls that future before its timer.
            std::thread::sleep(Duration::from_millis(25));
            reply(
                ModelTurn::Final(claims(json!([{"text":"late","refs":["e1.1.1"]}]))),
                Some(0.01),
            )
        }),
    ]);
    let report = run(
        "task",
        &model,
        &Fixture::default(),
        &Limits {
            wall_timeout: Duration::from_millis(10),
            ..Limits::default()
        },
        &Sink::default(),
    )
    .await
    .unwrap();
    assert_eq!(report.status, Status::Complete);
    assert!(report.warnings.iter().any(|s| s.contains("Wall-clock")));
}

#[test]
fn manifest_states_msrv_readme_and_default_features() {
    let manifest = include_str!("../Cargo.toml");
    assert!(manifest.contains("rust-version = \"1.88\""));
    assert!(manifest.contains("readme = \"README.md\""));
    assert!(manifest.contains("default = []"));
    assert!(manifest.contains("required-features = [\"cli\"]"));
}

#[tokio::test]
async fn malformed_finals_get_one_repair_and_both_raw_answers_survive() {
    let model = Script::new(vec![
        Box::new(|_| {
            reply(
                ModelTurn::Final("unstructured preliminary response".into()),
                Some(0.01),
            )
        }),
        Box::new(|req| {
            assert!(req.messages.iter().any(|m| matches!(m,Message::AssistantFinal(s) if s == "unstructured preliminary response")));
            assert!(req
                .messages
                .iter()
                .any(|m| matches!(m,Message::User(s) if s.contains("JSON only"))));
            reply(ModelTurn::Final("still not JSON".into()), Some(0.01))
        }),
    ]);
    let report = run(
        "task",
        &model,
        &Fixture::default(),
        &Limits::default(),
        &Sink::default(),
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
    assert_eq!(
        report.unverified_finals,
        ["unstructured preliminary response", "still not JSON"]
    );
    assert_eq!(report.usage.rounds, 2);
}

#[tokio::test]
async fn parser_handles_braces_and_escapes_in_last_json_object() {
    let model = Script::new(vec![
        Box::new(|_| batch(vec![call("one", 0)], None)),
        Box::new(|_| {
            let final_json =
                claims(json!([{"text":"a } brace and a \\\"quote\\\"","refs":["e1.1.1"]}]));
            reply(
                ModelTurn::Final(format!(
                    "Preface {{\"ignored\":1}}\n```json\n{final_json}\n```\nclosing remarks"
                )),
                Some(0.01),
            )
        }),
    ]);
    let report = run(
        "task",
        &model,
        &Fixture::default(),
        &Limits::default(),
        &Sink::default(),
    )
    .await
    .unwrap();
    assert_eq!(report.status, Status::Complete);
    assert_eq!(report.claims[0].text, "a } brace and a \\\"quote\\\"");
}
