#![cfg(feature = "cli")]

use delegate_loop::{Report, Status, StopReason};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::Path,
    process::Command,
    time::{Duration, Instant},
};

// Run the real CLI against a scripted loopback Chat Completions server. No
// network service or credentials are needed beyond the local test process.
#[test]
fn compares_synthetic_logs_through_the_cli_and_verifies_each_cited_span() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let endpoint = format!(
        "http://{}/v1/chat/completions",
        listener.local_addr().unwrap()
    );
    let server = std::thread::spawn(move || {
        let (socket, first) = request(&listener);
        assert_eq!(
            first["provider"],
            json!({"zdr":true,"data_collection":"deny"})
        );
        assert_eq!(first["max_completion_tokens"], 1200);
        assert_eq!(first["model"], "scripted-model");
        assert_eq!(first["parallel_tool_calls"], true);
        assert!(first["messages"][1]["content"]
            .as_str()
            .unwrap()
            .contains("two independent `read_file` calls in a single reply"));
        assert_eq!(first["tools"][0]["function"]["name"], "read_file");
        send(
            socket,
            "tool_calls",
            json!({
                "content": null, "reasoning_details":[{"text":"continuation fixture"}],
                "tool_calls":[
                    read_call("base", "baseline.log", 1, 7), read_call("new", "candidate.log", 1, 7)
                ]
            }),
        );

        let (socket, second) = request(&listener);
        let messages = second["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 5);
        for (i, id) in [(3, "base"), (4, "new")] {
            assert_eq!(messages[i]["tool_call_id"], id);
        }
        assert_eq!(
            messages[2]["reasoning_details"][0]["text"],
            "continuation fixture"
        );
        let before = tool_payload(&messages[3]);
        let after = tool_payload(&messages[4]);
        assert!(before["view"]["text"]
            .as_str()
            .unwrap()
            .contains("PASS restore_index"));
        let after_text = after["view"]["text"].as_str().unwrap();
        assert!(after_text.contains("FAIL restore_index"));
        assert!(!after_text.contains("expected index generation"));
        let (start, end) = after_text
            .lines()
            .find_map(|line| line.strip_prefix("Diagnostic: lines "))
            .unwrap()
            .split_once('–')
            .unwrap();
        let filename = after["view"]["source"]
            .as_str()
            .unwrap()
            .strip_prefix("0:")
            .unwrap();
        send(
            socket,
            "tool_calls",
            json!({"tool_calls":[read_call("diagnostic", filename, start.parse().unwrap(), end.parse().unwrap())]}),
        );

        let (socket, third) = request(&listener);
        let messages = third["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 7);
        assert_eq!(messages[6]["tool_call_id"], "diagnostic");
        let diagnostic = tool_payload(&messages[6]);
        assert!(diagnostic["view"]["text"]
            .as_str()
            .unwrap()
            .contains("expected index generation 4; got 3"));
        assert!(diagnostic["evidence"][0].get("locator").is_none());
        let cited = |result: &Value| result["evidence"][0]["id"].as_str().unwrap().to_owned();
        let data = json!({"claims":[
            {"text":"restore_index first diverged: baseline passed, candidate failed.","refs":[cited(&before),cited(&after)]},
            {"text":"The diagnostic expected generation 4 and got 3.","refs":[cited(&diagnostic)]}
        ]});
        send(socket, "stop", json!({"content": data.to_string()}));
    });
    let example = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/compare-logs");
    let root = example.join("logs");
    let keep = tempfile::tempdir().unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_delegate-loop"))
        .args(["run", "--task"])
        .arg(example.join("task.md"))
        .arg("--root")
        .arg(&root)
        .args([
            "--model",
            "scripted-model",
            "--endpoint",
            &endpoint,
            "--zdr",
            "--provider-json",
            r#"{"zdr":false,"data_collection":"deny"}"#,
            "--key-env",
            "DELEGATE_LOOP_TEST_KEY",
            "--max-usd",
            "0.05",
            "--max-completion-tokens",
            "1200",
            "--wall-secs",
            "12",
            "--evidence-dir",
        ])
        .arg(keep.path())
        .env("DELEGATE_LOOP_TEST_KEY", "smoke-fixture-not-a-key")
        .output()
        .unwrap();
    server.join().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stderr).contains("complete — 3 rounds, 3 calls"));
    let parsed: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(
        parsed["evidence_dir"],
        keep.path().canonicalize().unwrap().to_str().unwrap()
    );
    let report: Report = serde_json::from_value(parsed).unwrap();
    assert_eq!(report.status, Status::Complete);
    assert_eq!(report.usage.tokens, Some(369));
    assert_eq!(report.usage.cost_rounds, 3);
    assert_eq!(
        report.calls.iter().map(|r| r.round).collect::<Vec<_>>(),
        [1, 1, 2]
    );
    assert_eq!(report.evidence.len(), 3);
    for (reference, expected_lines) in report.evidence.iter().zip([(1, 7), (1, 7), (9, 11)]) {
        let span = &reference.citation.span;
        let fixture =
            fs::read_to_string(root.join(span.source.strip_prefix("0:").unwrap())).unwrap();
        let lines = span.lines.as_ref().unwrap();
        assert_eq!((lines.first, lines.last), expected_lines);
        let expected = fixture
            .split_inclusive('\n')
            .skip(lines.first as usize - 1)
            .take((lines.last - lines.first + 1) as usize)
            .collect::<String>();
        let bytes = span.bytes.as_ref().unwrap();
        let actual = fs::read(keep.path().join(&reference.sha256)).unwrap();
        assert_eq!(actual, expected.as_bytes());
        assert_eq!(
            &actual,
            &fixture.as_bytes()[bytes.start as usize..bytes.end_exclusive as usize]
        );
        let digest: [u8; 32] = Sha256::digest(actual).into();
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(reference.sha256, hex);
        assert_eq!(reference.locator, format!("sha256:{hex}"));
    }
    assert!(!String::from_utf8_lossy(&output.stdout).contains("smoke-fixture-not-a-key"));
}

fn tool_payload(message: &Value) -> Value {
    serde_json::from_str(message["content"].as_str().unwrap()).unwrap()
}

fn read_call(id: &str, file: &str, first: u64, last: u64) -> Value {
    json!({"id":id,"type":"function","function":{"name":"read_file",
        "arguments":json!({"path":file,"start_line":first,"end_line":last}).to_string()}})
}

fn request(listener: &TcpListener) -> (TcpStream, Value) {
    let deadline = Instant::now() + Duration::from_secs(12);
    let socket = loop {
        match listener.accept() {
            Ok((s, _)) => break s,
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock && Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(2));
            }
            Err(e) => panic!("fixture did not receive the expected request: {e}"),
        }
    };
    socket.set_nonblocking(false).unwrap();
    socket
        .set_read_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    let mut read = BufReader::new(socket);
    let mut line = String::new();
    read.read_line(&mut line).unwrap();
    assert_eq!(line, "POST /v1/chat/completions HTTP/1.1\r\n");
    let mut len = None;
    let mut auth = None;
    loop {
        line.clear();
        assert_ne!(read.read_line(&mut line).unwrap(), 0);
        if line == "\r\n" {
            break;
        }
        if let Some((header, value)) = line.split_once(':') {
            if header.eq_ignore_ascii_case("content-length") {
                len = Some(value.trim().parse().unwrap());
            }
            if header.eq_ignore_ascii_case("authorization") {
                auth = Some(value.trim().to_owned());
            }
        }
    }
    assert_eq!(auth.as_deref(), Some("Bearer smoke-fixture-not-a-key"));
    let mut body = vec![0; len.unwrap()];
    read.read_exact(&mut body).unwrap();
    (read.into_inner(), serde_json::from_slice(&body).unwrap())
}

fn send(mut socket: TcpStream, finish: &str, mut message: Value) {
    message["role"] = "assistant".into();
    let body = json!({"choices":[{"finish_reason":finish,"message":message}],"usage":{"total_tokens":123,"cost":0.0001}}).to_string();
    write!(socket, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
}

#[test]
fn cli_exit_one_still_has_a_report() {
    let example = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/compare-logs");
    let out = tempfile::tempdir().unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_delegate-loop"))
        .args(["run", "--task"])
        .arg(example.join("task.md"))
        .arg("--root")
        .arg(example.join("logs"))
        .args([
            "--model",
            "scripted-model",
            "--endpoint",
            "http://127.0.0.1:1/v1/chat/completions",
            "--max-rounds",
            "0",
            "--evidence-dir",
        ])
        .arg(out.path())
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    let report: Report = serde_json::from_slice(&output.stdout).unwrap();
    assert!(matches!(
        report.status,
        Status::Incomplete {
            reason: StopReason::RoundLimit,
            ..
        }
    ));
    assert_eq!(report.usage.rounds, 0);
}
