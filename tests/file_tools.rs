#![cfg(feature = "local-files")]

use delegate_loop::{files::LocalFiles, CallContext, CallInfo, LineRange, ToolError, ToolExecutor};
use serde_json::{json, Value};
use std::{fs, time::Duration};

fn info() -> CallInfo<'static> {
    CallInfo {
        round: 1,
        call_id: "test",
        citation_id: "e1.1.1",
    }
}

fn context() -> CallContext {
    CallContext {
        deadline: tokio::time::Instant::now() + Duration::from_secs(5),
    }
}

#[tokio::test]
async fn reads_exact_bytes_and_line_numbers_including_crlf_and_utf8() {
    let root = tempfile::tempdir().unwrap();
    let data = "one\r\ncafé\r\nlast".as_bytes();
    fs::write(root.path().join("log"), data).unwrap();
    let tools = LocalFiles::new(&[root.path().to_owned()]).unwrap();
    let read = tools
        .execute(
            "read_file",
            args(json!({"path":"log", "start_line":2, "end_line":3})),
            info(),
            context(),
        )
        .await
        .unwrap();
    let e = &read.observations[0];
    assert_eq!(e.span.lines, Some(LineRange { first: 2, last: 3 }));
    let span = e.span.bytes.as_ref().unwrap();
    assert_eq!((span.start, span.end_exclusive), (5, data.len() as u64));
    assert_eq!(
        e.bytes,
        &data[span.start as usize..span.end_exclusive as usize]
    );
    assert_eq!(read.view["text"], "café\r\nlast");

    let grep = tools
        .execute(
            "grep",
            args(json!({"path":"log","pattern":"fé"})),
            info(),
            context(),
        )
        .await
        .unwrap();
    assert_eq!(grep.view["matches"][0]["line"], 2);
    assert_eq!(grep.observations[0].bytes, "café\r\n".as_bytes());
    let empty = tools
        .execute(
            "grep",
            args(json!({"path":"log","pattern":"absent"})),
            info(),
            context(),
        )
        .await
        .unwrap();
    assert_eq!(empty.view["matches"], json!([]));
    assert_eq!(empty.observations[0].bytes, data);

    let list = tools
        .execute("list_dir", args(json!({"path":"."})), info(), context())
        .await
        .unwrap();
    assert_eq!(list.view["names"], json!(["log"]));
    assert_eq!(
        serde_json::from_slice::<Value>(&list.observations[0].bytes).unwrap(),
        list.view
    );
}

#[cfg(unix)]
#[tokio::test]
async fn relative_paths_cannot_leave_the_preopened_root() {
    let base = tempfile::tempdir().unwrap();
    let root = base.path().join("allowed");
    let other = base.path().join("other");
    fs::create_dir(&root).unwrap();
    fs::create_dir(&other).unwrap();
    let outside = other.join("not-granted");
    fs::write(&outside, "outside fixture").unwrap();
    fs::write(root.join("within"), "within fixture").unwrap();
    std::os::unix::fs::symlink("../other/not-granted", root.join("escaping-file")).unwrap();
    std::os::unix::fs::symlink(&other, root.join("escaping-dir")).unwrap();
    let tools = LocalFiles::new(std::slice::from_ref(&root)).unwrap();

    for (tool, arg) in [
        ("read_file", json!({"path":"../other/not-granted"})),
        ("read_file", json!({"path":outside})),
        ("read_file", json!({"path":"escaping-file"})),
        ("read_file", json!({"path":"escaping-dir/not-granted"})),
        ("read_file", json!({"path":"within", "root":1})),
        ("grep", json!({"path":"escaping-file","pattern":"fixture"})),
        ("list_dir", json!({"path":"escaping-dir"})),
    ] {
        assert!(
            matches!(
                tools.execute(tool, args(arg), info(), context()).await,
                Err(ToolError::Refused(_))
            ),
            "{tool} accepted or misclassified an ungranted path"
        );
    }
    // Replacing the path named on the command line does not replace its pre-opened FD.
    fs::rename(&root, base.path().join("moved")).unwrap();
    fs::rename(&other, root).unwrap();
    let within = tools
        .execute(
            "read_file",
            args(json!({"path":"within"})),
            info(),
            context(),
        )
        .await
        .unwrap();
    assert_eq!(within.view["text"], "within fixture");
    assert!(tools
        .execute(
            "read_file",
            args(json!({"path":"not-granted"})),
            info(),
            context()
        )
        .await
        .is_err());
}

fn args(value: Value) -> delegate_loop::Arguments {
    value.as_object().unwrap().clone()
}

#[tokio::test]
async fn large_and_invalid_utf8_are_streamed_with_exact_raw_evidence() {
    use std::io::Write;
    let root = tempfile::tempdir().unwrap();
    let mut f = fs::File::create(root.path().join("big.log")).unwrap();
    let line = b"0123456789012345678901234567890123456789\n";
    for _ in 0..30_000 {
        f.write_all(line).unwrap();
    }
    let offset = line.len() * 30_000;
    f.write_all(b"signal\xfftail\r\n").unwrap();
    drop(f);
    let tools = LocalFiles::new(&[root.path().to_owned()]).unwrap();
    let out = tools
        .execute(
            "read_file",
            args(json!({"path":"big.log","start_line":30001,"end_line":30001})),
            info(),
            context(),
        )
        .await
        .unwrap();
    assert_eq!(out.view["text"], "signal\u{fffd}tail\r\n");
    assert_eq!(out.view["lossy"], true);
    assert_eq!(out.observations[0].bytes, b"signal\xfftail\r\n");
    assert_eq!(
        out.observations[0].span.bytes.as_ref().unwrap().start,
        offset as u64
    );
    let found = tools
        .execute(
            "grep",
            args(json!({"path":"big.log","pattern":"signal"})),
            info(),
            context(),
        )
        .await
        .unwrap();
    assert_eq!(found.view["matches"][0]["line"], 30001);
    assert_eq!(found.view["lossy"], true);
    assert_eq!(found.observations[0].bytes, b"signal\xfftail\r\n");
    assert_eq!(
        found.observations[0].span.bytes.as_ref().unwrap().start,
        offset as u64
    );
}

#[tokio::test]
async fn large_directory_returns_sorted_first_256_with_total() {
    let root = tempfile::tempdir().unwrap();
    for n in (0..300).rev() {
        fs::write(root.path().join(format!("name-{n:03}")), b"").unwrap();
    }
    let tools = LocalFiles::new(&[root.path().to_owned()]).unwrap();
    let out = tools
        .execute("list_dir", args(json!({"path":"."})), info(), context())
        .await
        .unwrap();
    let names = out.view["names"].as_array().unwrap();
    assert_eq!(names.len(), 256);
    assert_eq!(names[0], "name-000");
    assert_eq!(names[255], "name-255");
    assert_eq!(out.view["total"], 300);
    assert_eq!(out.view["truncated"], true);
    assert_eq!(
        serde_json::from_slice::<Value>(&out.observations[0].bytes).unwrap(),
        out.view
    );
}

#[tokio::test]
async fn scan_bound_distinguishes_prefix_absence_from_whole_file_absence() {
    let root = tempfile::tempdir().unwrap();
    let file = fs::File::create(root.path().join("long.log")).unwrap();
    file.set_len(64 * 1024 * 1024 + 1).unwrap();
    drop(file);
    let tools = LocalFiles::new(&[root.path().to_owned()]).unwrap();
    let out = tools
        .execute(
            "grep",
            args(json!({"path":"long.log","pattern":"absent"})),
            info(),
            context(),
        )
        .await
        .unwrap();
    assert_eq!(out.view["matches"], json!([]));
    assert_eq!(out.view["scan_truncated"], true);
    assert_eq!(out.view["scanned_bytes"], 64 * 1024 * 1024);
    assert_eq!(out.observations[0].bytes.len(), 64 * 1024 * 1024);
    assert!(matches!(
        tools
            .execute(
                "read_file",
                args(json!({"path":"long.log","start_line":1,"end_line":1})),
                info(),
                context()
            )
            .await,
        Err(ToolError::Failed(_))
    ));
}
