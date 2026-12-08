use delegate_loop::{
    chat::{self, ChatClient, ChatConfig},
    files::{DirectorySink, LocalFiles},
    run, Arguments, Limits, Report, Status,
};
use serde::Serialize;
use std::{
    io::{self, Read, Write},
    path::PathBuf,
    process::ExitCode,
    time::Duration,
};

const USAGE: &str = "Usage: delegate-loop run --task FILE --root DIR [--root DIR ...] --model MODEL\n\
  [--endpoint URL] [--zdr] [--provider-json OBJECT] [--key-env NAME]\n\
  [--max-rounds N] [--max-parallel N] [--max-tool-calls N] [--wall-secs N]\n\
  [--max-tokens N] [--max-usd DOLLARS] [--max-completion-tokens N]\n\
  [--evidence-dir DIR]\n\
Prints report JSON on stdout and a summary on stderr. Exit 0: complete; 1: incomplete; 2: usage or setup error.\n\
Default endpoint: OpenRouter (ZDR requested; key from OPENROUTER_API_KEY).\n\
Custom endpoint: use its full chat/completions URL; key from DELEGATE_LOOP_API_KEY if set.";

#[derive(Default)]
struct Options {
    task: Option<PathBuf>,
    roots: Vec<PathBuf>,
    model: Option<String>,
    endpoint: Option<String>,
    key_env: Option<String>,
    provider: Option<Arguments>,
    zdr: bool,
    evidence: Option<PathBuf>,
    completion_tokens: Option<u32>,
    limits: Limits,
}

fn options() -> Result<Options, String> {
    let args = std::env::args_os()
        .skip(1)
        .map(|s| s.into_string().map_err(|_| "Arguments must be UTF-8."))
        .collect::<Result<Vec<_>, _>>()?;
    let mut args = args.into_iter();
    if args.next().as_deref() != Some("run") {
        return Err(String::new());
    }
    let mut opts = Options::default();
    while let Some(flag) = args.next() {
        if matches!(&*flag, "--help" | "-h") {
            return Err(String::new());
        }
        if flag == "--zdr" {
            opts.zdr = true;
            continue;
        }
        let value = args
            .next()
            .ok_or_else(|| format!("Missing value for {flag}."))?;
        match flag.as_str() {
            "--task" => opts.task = Some(value.into()),
            "--root" => opts.roots.push(value.into()),
            "--model" => opts.model = Some(value),
            "--endpoint" => opts.endpoint = Some(value),
            "--key-env" => opts.key_env = Some(value),
            "--provider-json" => {
                opts.provider = Some(
                    serde_json::from_str(&value)
                        .map_err(|_| "--provider-json requires a JSON object.")?,
                )
            }
            "--evidence-dir" => opts.evidence = Some(value.into()),
            "--max-rounds" => opts.limits.max_rounds = number(&flag, &value)?,
            "--max-parallel" => opts.limits.max_parallel_calls = number(&flag, &value)?,
            "--max-tool-calls" => opts.limits.max_tool_calls = number(&flag, &value)?,
            "--wall-secs" => opts.limits.wall_timeout = Duration::from_secs(number(&flag, &value)?),
            "--max-tokens" => opts.limits.max_tokens = Some(number(&flag, &value)?),
            "--max-usd" => opts.limits.max_cost_usd = Some(number(&flag, &value)?),
            "--max-completion-tokens" => opts.completion_tokens = Some(number(&flag, &value)?),
            _ => return Err(format!("Unknown option {flag}.")),
        }
    }
    if opts.task.is_none() || opts.roots.is_empty() || opts.model.is_none() {
        return Err("--task, at least one --root, and --model are required.".into());
    }
    Ok(opts)
}

fn number<T: std::str::FromStr>(flag: &str, value: &str) -> Result<T, String> {
    value
        .parse()
        .map_err(|_| format!("Invalid numeric value for {flag}."))
}

#[derive(Serialize)]
struct CliReport<'a> {
    evidence_dir: &'a str,
    #[serde(flatten)]
    report: &'a Report,
}

fn run_cli(mut opts: Options) -> Result<ExitCode, Box<dyn std::error::Error>> {
    let endpoint = opts
        .endpoint
        .take()
        .unwrap_or_else(|| chat::OPENROUTER_ENDPOINT.into());
    let openrouter = chat::is_openrouter(&endpoint);
    if openrouter || opts.zdr {
        let provider = opts.provider.get_or_insert_with(Arguments::new);
        provider.insert("zdr".into(), true.into());
    }
    let (key_env, key_required) = match opts.key_env.as_deref() {
        Some(name) => (name, true),
        None if openrouter => ("OPENROUTER_API_KEY", true),
        None => ("DELEGATE_LOOP_API_KEY", false),
    };
    if key_env.is_empty()
        || !key_env
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return Err("--key-env must be an environment variable name.".into());
    }
    let key = match std::env::var(key_env) {
        Ok(value) if !value.trim().is_empty() => Some(value),
        Err(std::env::VarError::NotPresent) | Ok(_) if !key_required => None,
        _ => {
            return Err(format!(
                "Set {key_env} to the API key for this endpoint (never put it in an argument)."
            )
            .into())
        }
    };
    let model = ChatClient::new(ChatConfig {
        endpoint,
        model: opts.model.take().unwrap(),
        api_key: key,
        provider: opts.provider,
        max_completion_tokens: opts.completion_tokens,
    })?;
    let mut task = String::new();
    std::fs::File::open(opts.task.take().unwrap())?
        .take(65_537)
        .read_to_string(&mut task)?;
    if task.len() > 65_536 {
        return Err("The task brief exceeds 64 KiB.".into());
    }
    if task.trim().is_empty() {
        return Err("Task brief is empty.".into());
    }
    let tools = LocalFiles::new(&opts.roots)?;

    let temp = if opts.evidence.is_none() {
        Some(
            tempfile::Builder::new()
                .prefix("delegate-loop-evidence-")
                .tempdir()?,
        )
    } else {
        None
    };
    let evidence = opts
        .evidence
        .unwrap_or_else(|| temp.as_ref().unwrap().path().to_owned());
    let sink = DirectorySink::new(evidence)?;
    let evidence_dir = sink
        .root()
        .to_str()
        .ok_or("Evidence directory must be UTF-8.")?;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let report = runtime.block_on(run(&task, &model, &tools, &opts.limits, &sink));
    // A cancelled file operation on an unavailable mount may still be in the
    // blocking pool. Don't wait on it after the report deadline.
    runtime.shutdown_background();
    let report = report?;
    if let Some(temp) = temp {
        let _ = temp.keep();
    }
    let mut out = io::stdout().lock();
    serde_json::to_writer_pretty(
        &mut out,
        &CliReport {
            evidence_dir,
            report: &report,
        },
    )?;
    writeln!(out)?;
    out.flush()?;
    let status = match &report.status {
        Status::Complete => "complete".into(),
        Status::Incomplete { reason, detail } => {
            format!("incomplete ({reason:?}): {}", terminal_text(detail))
        }
        _ => "unknown status".into(),
    };
    eprintln!(
        "{status} — {} rounds, {} calls, {} evidence refs, {} failures, {} ms",
        report.usage.rounds,
        report.usage.calls,
        report.evidence.len(),
        report.failures.len(),
        report.usage.elapsed_ms
    );
    if !report.answer.is_empty() {
        eprintln!("{}", terminal_text(&report.answer));
    }
    Ok(if matches!(report.status, Status::Complete) {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

fn terminal_text(s: &str) -> String {
    s.chars()
        .filter(|&c| c == '\n' || !c.is_control())
        .collect()
}

fn main() -> ExitCode {
    match options() {
        Ok(opts) => match run_cli(opts) {
            Ok(status) => status,
            Err(e) => {
                eprintln!("delegate-loop: {}", terminal_text(&e.to_string()));
                ExitCode::from(2)
            }
        },
        Err(e) => {
            if !e.is_empty() {
                eprintln!("delegate-loop: {}", terminal_text(&e));
            }
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}
