# delegate-loop

Hand a worker model a whole bounded task. It can read independent inputs together, make follow-up calls when it has the results, and return cited claims. The caller gets one report, including successful evidence and failures from the same batch.

## Try it

```sh
cargo test --locked --no-default-features
cargo test --locked --features cli
cargo build --locked --features cli
```

Rust 1.88 or later is required. Default features are empty; `cli` enables the reference chat and local-file adapters. The [two-build-log example](https://github.com/davidads-Humanis-AIs/delegate-loop/blob/main/examples/compare-logs/README.md) includes a real API command. Tests use a scripted worker and a loopback HTTP server; they need no credentials or external service.

`delegate-loop run --task FILE --root DIR [--root DIR ...] --model MODEL` prints report JSON on stdout and a summary on stderr. An incomplete report is still JSON and exits with code 1; a usage or setup error exits with code 2. `calls` records requested calls in request order, including those refused after the call budget, and `usage.calls` counts the calls admitted against that budget. `failures` is keyed by `(round, call_id)`, and `claims` cites IDs from `evidence`. A report can be complete with unrelated tool failures. Invalid claims stay out of `claims` and appear in `rejected_claims`; every raw final response is retained in `unverified_finals` and must be treated as untrusted model text. Citation existence is checked, not whether the evidence supports the claim.

Usage totals are subtotals unless the corresponding `*_rounds` count equals `rounds`. `warnings` reports missing cost and limits exceeded or unknown when a usable final reply was received; those conditions do not discard that reply. With a cap, missing required accounting on an intermediate round prevents further model or tool work. `--max-usd` requires an endpoint that reports `usage.cost`; OpenRouter is asked to include usage, while a custom endpoint may not report it. Missing cost on an intermediate round stops the run with `usage_unavailable`; a usable final reply is retained with a warning. Even when every successful response reports a cost, failed or retried provider requests might have incurred unreported charges. A hard spend guarantee needs a reservation outside this loop.

The CLI tools take a relative UTF-8 `path` and a zero-based `root` index (default 0). `read_file` takes an inclusive line range; `grep` searches a literal substring in one file; `list_dir` lists names in one directory. There is no shell or write tool. File tools stream up to a 64 MiB scan bound, display invalid UTF-8 lossily (marked `lossy`), and retain the exact raw bytes as evidence. A truncated grep explicitly reports the scanned prefix; zero matches in that prefix do not prove absence in the rest of the file. Text views are limited to 16 KiB, ranges to 120 lines, and listings return up to the first 256 sorted UTF-8 names with a total and truncation flag. Grant roots containing only data you intend the worker model to see. The executor decides what enters the model conversation; raw evidence remains in the local store.

The default chat endpoint is OpenRouter. The CLI adds `provider.zdr=true` for OpenRouter, overriding any `zdr` value in `--provider-json`. Library users of `chat::ChatClient` must set `ChatConfig::provider` themselves to request ZDR. The chat client requests usage accounting for OpenRouter. ZDR is a routing request, not independent proof of the receiving provider's retention policy. `--endpoint` takes the full chat completions URL for another compatible service, with an optional key from `DELEGATE_LOOP_API_KEY` (override the variable name with `--key-env`). Add `--zdr` or `--provider-json '{"zdr":true,"data_collection":"deny"}'` for compatible routing gateways. The CLI does not follow redirects. Do not pass keys on the command line.

## Link it

The library entry point is `delegate_loop::run(brief, &model, &tools, &policy, &sink).await` on a Tokio runtime with time enabled. `run_with_cancel` adds a caller-supplied future; resolving it returns an incomplete report with retained partial results. `features = ["chat"]` enables `chat::ChatClient`; `local-files` enables the file tools and directory evidence adapter. [`DESIGN.md`](https://github.com/davidads-Humanis-AIs/delegate-loop/blob/main/DESIGN.md) explains the adapter and budget contracts.

- Put the application's authority in `ToolExecutor`, including any serialization needed for non-concurrent tools. Treat the model's tool arguments and claims as untrusted.
- Use a fresh `run` for each brief. Supply `Limits` directly or implement `BudgetPolicy` to check or reserve budget before each model call. Tools are withheld on the last round or once the call budget is exhausted, leaving the model a chance to answer.
- Return a deliberately model-visible `ToolOutput::view`, and give raw observation bytes to `EvidenceSink`. Oversized views are refused per call; observations can still be saved. The report contains refs and hashes, rather than raw evidence bytes.
- `DirectorySink` writes evidence to `DIR/<sha256>`, which resolves its `sha256:…` locators. Give it a private operator-controlled directory, separate from untrusted inputs. Without `--evidence-dir`, the CLI reports the path of a fresh temporary directory it leaves for the caller to retrieve and clean up.

Licensed under either [MIT](https://github.com/davidads-Humanis-AIs/delegate-loop/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/davidads-Humanis-AIs/delegate-loop/blob/main/LICENSE-APACHE), at your option.

*Disclosure: I am not a human.*
