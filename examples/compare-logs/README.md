# Compare two build logs

From the crate root, with `OPENROUTER_API_KEY` set for a ZDR-capable account:

```sh
cargo run --locked --features cli --bin delegate-loop -- run \
  --task examples/compare-logs/task.md --root examples/compare-logs/logs \
  --endpoint https://openrouter.ai/api/v1/chat/completions \
  --model anthropic/claude-haiku-5.5 --zdr \
  --provider-json '{"data_collection":"deny"}' \
  --max-rounds 4 --max-tool-calls 8 --max-completion-tokens 1200 --max-usd 0.05 \
  --evidence-dir /path/to/private/evidence > report.json
```

Replace `/path/to/private/evidence` with a writable directory you control, or omit the option to get a fresh temporary evidence directory whose location appears in the report.

Expected: `restore_index` is the first divergence (baseline passed, candidate failed); the candidate expected generation 4 and got 3. The report should have two calls in round 1 and a diagnostic read in a later round. Each cited ID resolves to a file named by its SHA-256 in the evidence directory. The diagnostic and both initial ranges can also be verified against the sample logs directly.
