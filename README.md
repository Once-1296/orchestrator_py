# orchestrator_py

The Python part of the [Polyglot Pipeline](../README.md). It supervises the Go fetcher and
C++ encoder, reads their segments zero-copy, serves the Streamlit dashboard, and runs the
benchmarks and soak tests.

```sh
uv sync
uv run polyglot run [--no-ui] [-v]     # fetcher + encoder (+ dashboard on :8501) under the supervisor
uv run polyglot ui                     # just the dashboard
uv run polyglot status                 # print data/run/status.json
uv run polyglot bench  [--impl python cpp cpp-generic] [--reuse-corpus] [--threads N]
uv run polyglot soak   [--duration 6h] [--every 30]   # sample a running pipeline
uv run polyglot soak-report [file]                    # stats, catch-up vs live phases, verdicts
```

All commands read the superproject's `pipeline.toml` (`--config` to override).

## Modules

| module | role |
|---|---|
| `polyglot.supervisor` | starts, restarts and stops child processes. Writes `status.json` (RSS, CPU, backlog, disk, fetcher metrics) |
| `polyglot.binfile` | segment reader: `mmap` + numpy views, no copies. zstd STR blobs are decompressed on demand into a bounded LRU. Also the reference writer, which is the executable spec of the format |
| `polyglot.pyencoder` | pure-Python encoder: the benchmark baseline and the reference for the C++ generic flatten (with sparse spill) |
| `polyglot.soak` | soak recorder and phase-aware report (excludes cursor catch-up from freshness and RSS slopes) |
| `polyglot.gh_analytics` / `gh_view` | GH Archive analytics over the hybrid columns |
| `app.py` | Streamlit dashboard: disk, network, backlog, per-source rates, data browser, GH analytics |

## Test

```sh
uv run pytest -q
```

`tests/test_cpp_compat.py` checks that the C++ encoder and `pyencoder` produce the same
segments. It runs against `../json_encoder_cpp/build/release/json_encoder_cli`, or
`POLYGLOT_CPP_CLI=<path>`, and skips when neither exists.

MIT licensed. See [LICENSE](LICENSE).
