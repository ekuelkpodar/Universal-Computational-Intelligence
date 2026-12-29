# Release verification

Revision `8116d5057fc0f7a6559c68087d42738294284d23` (uncommitted changes: True), 2026-12-29T23:39:54.031724+00:00.

| Step | Command | Exit | Seconds |
|---|---|---|---|
| discovery | `uv run pytest -q tests/integration/test_discovery.py` | 0 | 21.9 |
| cross_engine | `uv run pytest -q tests/integration/test_cross_engine.py` | 0 | 5.9 |
| ruff | `uv run ruff check packages tests scripts benchmarks examples` | 0 | 0.1 |
| full_suite | `uv run pytest -q -ra -p no:cacheprovider --junitxml=/tmp/ucip-release-v1aqhnv3/junit.xml` | 0 | 441.1 |
| examples | `UCIP_RUN_EXAMPLES=1 uv run pytest -q -ra tests/integration/test_examples.py` | 0 | 126.5 |
| benchmarks | `uv run python benchmarks/run_benchmarks.py --output /home/user/Universal-Computational-Intelligence/docs/validation/release/benchmark-report.md` | 0 | 176.8 |
| catalog | `uv run ucip catalog` | 0 | 2.3 |
| web | `npm ci && npm run build && npm test` | 0 | 8.9 |
| diff_check | `git diff --check` | 0 | 0.0 |
| coverage | `uv run python scripts/check_coverage.py --trace /tmp/ucip-release-v1aqhnv3/coverage-trace.json --write` | 0 | 1.6 |

## Test counts

- passed: 1171
- failed: 0
- errors: 0
- skipped: 21
- unavailable: 0
- xfailed: 21
- external_validation_passed: 314
- independent_replication_passed: 94

## Gates

- commands_succeeded: pass
- no_failed_tests: pass
- no_unexpected_skips: pass
- required_evidence_present: pass

Skip ledger: 21 skips, 0 unexpected (skip_ledger.json).
