# Release verification

Revision `3c4ea2ff098214098322d5f4aa3547e59a47e657` (uncommitted changes when the run started: none), 2027-01-01T21:35:38.723596+00:00.

| Step | Command | Exit | Seconds |
|---|---|---|---|
| discovery | `uv run pytest -q tests/integration/test_discovery.py` | 0 | 23.2 |
| cross_engine | `uv run pytest -q tests/integration/test_cross_engine.py` | 0 | 7.5 |
| ruff | `uv run ruff check packages tests scripts benchmarks examples` | 0 | 0.0 |
| full_suite | `uv run pytest -q -ra -p no:cacheprovider --junitxml=/tmp/ucip-release-a95zpb5e/junit.xml` | 0 | 623.5 |
| examples | `UCIP_RUN_EXAMPLES=1 uv run pytest -q -ra tests/integration/test_examples.py` | 0 | 152.9 |
| benchmarks | `uv run python benchmarks/run_benchmarks.py --output /home/user/Universal-Computational-Intelligence/docs/validation/release/benchmark-report.md` | 0 | 221.0 |
| catalog | `uv run ucip catalog` | 0 | 2.9 |
| web | `npm ci && npm run build && npm test` | 0 | 12.3 |
| diff_check | `git diff --check` | 0 | 0.0 |
| coverage | `uv run python scripts/check_coverage.py --trace /tmp/ucip-release-a95zpb5e/coverage-trace.json --write` | 0 | 2.1 |

## Test counts

- passed: 1347
- failed: 0
- errors: 0
- skipped: 21
- unavailable: 0
- xfailed: 1
- external_validation_passed: 314
- independent_replication_passed: 98

## Gates

- commands_succeeded: pass
- no_failed_tests: pass
- no_unexpected_skips: pass
- required_evidence_present: pass

Skip ledger: 21 skips, 0 unexpected (skip_ledger.json).
