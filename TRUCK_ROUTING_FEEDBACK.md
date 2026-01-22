# Truck Routing Scenario Feedback

## UTF-8 Console Issue (Windows)
The demo uses emoji and (previously) box-drawing characters. On Windows, the default console encoding is often `cp1252`, which cannot render those characters. This causes `UnicodeEncodeError` and the script exits before the truck scenario runs.

## Fix
A cross-platform runner has been added: `run_demo.py`. It detects Windows and sets `PYTHONUTF8=1` before running `demo.py`, preventing the encoding crash.

Use:
`python run_demo.py`

## Documentation Updates
- Updated `OVERVIEW.md` to reflect the 100% ML agreement figure from held-out tests.
- Clarified Hungarian’s advantage as up to 35% in scarce-resource scenarios.
- Switched Quick Start to use `run_demo.py` for cross-platform execution.
- Polished `README.md` and `QUICKSTART.md` with ASCII-safe formatting and Windows UTF-8 notes.
- Pinned core dependency versions in `requirements.txt` and updated install commands to use it.
- Added deterministic seeds for ML training and data generation in `ml_allocator.py`.
- Added a pytest smoke test (`test/test_smoke.py`) to verify the core assignment path.
- Added traceability links in `OVERVIEW.md` pointing to `RESULTS.md` and `TEST_SUMMARY.md`.
- Added `run.py` CLI wrapper with `demo`, `smoke`, `unit`, and `all` modes; documented usage in `README.md` and `QUICKSTART.md`.
- Adjusted smoke test invocation to target `test/test_smoke.py` directly to avoid argparse-based scripts during pytest collection.
- Added `.gitignore` to exclude Python caches, virtual envs, and common editor files.
