import argparse
import os
import subprocess
import sys


ROOT = os.path.dirname(os.path.abspath(__file__))


def _run(cmd, env=None):
    return subprocess.call(cmd, cwd=ROOT, env=env)


def _demo():
    env = os.environ.copy()
    if os.name == "nt":
        env.setdefault("PYTHONUTF8", "1")
    return _run([sys.executable, "demo.py"], env=env)


def _smoke():
    return _run([sys.executable, "-m", "pytest", "-q", "test/test_smoke.py"])


def _unit():
    return _run([sys.executable, "test/example_test.py"])


def _all_tests():
    scripts = [
        "test/example_test.py",
        "test/large_scale_test.py",
        "test/comprehensive_comparison.py",
        "test/multi_scenario_comparison.py",
        "test/edge_case_comparison.py",
        "test/demo_ml_comparison.py",
    ]
    for script in scripts:
        code = _run([sys.executable, script])
        if code != 0:
            return code
    return 0


def main():
    parser = argparse.ArgumentParser(
        description="Project CLI: run demos and tests."
    )
    parser.add_argument(
        "mode",
        choices=["demo", "smoke", "unit", "all"],
        help="demo=run demo, smoke=pytest -q, unit=example_test, all=all test scripts",
    )
    args = parser.parse_args()

    if args.mode == "demo":
        return _demo()
    if args.mode == "smoke":
        return _smoke()
    if args.mode == "unit":
        return _unit()
    if args.mode == "all":
        return _all_tests()

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
