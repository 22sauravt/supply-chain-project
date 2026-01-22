"""
Run demo.py with sane defaults across OSes.
On Windows, enable UTF-8 so emoji/box drawing print without errors.
"""

import os
import sys
import subprocess


def main() -> int:
    env = os.environ.copy()
    if os.name == "nt":
        env.setdefault("PYTHONUTF8", "1")

    return subprocess.call([sys.executable, "demo.py"], env=env)


if __name__ == "__main__":
    raise SystemExit(main())
