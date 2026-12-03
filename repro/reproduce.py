"""Re-run both studies and verify all archived scientific results."""

import os
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2")
    for script in ("run.py", "extensions.py", "boundary.py", "variation.py", "audit_sensitivity.py", "verify.py"):
        subprocess.run([sys.executable, str(root / "repro" / script)],
                       cwd=root, env=env, check=True)


if __name__ == "__main__":
    main()
