"""The server must boot on an image with no history directory.

The image ships without /app/history, and sqlite will not create a missing
parent directory, so the server died at startup unless a volume happened to be
mounted there. Runs main.py in a subprocess because it does its work at import,
and a fresh interpreter is the only way to import it with a different
HISTORY_DB_PATH without disturbing the module the other server tests share.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi", reason="fastapi not installed")

SERVER = Path(__file__).resolve().parents[1] / "server"

BOOT = """
from unittest.mock import MagicMock, patch
patch("mem0.Memory.from_config", return_value=MagicMock()).start()
import main
"""


def test_server_creates_a_missing_history_directory_at_boot(tmp_path):
    history = tmp_path / "not-mounted" / "history.db"
    env = {
        **os.environ,
        "HISTORY_DB_PATH": str(history),
        "AUTH_DISABLED": "true",
        "MEM0_TELEMETRY": "false",
        "OPENAI_API_KEY": "fake-key",
    }
    r = subprocess.run([sys.executable, "-c", BOOT], cwd=SERVER, env=env,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    assert history.parent.is_dir()
