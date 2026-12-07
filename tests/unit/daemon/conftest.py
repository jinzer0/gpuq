from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from daemon_harness import Env, make_env  # noqa: E402


@pytest.fixture
def env(config, tmp_path) -> Env:
    return make_env(config, tmp_path)
