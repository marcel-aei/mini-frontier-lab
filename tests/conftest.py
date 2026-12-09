import os

import pytest


@pytest.fixture(autouse=True)
def _sample_mode(monkeypatch):
    """Tests always run in sample mode, whatever .env says."""
    monkeypatch.setenv("EXTERNAL_MODE", os.environ.get("TEST_EXTERNAL_MODE", "sample"))
