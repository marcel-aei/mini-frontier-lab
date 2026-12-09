import os

import pytest


@pytest.fixture(autouse=True)
def _sample_mode(monkeypatch):
    """Tests laufen immer im Sample-Modus, egal was in .env steht."""
    monkeypatch.setenv("EXTERNAL_MODE", os.environ.get("TEST_EXTERNAL_MODE", "sample"))
