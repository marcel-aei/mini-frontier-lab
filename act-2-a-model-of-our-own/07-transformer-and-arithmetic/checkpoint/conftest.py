import pytest


@pytest.fixture(autouse=True)
def _sample_mode(monkeypatch):
    monkeypatch.setenv("EXTERNAL_MODE", "sample")
