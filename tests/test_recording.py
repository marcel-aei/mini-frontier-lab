"""Cassette notes and the secret scanner used by the workflow "Record fixtures"."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from lab.clients.recorder import cassette_note

ROOT = Path(__file__).resolve().parents[1]


def _write(dir_: Path, name: str, meta: dict) -> None:
    dir_.mkdir(parents=True, exist_ok=True)
    (dir_ / name).write_text(json.dumps({"meta": meta, "interactions": []}))


def test_note_for_synthetic_recorded_and_mixed(tmp_path):
    _write(tmp_path / "01", "a.json", {"synthetic": True})
    assert cassette_note("01", tmp_path) == "synthetic cassettes in API format"
    _write(tmp_path / "01", "b.json", {"synthetic": False, "recorded_at": "2026-12-10"})
    assert cassette_note("01", tmp_path).startswith("partly recorded API responses on 2026-12-10")
    _write(tmp_path / "01", "a.json", {"synthetic": False, "recorded_at": "2026-12-10"})
    assert cassette_note("01", tmp_path) == "API responses recorded on 2026-12-10"


def test_chapter01_cassettes_are_labelled():
    assert cassette_note("01")


def _scanner():
    spec = importlib.util.spec_from_file_location("scan", ROOT / "scripts" / "scan_secrets.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_scanner_finds_key_values_and_formats(tmp_path, monkeypatch, capsys):
    scan = _scanner()
    key = "test-value-" + "x" * 24
    monkeypatch.setenv("OPENAI_API_KEY", key)
    clean = tmp_path / "clean.json"
    clean.write_text('{"url": "https://api.openai.com/v1/responses", "request": {}}')
    assert scan.main([str(tmp_path)]) == 0
    (tmp_path / "leak.json").write_text(json.dumps({"note": f"key {key}"}))
    assert scan.main([str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "value of OPENAI_API_KEY" in out and key not in out


def test_scanner_finds_auth_headers(tmp_path):
    (tmp_path / "c.json").write_text(json.dumps({"headers": {"x-api-key": "redacted"}}))
    assert _scanner().main([str(tmp_path)]) == 1


def test_scanner_reports_where_a_key_format_sits_but_not_the_key(tmp_path, monkeypatch, capsys):
    scan = _scanner()
    key = "sk-proj-" + "Ab1" * 10
    monkeypatch.setenv("OPENAI_API_KEY", key)
    data = {"interactions": [{"response": {"output": [{"text": "x " + key[:30] + "..."}]}}]}
    (tmp_path / "c.json").write_text(json.dumps(data))
    assert scan.main([str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "first 16 characters of OPENAI_API_KEY" in out
    assert "OpenAI key format at .interactions[0].response.output[0].text" in out
    assert key[:12] not in out
