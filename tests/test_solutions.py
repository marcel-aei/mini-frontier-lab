"""Every reference solution runs and its own checks pass, so solutions cannot rot."""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOLUTIONS = sorted(ROOT.glob("act-*/*/solutions/*.py"))


def test_solutions_exist():
    assert SOLUTIONS


@pytest.mark.parametrize("path", SOLUTIONS, ids=lambda p: f"{p.parts[-3][:2]}/{p.stem}")
def test_solution_runs(path, capsys):
    runpy.run_path(str(path), run_name="__main__")
    assert capsys.readouterr().out.strip()
