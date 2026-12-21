"""Every recorded GPU run of chapters 10 and 11 says how it was started (docs/reproducing.md)."""

from __future__ import annotations

import json
import shlex
from pathlib import Path

import pytest

FIXTURES = Path(__file__).resolve().parents[1] / "data" / "fixtures"
RUNS = sorted(p for ch in ("10", "11") for p in (FIXTURES / ch / "gpu").glob("pt-*") if p.is_dir())


@pytest.mark.parametrize("run", RUNS, ids=lambda p: p.name)
def test_the_launch_is_recorded(run: Path):
    launch = json.loads((run / "launch.json").read_text())
    train = json.loads((run / "train.json").read_text())
    inputs = launch["inputs"]
    assert run.name.startswith(inputs["plan"] + "-") and train["plan"] == inputs["plan"]
    args = shlex.split(inputs["args"])
    init = args[args.index("--init-run") + 1] if "--init-run" in args else ""
    assert init == train.get("init_run", "")
    assert launch["commit"] in (run / "vm.log").read_text()[:600]
    if "args" in train:  # runs from the commit that records its arguments
        assert train["args"] == args


def test_the_published_order_lists_every_run():
    text = (FIXTURES.parents[1] / "docs" / "reproducing.md").read_text()
    assert all(f"`{run.name}`" in text for run in RUNS)
