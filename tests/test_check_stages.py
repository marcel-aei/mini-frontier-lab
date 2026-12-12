"""scripts/check_stages.py: a ladder is stale exactly when compared paths differ, and skipped
while its chapter is not in the commit."""

import importlib.util
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_stages", ROOT / "scripts/check_stages.py")
check_stages = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_stages)


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def _repo(tmp_path):
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "act-1-x/01-y/checkpoint").mkdir(parents=True)
    (repo / "act-1-x/01-y/lessons").mkdir(parents=True)
    (repo / "src/a.py").write_text("x = 1\n")
    (repo / "act-1-x/01-y/checkpoint/test_c.py").write_text("")
    (repo / "act-1-x/01-y/lessons/01.md").write_text("text\n")
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "base")
    _git(repo, "update-ref", "refs/remotes/origin/stage/01-y", "HEAD")
    return repo


def _commit(repo, path, text):
    (repo / path).write_text(text)
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "change")


def test_lesson_text_may_differ(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    _commit(repo, "act-1-x/01-y/lessons/01.md", "new text\n")
    monkeypatch.chdir(repo)
    assert check_stages.ladders() == ["origin/stage/01-y"]
    assert check_stages.differing_files("origin/stage/01-y") == []


def test_code_and_checkpoint_changes_make_the_ladder_stale(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    _commit(repo, "src/a.py", "x = 2\n")
    _commit(repo, "act-1-x/01-y/checkpoint/test_c.py", "# changed\n")
    monkeypatch.chdir(repo)
    assert check_stages.differing_files("origin/stage/01-y") == [
        "act-1-x/01-y/checkpoint/test_c.py",
        "src/a.py",
    ]


def test_a_ladder_of_a_chapter_not_yet_merged_is_skipped(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    _git(repo, "update-ref", "refs/remotes/origin/stage/02-z", "HEAD")
    monkeypatch.chdir(repo)
    assert check_stages.chapter_in("origin/stage/01-y")
    assert not check_stages.chapter_in("origin/stage/02-z")
