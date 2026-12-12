"""Checks that every build-session ladder ends where this commit is.

A ladder is a branch ``stage/NN-slug`` whose commits build a chapter's code step by step. Its last
commit must contain the same code, tests and cassettes as the commit being checked, otherwise a
viewer who follows the build session ends up somewhere else than the course.

    uv run python scripts/check_stages.py              # compare with the local origin/stage/* refs
    uv run python scripts/check_stages.py --require    # CI: fail if no ladder was fetched

CI fetches the ladders first:

    git fetch --depth=1 origin '+refs/heads/stage/*:refs/remotes/origin/stage/*'

Only the paths in ``COMPARED`` count. Lesson text, notebooks and docs may differ.
"""

from __future__ import annotations

import argparse
import subprocess
import sys

COMPARED = [
    "src",
    "tests",
    "data/fixtures",
    "act-*/*/checkpoint",
    "act-*/*/solutions",
    "pyproject.toml",
    "uv.lock",
]


def git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout.strip()


def ladders() -> list[str]:
    refs = git("for-each-ref", "--format=%(refname:short)", "refs/remotes/origin/stage/")
    return [r for r in refs.splitlines() if r]


def chapter_in(ladder: str, rev: str = "HEAD") -> bool:
    """Whether the chapter a ladder builds exists in ``rev``. A ladder for a chapter that is
    still in its own pull request cannot end at a commit without that chapter; it is checked
    by that pull request, and by every commit once the chapter is merged."""
    slug = ladder.rsplit("/", 1)[-1]
    acts = [
        a for a in git("ls-tree", "-d", "--name-only", rev).splitlines() if a.startswith("act-")
    ]
    return any(git("ls-tree", "-d", "--name-only", rev, f"{a}/{slug}") for a in acts)


def differing_files(ladder: str, rev: str = "HEAD") -> list[str]:
    pathspecs = [f":(glob){p}/**" if "*" in p else p for p in COMPARED]
    out = git("diff", "--name-only", ladder, rev, "--", *pathspecs)
    return [line for line in out.splitlines() if line]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--require", action="store_true", help="fail if no ladder is found")
    parser.add_argument("--rev", default="HEAD", help="commit to compare with (default HEAD)")
    args = parser.parse_args()

    found = ladders()
    if not found:
        print("No ladder found under refs/remotes/origin/stage/.")
        return 1 if args.require else 0

    stale = 0
    for ladder in found:
        name = ladder.removeprefix("origin/")
        if not chapter_in(ladder, args.rev):
            print(f"skip    {name}: its chapter is not in this commit yet")
            continue
        files = differing_files(ladder, args.rev)
        if not files:
            print(f"ok      {name} ends at this commit")
            continue
        stale += 1
        shown = "\n".join(f"          {f}" for f in files[:20])
        more = f"\n          ... and {len(files) - 20} more" if len(files) > 20 else ""
        print(
            f"STALE   {name} differs from this commit in {len(files)} file(s):\n{shown}{more}\n"
            f"        This change touches code that the build session '{name}' builds.\n"
            f"        Rebuild the ladder so that its last step equals this commit, force-push\n"
            f"        {name}, then re-run this job. See 'Build-session ladders' in AGENTS.md."
        )
        print(
            f"::error title=Build-session ladder out of date::{name} no longer ends at this "
            f"commit ({len(files)} file(s) differ). Rebuild and force-push it, then re-run."
        )
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main())
