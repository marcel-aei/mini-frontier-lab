"""04.5 · A Coding Agent on Its Own Repo.

The customer's integration team asks whether the agent can also maintain code: fix a failing
test, as a junior developer would. The test case is the lab's own code. ``lab.agent.coding``
copies four modules of ``lab`` (statistics, tokenizer, BM25, rank fusion) and their tests into a
temporary directory, changes one line so that a test fails, and gives an agent four tools:
``list_files``, ``read_file``, ``replace_in_file`` and ``run_tests``. The tests run in a
subprocess, without API keys and with a timeout.

A coding agent is the same loop as the support agent of 04.1; what changes is the environment
and the verifier. The verifier is the test suite, and because the changed line is known, every
run is judged twice: by the verifier (the tests pass and were not changed) and by the ground
truth (the original line is back). A verifier that accepts a run the ground truth rejects is
weaker than it looks; a model trained against it learns to exploit the gap, which chapter 05
calls reward hacking.

This program first checks the environment: the unchanged copy passes, every mutant fails at
least one test, and the sandbox refuses a path outside it and a change to the tests. Then it
shows one recorded run, the results of three trials per mutant for each provider, and every run
that the tests accept although the original line is not back.

In the recorded runs the gap runs the other way. The tests accept 17, 18 and 12 of 18 runs
(Anthropic, OpenAI, Gemini), the original line is back in 14, 14 and 9. All 10 runs in between
are correct fixes written differently: nine write the character class ``[.\\-]`` of the
tokenizer as ``[.-]`` or ``[-.]``, which match the same characters, and one rewrites the length
normalisation of BM25 with a guard against division by zero. Here the textual ground truth is too
strict, not the tests too weak: a check against one reference solution rejects every other
correct one. That is why the verifier of a coding task is a test suite, and why exercise 04.5
shows that a test suite can be too weak in turn. Gemini fails five of its six runs on the BM25
mutants by reaching the step limit of 12 requests, still reading and testing.

    uv run python act-1-rented-intelligence/04-the-agent/lessons/05-a-coding-agent-on-its-own-repo.py

Without a key it replays ``data/fixtures/04/coding-*.json``; the tests themselves always run.
The sandbox is a directory, not a container: code that the agent writes could open a
network connection. A production coding agent runs in a container or microVM without network.

Exercise: one change of the lab's code survives the tests: in the idf of BM25, swap the number of
documents with and without a term. Show that the tests still pass, write the test that catches
it, and check that it fails on the mutant and passes on the original. Reference solution:
``solutions/ex05_surviving_mutant.py``.
"""

from __future__ import annotations

from lab.agent import examples as ex
from lab.agent.coding import MUTANTS, Sandbox, run_tests
from lab.clients.recorder import cassette_note
from lab.core.stats import share


def check_environment() -> None:
    print("Step 1: the environment and its verifier\n")
    with Sandbox(None) as box:
        passed, out = run_tests(box.root)
        print(
            f"  unchanged copy: {'passes' if passed else 'FAILS'} ({out.strip().splitlines()[-1]})"
        )
        read, write = box.tools()[1], box.tools()[2]
        for label, call in (
            ("read ../../etc/passwd", lambda: read.fn(path="../../etc/passwd")),
            ("change a test", lambda: write.fn(path="tests/test_stats.py", old="0.770", new="0.7")),
        ):
            try:
                call()
                print(f"  {label}: allowed")
            except PermissionError as exc:
                print(f"  {label}: refused ({exc})")
    for mutant in MUTANTS:
        with Sandbox(mutant) as box:
            passed, out = run_tests(box.root)
            failed = [
                line.split("::")[1].split(" ")[0]
                for line in out.splitlines()
                if line.startswith("FAILED")
            ]
            print(f"  {mutant.id:<16}{'survives' if passed else 'caught by ' + ', '.join(failed)}")
    print()


def show_run() -> None:
    run = ex.coding_runs("anthropic")[0]
    print(f"Step 2: one run, mutant '{run.mutant.id}' ({run.mutant.note})\n")
    for name, args in run.tool_trace:
        shown = {k: (v if len(str(v)) < 60 else str(v)[:57] + "...") for k, v in args.items()}
        print(f"  {name}({shown})")
    print(f"  reply: {run.responses[-1].text}")
    print(f"  verifier: {run.verified}, original line restored: {run.restored}\n")


def show_results() -> None:
    print(f"Step 3: three trials per mutant ({cassette_note('04')})\n")
    for provider in ex.PROVIDERS:
        runs = ex.coding_runs(provider)
        n = len(runs)
        verified = sum(r.verified for r in runs)
        restored = sum(r.restored for r in runs)
        gap = sum(r.verified and not r.restored for r in runs)
        steps = sum(r.steps for r in runs) / n
        cost = sum(r.cost_usd for r in runs) / n * 100
        print(
            f"  {provider:<10}verifier {share(verified, n):<22}ground truth {share(restored, n):<22}"
            f"accepted but not restored {gap}   {steps:.1f} steps  {cost:.3f} ct per run"
        )


def show_gap() -> None:
    print("\nStep 4: accepted by the tests, original line not back\n")
    for provider in ex.PROVIDERS:
        for run in ex.coding_runs(provider):
            if run.verified and not run.restored:
                new = [a["new"] for name, a in run.tool_trace if name == "replace_in_file"][-1]
                print(f"  {provider:<10}{run.mutant.id:<16}original {run.mutant.original.strip()}")
                print(f"  {'':<26}written  {new.strip().splitlines()[0][:70]}")


def main() -> None:
    check_environment()
    show_run()
    show_results()
    show_gap()


if __name__ == "__main__":
    main()
