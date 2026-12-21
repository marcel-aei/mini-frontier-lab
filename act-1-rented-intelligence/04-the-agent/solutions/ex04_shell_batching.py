"""Solution to exercise 04.4: where the one shell tool saves its tokens.

The command-line tool of lesson 04.4 can run several commands in one call. If batching were
the saving, the shell runs would need clearly fewer steps than the designed tools. They do not:
per solved run the steps barely change, because a ticket needs only two or three reads anyway.
What falls are the tokens of every request: the prompt carries one tool description instead of
eight, and every result is plain text instead of JSON. So the saving comes from what each
request carries, not from fewer requests.

The commands of a call are split as the tool splits them (``;``, ``&&`` and new lines).

    uv run python act-1-rented-intelligence/04-the-agent/solutions/ex04_shell_batching.py
"""

from __future__ import annotations

from lab.agent import examples as ex
from lab.agent import metrics
from lab.agent.tools import _commands


def main() -> None:
    for p in ex.PROVIDERS:
        shell = ex.runs(p, "shell")
        designed = ex.runs(p, "skills")[: 2 * len(ex.tasks())]
        calls = [args["command"] for r in shell for name, args in r.tool_trace if name == "shell"]
        batched = sum(len(_commands(c)) > 1 for c in calls)
        commands = sum(len(_commands(c)) for c in calls)
        s, d = metrics.per_success(shell), metrics.per_success(designed)
        first = [r.responses[0].usage.prompt_tokens for r in shell]
        first_d = [r.responses[0].usage.prompt_tokens for r in designed]
        print(
            f"{p:<10}batched calls {batched}/{len(calls)}, {commands / len(calls):.1f} commands per call; "
            f"steps per solved run {s['steps']:.1f} against {d['steps']:.1f}; "
            f"tokens per solved run {s['tokens']:,.0f} against {d['tokens']:,.0f}; "
            f"first request {sum(first) / len(first):,.0f} against {sum(first_d) / len(first_d):,.0f} tokens"
        )
        assert 0 < batched < len(calls)
        assert s["tokens"] < d["tokens"]
        assert abs(s["steps"] - d["steps"]) < 1.5
        assert sum(first) < sum(first_d)


if __name__ == "__main__":
    main()
