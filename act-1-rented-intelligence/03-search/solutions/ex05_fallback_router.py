"""Solution to exercise 03.5: answer with one search, fall back to the tool on "unknown".

The router costs one search-and-answer for every question, plus a full agent run for those the
first answer gives up on. Its accuracy and cost follow from the recorded runs of the lesson
without a new call: the agent's answer to a question does not depend on whether a RAG answer
came first. That is an approximation (a real router could pass the first results on), so the
router's numbers are a calculation from measurements, not a measurement of a router.

When the router is the better product: when most questions are answered by one search and the
first answer says "unknown" instead of guessing. It then costs close to RAG and answers close to
the agent. If the first answer guesses wrongly instead of saying "unknown", the router never
falls back and keeps the error; the column "wrong, not unknown" counts those cases.

    uv run python act-1-rented-intelligence/03-search/solutions/ex05_fallback_router.py
"""

from __future__ import annotations

from lab.core.stats import share
from lab.search import examples as ex


def gives_up(answer: str) -> bool:
    return answer.strip().strip(".").lower() in {"unknown", "not found", "none", ""}


def main() -> None:
    print(
        f"{'provider':<10}{'mode':<8}{'accuracy':<22}{'cents/question':>15}{'fallbacks':>11}"
        f"{'wrong, not unknown':>20}"
    )
    for provider in ex.PROVIDERS:
        rag = ex.run_answers(ex.answer_client(provider, "rag"), "rag")
        agent = ex.run_answers(ex.answer_client(provider, "agent"), "agent")
        n = len(rag)
        rows = {
            "rag": ([a.correct for a in rag], [a.cost_usd for a in rag]),
            "agent": ([a.correct for a in agent], [a.cost_usd for a in agent]),
        }
        routed_ok, routed_cost, fallbacks = [], [], 0
        for first, second in zip(rag, agent, strict=True):
            if gives_up(first.answer):
                fallbacks += 1
                routed_ok.append(second.correct)
                routed_cost.append(first.cost_usd + second.cost_usd)
            else:
                routed_ok.append(first.correct)
                routed_cost.append(first.cost_usd)
        rows["router"] = (routed_ok, routed_cost)
        wrong_guesses = sum(not a.correct and not gives_up(a.answer) for a in rag)
        for mode, (ok, cost) in rows.items():
            extra = f"{fallbacks:>11}{wrong_guesses:>20}" if mode == "router" else ""
            print(
                f"{provider:<10}{mode:<8}{share(sum(ok), n):<22}{100 * sum(cost) / n:>15.3f}{extra}"
            )
        assert (
            sum(rows["rag"][1]) <= sum(routed_cost) <= sum(rows["rag"][1]) + sum(rows["agent"][1])
        )


if __name__ == "__main__":
    main()
