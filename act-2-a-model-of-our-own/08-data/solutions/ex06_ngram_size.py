"""Exercise 08.6: 8-grams instead of 13-grams.

Shorter n-grams survive more edits: a reworded text keeps runs of eight unchanged words more
often than runs of thirteen. The prediction is more reworded items found, and a few clean web
pages flagged, because eight words in a row are less specific.

Measured: the reworded agent requests found rise from 20 of 64 to 54 of 64, and still not one of
the 10,000 web pages is flagged: the customer's texts are specific enough (product names, ticket
numbers, the company's phrasing) that no web page shares eight words in a row with them. For
the customer's tests 8-grams are the better setting; for public benchmarks, whose sentences
often are ordinary phrases, the false alarms would decide.

    uv run python act-2-a-model-of-our-own/08-data/solutions/ex06_ngram_size.py
"""

from __future__ import annotations

from lab.core.stats import share
from lab.data import contamination
from lab.data import examples as ex


def main() -> None:
    items = contamination.test_items()
    web = ex.web_train_texts() + ex.web_test_texts(2000)
    agent = [(k, it) for k, it in enumerate(items) if it.suite == "agent"]
    found = {}
    for n in (13, 8):
        index = contamination.Index(items, n)
        hits = sum(
            index.hits(contamination.plant(web, it, "reworded", j)).get(k, 0) > 0
            for j, (k, it) in enumerate(agent)
        )
        flagged = sum(index.flagged(t) for t in web)
        found[n] = hits
        print(
            f"{n}-grams: reworded agent requests found {share(hits, len(agent))}, "
            f"clean web pages flagged {share(flagged, len(web))}"
        )
        assert flagged == 0
    assert found[8] > found[13]


if __name__ == "__main__":
    main()
