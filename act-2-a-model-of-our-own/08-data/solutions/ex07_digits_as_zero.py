"""Exercise 08.7: what normalizing every digit to 0 does to the domain text.

FineWeb sets every digit to 0 before shingling, so that a page whose only change is a date counts
as a copy. The tickets and manuals of different companies differ mostly in their numbers: error
codes, values, serial numbers. With the digits gone, they look alike. Clustered without a check,
the 4,280 documents collapse to 40, one per company or fewer; checked at a Jaccard similarity of
0.75, 981 stay, and of the 1,600 tickets only 338. Without the normalization the check keeps all
1,600. The normalization is a choice about what makes two documents different, and for this text
the digits do.

    uv run python act-2-a-model-of-our-own/08-data/solutions/ex07_digits_as_zero.py
"""

from __future__ import annotations

from lab.core.stats import share
from lab.data import examples as ex


def main() -> None:
    dd = ex.domain_dedup()
    total = sum(dd["before"].values())
    for way in ("clusters", "clusters, digits as 0", "verified", "verified, digits as 0"):
        print(f"{way:>22}: kept {share(sum(dd[way].values()), total)}, tickets {dd[way]['ticket']}")
    assert sum(dd["clusters, digits as 0"].values()) == 40
    assert dd["verified"]["ticket"] == 1600 and dd["verified, digits as 0"]["ticket"] == 338


if __name__ == "__main__":
    main()
