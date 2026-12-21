"""Tokens for lexical search: lower case, codes and numbers kept whole, stop words dropped.

``E-417`` stays one token and ``1.2`` stays one number, because those are exactly the strings
a user copies from a display or a manual.
"""

from __future__ import annotations

import re

TOKEN = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")

_STOP = """a an and are as at be by can do does for from has have how i if in is it its my of on or
our than that the their then there this to was what when where which who why will with you your"""
STOP_WORDS = frozenset(_STOP.split())


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP_WORDS]
