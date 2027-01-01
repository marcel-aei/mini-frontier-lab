"""The customer's recorded conversations inside the cluster, small enough for one ConfigMap.

A day of traffic holds hundreds of megabytes of tokens, but it is drawn from a few hundred recorded
conversations: a draw is a conversation and a number (``salt``) added to every token after the
prompt its class shares (``lab.serve.traffic``). So only those two travel, and the pod that
sends a request computes its prompt. The file is written by ``lab.ops.load.pack``: one line of JSON,
then all tokens as 32-bit integers, compressed.
"""

import json
import lzma
import sys
from array import array


class Recorded:
    def __init__(self, packed: bytes):
        raise NotImplementedError

    def turns(self, conversation: str) -> list[list[int]]:
        """(prompt tokens, reply tokens) of every request of a conversation."""
        raise NotImplementedError

    def prompt(self, conversation: str, salt: int, length: int) -> list[int]:
        raise NotImplementedError

    def body(self, conversation: str, salt: int, turn: int) -> dict:
        """The request of one turn: as many tokens as the recorded reply has, whatever the model
        would rather say."""
        raise NotImplementedError


def load(path: str) -> Recorded:
    raise NotImplementedError
