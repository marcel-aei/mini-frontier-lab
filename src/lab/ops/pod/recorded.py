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
        head, _, body = lzma.decompress(packed).partition(b"\n")
        self.head = json.loads(head)
        self.tokens = array("I")
        self.tokens.frombytes(body)
        if sys.byteorder == "big":
            self.tokens.byteswap()

    def turns(self, conversation: str) -> list[list[int]]:
        """(prompt tokens, reply tokens) of every request of a conversation."""
        return self.head["conversations"][conversation]["turns"]

    def prompt(self, conversation: str, salt: int, length: int) -> list[int]:
        c, vocab = self.head["conversations"][conversation], self.head["vocab"]
        t = self.tokens[c["at"] : c["at"] + length]
        shared = min(self.head["shared"][c["class"]], length)
        return [*t[:shared], *((x + salt) % vocab for x in t[shared:])]

    def body(self, conversation: str, salt: int, turn: int) -> dict:
        """The request of one turn: as many tokens as the recorded reply has, whatever the model
        would rather say."""
        length, reply = self.turns(conversation)[turn]
        return {"model": "customer", "prompt": self.prompt(conversation, salt, length),
                "max_tokens": reply, "ignore_eos": True, "temperature": 0}  # fmt: skip


def load(path: str) -> Recorded:
    with open(path, "rb") as f:
        return Recorded(f.read())
