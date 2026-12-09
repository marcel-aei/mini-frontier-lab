"""Solution to exercise 02.7: memory across two chats, and deleting a memory.

Chat 1 tells the app two facts. At the end of the chat ``MemoryNotes.flush`` extracts them
into a store, which is saved to a file. Chat 2 is a new conversation that loads the store: the
facts are in its system prompt. Then the user deletes one memory, and chat 3 no longer sees it.
A scripted model stands in for the API, so the run is free and deterministic.

    uv run python act-1-rented-intelligence/02-the-chat-app/solutions/ex07_memory_across_chats.py
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from lab.chat import ChatApp, MemoryNotes, MemoryStore
from lab.clients import ScriptedLLM

EXTRACTED = json.dumps(
    {"memories": [{"key": "city", "value": "Graz"}, {"key": "cat_name", "value": "Pixel"}]}
)


def main() -> None:
    path = Path(tempfile.mkdtemp()) / "memory.json"

    llm = ScriptedLLM(["Nice to meet you.", "Hello Pixel.", EXTRACTED])
    chat1 = ChatApp(llm, strategy=MemoryNotes(llm, budget=4000))
    chat1.send("I live in Graz.")
    chat1.send("My cat is called Pixel.")
    store = chat1.strategy.flush(chat1.tree.messages())
    store.save(path)
    print(f"Chat 1 saved {len(store.items)} memories: {store.items}")

    llm2 = ScriptedLLM(["You live in Graz."])
    chat2 = ChatApp(llm2, strategy=MemoryNotes(llm2, budget=4000, store=MemoryStore.load(path)))
    chat2.send("Where do I live?")
    system = llm2.requests[0]["system"]
    print(f"Chat 2 system prompt ends with:\n{system.splitlines()[-2]}\n{system.splitlines()[-1]}")
    assert "- city: Graz" in system and len(llm2.requests[0]["messages"]) == 1

    store = MemoryStore.load(path)
    del store.items["city"]
    store.save(path)
    llm3 = ScriptedLLM(["I do not know where you live."])
    chat3 = ChatApp(llm3, strategy=MemoryNotes(llm3, budget=4000, store=MemoryStore.load(path)))
    chat3.send("Where do I live?")
    assert "Graz" not in llm3.requests[0]["system"]
    print("After deleting 'city', chat 3 no longer sees it.")


if __name__ == "__main__":
    main()
