"""Solution to exercise 02.2: copy a branch into a new chat, and what the tree saves.

Part 1: "Branch in new chat" copies the path from the root to one node into a new tree. The
original tree must stay unchanged, and the new tree must hold exactly that path.

Part 2: a conversation of 20 turns in which the user edits the message at turn 10 five times,
and every edit gets 10 more turns. A tree stores the shared trunk once; an app that copies the
whole conversation on every edit stores the trunk once per branch.

    uv run python act-1-rented-intelligence/02-the-chat-app/solutions/ex02_branch_to_new_chat.py
"""

from __future__ import annotations

from lab.chat import ConversationTree
from lab.clients import Message


def branch_to_new_chat(tree: ConversationTree, node_id: str) -> ConversationTree:
    new = ConversationTree()
    for node in tree.path(node_id):
        new.append(node.message, **node.meta)
    return new


def build(turns: int, edits: int, edit_at: int, tail: int) -> ConversationTree:
    tree = ConversationTree()
    for t in range(turns):
        tree.append(Message.user(f"Question {t}: " + "words " * 20))
        tree.append(Message.assistant(f"Answer {t}: " + "tokens " * 40))
    target = tree.path()[2 * edit_at].id
    for e in range(edits):
        tree.edit(target, Message.user(f"Question {edit_at}, version {e + 2}: " + "words " * 20))
        tree.append(Message.assistant("New answer: " + "tokens " * 40))
        for t in range(tail):
            tree.append(Message.user(f"Follow-up {t}: " + "words " * 20))
            tree.append(Message.assistant("Answer: " + "tokens " * 40))
    return tree


def main() -> None:
    tree = build(turns=20, edits=5, edit_at=10, tail=10)
    before = tree.to_json()
    leaf = tree.leaves()[0]  # the original branch
    copy = branch_to_new_chat(tree, leaf)
    assert tree.to_json() == before, "the original tree changed"
    assert copy.messages() == tree.messages(leaf)
    print(f"Copied branch: {len(copy.messages())} messages, original tree unchanged.")

    stored = tree.stored_tokens()
    copies = sum(tree.path_tokens(leaf) for leaf in tree.leaves())
    print(f"Branches: {len(tree.leaves())}")
    print(f"Tree stores       {stored:>7,} tokens")
    print(f"Copy per edit     {copies:>7,} tokens  ({copies / stored:.1f}x)")
    assert len(tree.leaves()) == 6 and copies > 1.5 * stored


if __name__ == "__main__":
    main()
