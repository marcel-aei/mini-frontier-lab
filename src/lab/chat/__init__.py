"""The chat app of chapter 02: tree, layout, context strategies, memory, streams.

>>> from lab.chat import ChatApp, Compaction
"""

from lab.chat.app import INSTRUCTIONS, ChatApp
from lab.chat.context import (
    STRATEGIES,
    Compaction,
    Context,
    ContextStrategy,
    FullHistory,
    MemoryNotes,
    Window,
    make_strategy,
)
from lab.chat.conversations import Conversation, Fact, make_conversation, make_conversations
from lab.chat.layout import AnthropicChatClient, PromptLayout, simulate_cache
from lab.chat.memory import MemoryStore
from lab.chat.resume import StreamLog
from lab.chat.tree import ConversationTree

__all__ = [
    "INSTRUCTIONS",
    "STRATEGIES",
    "AnthropicChatClient",
    "ChatApp",
    "Compaction",
    "Context",
    "ContextStrategy",
    "Conversation",
    "ConversationTree",
    "Fact",
    "FullHistory",
    "MemoryNotes",
    "MemoryStore",
    "PromptLayout",
    "StreamLog",
    "Window",
    "make_conversation",
    "make_conversations",
    "make_strategy",
    "simulate_cache",
]
