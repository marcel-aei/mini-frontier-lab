from lab.clients import Message, Text, Thinking
from lab.clients.templates import CHATML_SPECIAL, render_chatml, render_llama3, split_special

CONVO = [
    Message.user("Hallo"),
    Message("assistant", (Thinking("erst grüßen"), Text("Hi!"))),
    Message.user("Wie geht's?"),
    Message("assistant", (Thinking("freundlich bleiben"), Text("Gut."))),
]


def test_chatml_ends_with_generation_prompt():
    out = render_chatml(CONVO[:1], system="Sei nett.")
    assert out.startswith("<|im_start|>system\nSei nett.<|im_end|>")
    assert out.endswith("<|im_start|>assistant\n")


def test_old_thinking_is_dropped_by_default():
    out = render_chatml(CONVO, add_generation_prompt=False)
    assert "erst grüßen" not in out
    assert "freundlich bleiben" in out
    assert "erst grüßen" in render_chatml(CONVO, keep_thinking="all")


def test_llama3_format():
    out = render_llama3(CONVO[:1])
    assert out.startswith("<|begin_of_text|><|start_header_id|>user<|end_header_id|>")


def test_split_special_roundtrip():
    out = render_chatml(CONVO)
    pieces = split_special(out, CHATML_SPECIAL)
    assert "".join(p for p, _ in pieces) == out
    assert sum(is_special for _, is_special in pieces) >= 8
