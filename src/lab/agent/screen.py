"""Computer use: the same return workflow through a web application that has no API.

The customer's returns run through an old portal. There is no API for it, only screens. An agent
that operates it sees a screen and acts on it: it clicks an element or types into one, and gets
the next screen. That is the interface of every computer-use agent, whatever the product: an
observation of the screen and a small set of input actions.

Here the observation is the screen's accessibility tree as text, with a number for every element
that can be used, as browser agents often read web pages. Products that work from screenshots
send an image and act on pixel coordinates instead; the loop and its costs are the same, the
observation is larger and the actions are less precise. Every action is a model step, and every
step resends the whole history, so the cost of a task grows with the number of screens.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from lab.agent.backend import Backend, BackendError
from lab.clients.tools import FunctionTool, function_tool

SCREEN_SYSTEM = (
    "You are the operations agent of the support team of {company}. {now} Returns are handled "
    "in the returns portal, a web application without an API. You operate it like a person: "
    "every action returns the screen as text, and the elements you can use are numbered. Your "
    "actions change the company's real systems: act only as the workflows allow, and never do "
    "the same thing twice. Before you act on a workflow, load its skill. Skills:\n{index}\n"
    "When the ticket is handled, reply with one sentence that says what you did."
)


@dataclass
class Element:
    role: str  # button | link | textbox
    label: str
    value: str = ""


@dataclass
class Portal:
    backend: Backend
    screen: str = "search"
    ticket: str = ""
    message: str = ""
    elements: list[Element] = field(default_factory=list)
    actions: int = 0

    def __post_init__(self) -> None:
        raise NotImplementedError

    def _elements(self) -> list[Element]:
        raise NotImplementedError

    def _go(self, screen: str) -> None:
        raise NotImplementedError

    def render(self) -> str:
        raise NotImplementedError

    def _element(self, number: int) -> Element:
        raise NotImplementedError

    def type_text(self, number: int, text: str) -> str:
        raise NotImplementedError

    def click(self, number: int) -> str:
        raise NotImplementedError

    def tools(self) -> list[FunctionTool]:
        raise NotImplementedError
