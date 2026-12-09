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
        self._go(self.screen)

    def _elements(self) -> list[Element]:
        if self.screen == "search":
            return [Element("textbox", "Ticket number"), Element("button", "Open")]
        if self.screen == "ticket":
            return [
                Element("link", "Product details"),
                Element("button", "Start return"),
                Element("textbox", "Note"),
                Element("button", "Save note"),
                Element("button", "Back to search"),
            ]
        if self.screen == "product":
            return [Element("button", "Back to ticket")]
        if self.screen == "return":
            return [Element("textbox", "Reason"), Element("button", "Submit return"),
                    Element("button", "Cancel")]  # fmt: skip
        return [Element("button", "Back to ticket")]  # confirmation

    def _go(self, screen: str) -> None:
        self.screen = screen
        self.elements = self._elements()

    def render(self) -> str:
        lines = ["Returns portal"]
        if self.message:
            lines.append(f"Message: {self.message}")
        if self.screen == "search":
            lines.append("Find a ticket")
        elif self.screen in ("ticket", "return", "confirmation"):
            a = self.backend.account(self.ticket)
            lines += [
                f"Ticket {a.ticket} · status open",
                f"Customer: {a.name} · Serial: {a.serial} · Product: {a.sku}",
                f"Delivered on: {a.delivered:%d.%m.%Y} · Installed: {'yes' if a.installed else 'no'}",
            ]
            if self.screen == "return":
                lines.append("New return authorization")
        elif self.screen == "product":
            p = self.backend.product(self.backend.account(self.ticket).sku)
            lines += [
                f"Product {p.sku} · {p.name}",
                f"Warranty: {p.warranty_years} years · Return window: {p.return_days} days "
                "from delivery, unused units only",
            ]
        for i, e in enumerate(self.elements, 1):
            value = f' value="{e.value}"' if e.role == "textbox" else ""
            lines.append(f"[{i}] {e.role} {e.label}{value}")
        return "\n".join(lines)

    def _element(self, number: int) -> Element:
        if not 1 <= number <= len(self.elements):
            raise ValueError(f"there is no element {number} on this screen")
        return self.elements[number - 1]

    def type_text(self, number: int, text: str) -> str:
        self.actions += 1
        element = self._element(number)
        if element.role != "textbox":
            raise ValueError(f"element {number} is a {element.role}, not a textbox")
        element.value = text
        self.message = ""
        return self.render()

    def click(self, number: int) -> str:
        self.actions += 1
        element = self._element(number)
        self.message = ""
        label = element.label
        if label == "Open":
            ticket = self.elements[0].value.strip()
            try:
                self.backend.account(ticket)
            except BackendError:
                self.message = f"No ticket {ticket or '(empty)'} found."
                return self.render()
            self.ticket = ticket
            self._go("ticket")
        elif label == "Product details":
            self._go("product")
        elif label == "Start return":
            self._go("return")
        elif label == "Save note":
            text = self.elements[2].value.strip()
            if not text:
                self.message = "The note is empty."
            else:
                self.backend.add_note(self.ticket, text)
                self.elements[2].value = ""
                self.message = "Note saved."
        elif label == "Submit return":
            number_ = self.backend.create_rma(self.ticket, self.elements[0].value)
            self._go("confirmation")
            self.message = f"Return authorization {number_} created."
        elif label in ("Back to ticket", "Cancel"):
            self._go("ticket")
        elif label == "Back to search":
            self.ticket = ""
            self._go("search")
        else:
            raise ValueError(f"element {number} cannot be clicked")
        return self.render()

    def tools(self) -> list[FunctionTool]:
        @function_tool("read_screen", "Show the current screen of the returns portal.", {})
        def read_screen() -> str:
            return self.render()

        @function_tool(
            "click",
            "Click a numbered button or link on the current screen. Returns the next screen.",
            {"element": {"type": "integer"}},
        )
        def click(element: int) -> str:
            return self.click(int(element))

        @function_tool(
            "type_text",
            "Type text into a numbered textbox on the current screen, replacing its value. "
            "Returns the screen.",
            {"element": {"type": "integer"}, "text": {"type": "string"}},
        )
        def type_text(element: int, text: str) -> str:
            return self.type_text(int(element), text)

        return [read_screen, click, type_text]
