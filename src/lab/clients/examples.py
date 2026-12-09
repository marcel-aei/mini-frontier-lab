"""Gemeinsame Beispielwerkzeuge und Szenarien für Kapitel 01.

Lektionen, Build-Session und Boss-Quest benutzen dieselben Werkzeuge, damit die Zahlen
überall zusammenpassen.
"""

from __future__ import annotations

import ast
import operator

from lab.clients.tools import function_tool

WETTER = {
    "berlin": {"temperatur_c": 17, "himmel": "bewölkt"},
    "münchen": {"temperatur_c": 21, "himmel": "sonnig"},
    "hamburg": {"temperatur_c": 14, "himmel": "Regen"},
    "zürich": {"temperatur_c": 19, "himmel": "heiter"},
}


@function_tool(
    "wetter",
    "Aktuelles Wetter für eine Stadt im DACH-Raum. Gibt Temperatur in Grad Celsius und Himmel zurück.",
    {"stadt": {"type": "string", "description": "Name der Stadt, z. B. Berlin"}},
)
def wetter(stadt: str) -> dict:
    key = stadt.strip().lower()
    if key not in WETTER:
        raise KeyError(f"Keine Daten für {stadt}. Verfügbar: {', '.join(sorted(WETTER))}")
    return {"stadt": stadt, **WETTER[key]}


_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("Nur Zahlen und + - * / ** sind erlaubt")


@function_tool(
    "rechner",
    "Rechnet einen arithmetischen Ausdruck exakt aus, z. B. '21 - 17' oder '2**10'.",
    {"ausdruck": {"type": "string", "description": "Arithmetischer Ausdruck"}},
)
def rechner(ausdruck: str) -> dict:
    """Sicherer Rechner: parst den Ausdruck statt ``eval`` zu benutzen."""
    value = _eval(ast.parse(ausdruck, mode="eval").body)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return {"ausdruck": ausdruck, "ergebnis": value}


TOOLS = [wetter, rechner]

LAB_HANDBUCH = """Du bist der Assistent des Mini Frontier Lab. Du antwortest auf Deutsch, knapp und präzise.

Regeln für Werkzeuge:
1. Nutze das Werkzeug wetter für jede Frage nach Wetter oder Temperatur. Erfinde nie Wetterdaten.
2. Nutze das Werkzeug rechner für jede Rechnung, auch für einfache. Rechne nie im Kopf.
3. Wenn du mehrere unabhängige Werte brauchst, rufe die Werkzeuge parallel in einem Schritt auf.
4. Wenn ein Werkzeug einen Fehler meldet, erkläre den Fehler in einem Satz und rate nicht.
5. Nenne in der Antwort die Zahlen, die du von Werkzeugen bekommen hast, mit Einheit.

Stil:
- Höchstens drei Sätze, außer der Nutzer bittet um mehr.
- Keine Einleitungen wie "Gute Frage". Beginne mit der Antwort.
- Zahlen mit Einheit, Temperaturen in Grad Celsius.
""" + "\n".join(
    f"Hintergrund {i}: Das Lab dokumentiert jede Entscheidung mit Messung, Kosten und Latenz, "
    "damit spätere Kapitel darauf aufbauen können. Kosten werden pro Anfrage in USD ausgewiesen."
    for i in range(1, 31)
)

PROMPTS = {
    "hallo": "Erkläre in einem Satz, was ein Token ist.",
    "tool-loop": "Wie warm ist es gerade in Berlin und in München, und wie groß ist der Unterschied?",
    "tool-error": "Was ist 7 geteilt durch 0?",
}

PROVIDERS = ("anthropic", "openai", "gemini")


def chapter01_client(provider: str, scenario: str, **kwargs):
    """Der Client, mit dem alle Kassetten von Kapitel 01 aufgenommen wurden.

    Anthropic cacht den Systemprompt explizit (Breakpoint), OpenAI und Gemini cachen implizit.
    """
    from lab.clients import make_client

    if provider == "anthropic":
        kwargs.setdefault("cache_system", True)
    return make_client(provider, cassette=f"01/{scenario}-{provider}.json", **kwargs)
