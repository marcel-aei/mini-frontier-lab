"""Constrained Decoding im Kleinen: ein Spielzeug-LM und eine Grammatik als Maske.

Bei jedem Schritt erlaubt die Grammatik nur eine Teilmenge ``A(s)`` des Vokabulars. Wir setzen
die Logits aller anderen Tokens auf minus unendlich und normieren neu:

.. math::

    \\tilde p(x \\mid s) = \\frac{p(x)\\,\\mathbb 1[x \\in A(s)]}{\\sum_{x' \\in A(s)} p(x')}

Damit ist jede Ausgabe gültig. Der Preis: die Maske verschiebt Wahrscheinlichkeitsmasse. Will das
Modell etwas sagen, das das Schema nicht erlaubt, landet seine Meinung bei einem erlaubten Wert.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EOS = "<eos>"

# Kleines Vokabular: JSON-Bausteine, Werte und etwas Geplauder, das Modelle gern voranstellen.
VOCAB: list[str] = [
    "{",
    "}",
    '"stimmung"',
    '"score"',
    ":",
    ",",
    '"pos"',
    '"neg"',
    '"gemischt"',
    *[str(d) for d in range(10)],
    "Klar,",
    " hier",
    " ist",
    " das",
    " JSON:",
    "```",
    EOS,
]
TOKEN_ID = {t: i for i, t in enumerate(VOCAB)}

# Grammatik für {"stimmung": "pos"|"neg", "score": 0-9} als Folge erlaubter Mengen.
GRAMMAR: list[set[str]] = [
    {"{"},
    {'"stimmung"'},
    {":"},
    {'"pos"', '"neg"'},
    {","},
    {'"score"'},
    {":"},
    {str(d) for d in range(10)},
    {"}"},
    {EOS},
]

SCHEMA = {
    "type": "object",
    "properties": {
        "stimmung": {"type": "string", "enum": ["pos", "neg"]},
        "score": {"type": "integer", "minimum": 0, "maximum": 9},
    },
    "required": ["stimmung", "score"],
    "additionalProperties": False,
}


def allowed_mask(state: int) -> np.ndarray:
    mask = np.zeros(len(VOCAB), dtype=bool)
    if state < len(GRAMMAR):
        for tok in GRAMMAR[state]:
            mask[TOKEN_ID[tok]] = True
    return mask


@dataclass
class ToyLM:
    """Ein Spielzeug-Sprachmodell, das JSON *meistens* kann.

    Die Logits hängen vom bisherigen Text ab, wie bei einem echten Modell:

    * Vor der ersten Klammer plaudert es gern ('Klar, hier ist das JSON:'), Stärke ``chattiness``.
    * Danach kennt es die Struktur und bevorzugt den nächsten Grammatikschritt, Stärke ``json_skill``.
    * Bei der Stimmung hat es eine eigene Meinung: Es hält den Text für 'gemischt', ein Wert,
      den das Schema nicht erlaubt.
    * Dazu kommt Rauschen, damit es Fehler macht.
    """

    seed: int = 0
    chattiness: float = 2.0
    json_skill: float = 6.0
    noise: float = 1.0
    opinion: dict[str, float] = field(
        default_factory=lambda: {'"gemischt"': 0.5, '"pos"': 0.4, '"neg"': 0.0}
    )

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        n = len(VOCAB)
        self.W = rng.normal(0.0, self.noise, size=(n + 1, n))  # Zeile n = Anfang

    def logits(self, history: list[int]) -> np.ndarray:
        prev = history[-1] if history else len(VOCAB)
        z = self.W[prev].copy()
        brace = TOKEN_ID["{"]
        if brace not in history:
            for t in ("Klar,", " hier", " ist", " das", " JSON:", "```"):
                z[TOKEN_ID[t]] += self.chattiness
            z[brace] += self.json_skill
            return z
        step = len(history) - history.index(brace)
        if step < len(GRAMMAR):
            for t in GRAMMAR[step]:
                z[TOKEN_ID[t]] += self.json_skill
        if step == 3:  # Wert der Stimmung: hier hat das Modell eine Meinung
            for t, bonus in self.opinion.items():
                z[TOKEN_ID[t]] += bonus + (0 if t in GRAMMAR[3] else self.json_skill)
        return z


def softmax(z: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = z / max(temperature, 1e-6)
    z = z - z[np.isfinite(z)].max()
    e = np.exp(z)
    return e / e.sum()


def generate(
    lm: ToyLM,
    rng: np.random.Generator,
    *,
    constrained: bool,
    temperature: float = 1.0,
    max_len: int = 16,
) -> list[str]:
    history: list[int] = []
    for state in range(max_len):
        z = lm.logits(history)
        if constrained:
            z[~allowed_mask(state)] = -np.inf
        tok = int(rng.choice(len(VOCAB), p=softmax(z, temperature)))
        if VOCAB[tok] == EOS:
            break
        history.append(tok)
    return [VOCAB[t] for t in history]


def detokenize(tokens: list[str]) -> str:
    return "".join(tokens)


def is_valid(tokens: list[str]) -> bool:
    from lab.clients.structured import parse_json

    value, errors = parse_json(detokenize(tokens), SCHEMA)
    return value is not None and not errors
