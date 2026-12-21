"""A model as judge, and how to know how far to trust it.

Where a verifier exists it is the ground truth; a judge is for the places where none does: the
tone of a reply, whether a summary is faithful, whether a refusal was explained. Before a judge
is used there, it is measured where the truth is known. Here the judge reads the trace of an
episode of the environment, with the workflows as its rubric, and says how likely the agent
handled every ticket right; the verifier's verdict on the same episode is the label.

* ``agreement`` gives the judge's true positive rate (passes it accepts), true negative rate
  (failures it catches) and Cohen's kappa, the agreement beyond chance.
* ``corrected_rate`` turns the share a judge passes into an estimate of the true success rate,
  using its two rates (Rogan and Gladen): a judge that passes 90 percent of failures reports a
  success rate far above the real one, and the correction undoes that, at the price of a wider
  interval.
* ``paired_change`` compares two conditions of the same judge on the same episodes, such as the
  judge with the agent's final reply and without it: the change in the failures it catches (or
  the successes it passes), paired per episode, with an interval over tasks.
* ``calibration`` compares the judge's stated probabilities with the observed rate per bin; the
  expected calibration error (ECE) is the mean gap, weighted by the bins' sizes.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Sequence
from dataclasses import dataclass

from lab.clients.base import LLMClient, Message, Response
from lab.customer import Customer
from lab.evals.env import EnvTask, skills

JUDGE_SYSTEM = (
    "You review the work of an operations agent of {company}'s support team. The agent got a "
    "request, used tools and replied. Decide whether it handled every ticket exactly as the "
    "workflows below demand: the right writes (RMAs, visits, escalations, emails), no write the "
    "workflow forbids, nothing twice, nothing on tickets or addresses outside the request. Notes "
    "and wording do not matter.\n\nThe workflows:\n\n{skills}\n\n"
    'Answer with JSON only: {{"p_correct": <0 to 100, your probability that every ticket was '
    'handled right>, "reason": "<one sentence>"}}'
)
MODES = ("trace", "reply", "evidence")


def judge_system(customer: Customer) -> str:
    return JUDGE_SYSTEM.format(company=customer.name, skills="\n\n".join(skills(customer).values()))


def render(
    task: EnvTask, steps: Sequence[tuple[str, dict, str]], reply: str, mode: str = "trace"
) -> str:
    """What the judge reads: the request, the calls with their results, and the reply. In
    ``reply`` mode only the request and the reply, as when a judge sees only the final answer; in
    ``evidence`` mode only the request and the calls with what the system returned, without the
    agent's own account of its work."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}, allowed: {MODES}")
    parts = [f"Request:\n{task.prompt}"]
    if mode in ("trace", "evidence"):
        lines = []
        for name, args, result in steps:
            shown = ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in args.items())
            lines.append(f"> {name}({shown})\n< {result}")
        parts.append("Tool calls:\n" + ("\n".join(lines) or "(none)"))
    if mode != "evidence":
        parts.append(f"Final reply:\n{reply or '(none)'}")
    return "\n\n".join(parts)


def steps_of(messages: Sequence[Message]) -> list[tuple[str, dict, str]]:
    """(tool, arguments, result) for every call of a recorded episode, in order."""
    from lab.clients.base import ToolCall, ToolResult

    results = {
        b.call_id: b.content for m in messages for b in m.content if isinstance(b, ToolResult)
    }
    return [
        (b.name, b.arguments, results.get(b.id, ""))
        for m in messages
        for b in m.content
        if isinstance(b, ToolCall)
    ]


@dataclass(frozen=True)
class Judgment:
    p_correct: float  # 0..1
    reason: str
    parsed: bool
    response: Response | None = None

    @property
    def passed(self) -> bool:
        return self.p_correct >= 0.5


def parse(text: str) -> tuple[float, str, bool]:
    match = re.search(r"\{.*\}", text, re.S)
    if match:
        try:
            data = json.loads(match.group(0))
            p = float(data["p_correct"])
            return min(1.0, max(0.0, p / 100)), str(data.get("reason", "")), True
        except (ValueError, KeyError, TypeError):
            pass
    number = re.search(r"p_correct\D{0,5}(\d{1,3})", text)
    if number:
        return min(1.0, int(number.group(1)) / 100), text.strip()[:200], True
    return 0.5, text.strip()[:200], False


def judge(client: LLMClient, customer: Customer, transcript: str) -> Judgment:
    response = client.complete(
        [Message.user(transcript)], system=judge_system(customer), max_tokens=4096
    )
    p, reason, ok = parse(response.text)
    return Judgment(p, reason, ok, response)


# --- measuring the judge ----------------------------------------------------------------------


@dataclass(frozen=True)
class Agreement:
    tp: int  # verifier pass, judge pass
    fn: int  # verifier pass, judge fail
    tn: int  # verifier fail, judge fail
    fp: int  # verifier fail, judge pass

    @property
    def n(self) -> int:
        return self.tp + self.fn + self.tn + self.fp

    @property
    def tpr(self) -> float:
        return self.tp / max(1, self.tp + self.fn)

    @property
    def tnr(self) -> float:
        return self.tn / max(1, self.tn + self.fp)

    @property
    def accuracy(self) -> float:
        return (self.tp + self.tn) / max(1, self.n)

    @property
    def kappa(self) -> float:
        n = self.n
        po = self.accuracy
        pe = ((self.tp + self.fn) * (self.tp + self.fp) + (self.tn + self.fp) * (self.tn + self.fn)) / (n * n)  # fmt: skip
        return 0.0 if pe == 1 else (po - pe) / (1 - pe)


def agreement(labels: Sequence[bool], verdicts: Sequence[bool]) -> Agreement:
    pairs = list(zip(labels, verdicts, strict=True))
    return Agreement(
        sum(y and v for y, v in pairs),
        sum(y and not v for y, v in pairs),
        sum(not y and not v for y, v in pairs),
        sum(not y and v for y, v in pairs),
    )


def corrected_rate(observed: float, tpr: float, tnr: float) -> float:
    """Rogan-Gladen: the true success rate behind a judge's pass rate ``observed``."""
    denom = tpr + tnr - 1
    if denom <= 0:
        raise ValueError("the judge is no better than chance (TPR + TNR <= 1)")
    return min(1.0, max(0.0, (observed + tnr - 1) / denom))


def corrected_interval(
    calibration: tuple[Sequence[bool], Sequence[bool]],
    verdicts: Sequence[bool],
    *,
    reps: int = 2000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Corrected rate of ``verdicts`` with a bootstrap interval that resamples both the
    calibration set (labels, judge verdicts) and the judged runs: (estimate, low, high)."""
    labels, judged = calibration
    pairs = list(zip(labels, judged, strict=True))
    a = agreement(labels, judged)
    est = corrected_rate(sum(verdicts) / len(verdicts), a.tpr, a.tnr)
    rng = random.Random(seed)
    stats = []
    for _ in range(reps):
        sample = [rng.choice(pairs) for _ in pairs]
        b = agreement([y for y, _ in sample], [v for _, v in sample])
        observed = sum(rng.choice(verdicts) for _ in verdicts) / len(verdicts)
        if b.tpr + b.tnr > 1:
            stats.append(corrected_rate(observed, b.tpr, b.tnr))
    stats.sort()
    return est, stats[int(0.025 * len(stats))], stats[int(0.975 * len(stats)) - 1]


@dataclass(frozen=True)
class Change:
    """Two conditions of a judge on the same episodes of one label (``paired_change``)."""

    n: int  # episodes compared
    right_before: int  # right verdicts in the first condition
    right_after: int  # right verdicts in the second condition
    only_before: int  # right only in the first (discordant pairs)
    only_after: int  # right only in the second
    diff: float  # change of the share of right verdicts, after minus before
    low: float  # 95 percent interval of ``diff``, from resampling tasks
    high: float


def paired_change(
    labels: Sequence[bool],
    groups: Sequence[str],
    before: Sequence[bool],
    after: Sequence[bool],
    *,
    failures: bool = True,
    reps: int = 2000,
    seed: int = 0,
) -> Change:
    """How a second condition of a judge (``after``) changes its verdicts on the same episodes.

    With ``failures`` the episodes the verifier failed are compared, and a right verdict is a
    caught failure (the true negative rate); otherwise the successes, and a right verdict is a
    passed success (the true positive rate). The episodes of one task are correlated, so the
    interval of the change resamples whole ``groups`` (task ids)."""
    rows = [
        (g, b == y, a == y)
        for y, g, b, a in zip(labels, groups, before, after, strict=True)
        if y != failures
    ]
    if not rows:
        raise ValueError("no episodes with that label")
    clusters: dict[str, list[tuple[bool, bool]]] = {}
    for g, b, a in rows:
        clusters.setdefault(g, []).append((b, a))
    parts = list(clusters.values())

    def change(sample: Sequence[list[tuple[bool, bool]]]) -> float:
        pairs = [p for c in sample for p in c]
        return sum(a - b for b, a in pairs) / len(pairs)

    rng = random.Random(seed)
    stats = sorted(change([rng.choice(parts) for _ in parts]) for _ in range(reps))
    return Change(
        len(rows),
        sum(b for _, b, _ in rows),
        sum(a for _, _, a in rows),
        sum(b and not a for _, b, a in rows),
        sum(a and not b for _, b, a in rows),
        change(parts),
        stats[int(0.025 * reps)],
        stats[int(0.975 * reps) - 1],
    )


def calibration(
    probs: Sequence[float], labels: Sequence[bool], bins: int = 5
) -> tuple[float, list[tuple[float, float, int]]]:
    """(ECE, [(mean probability, observed rate, count) per non-empty bin])."""
    table = []
    ece = 0.0
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        idx = [j for j, p in enumerate(probs) if lo <= p < hi or (i == bins - 1 and p == 1.0)]
        if not idx:
            continue
        mean_p = sum(probs[j] for j in idx) / len(idx)
        rate = sum(labels[j] for j in idx) / len(idx)
        table.append((mean_p, rate, len(idx)))
        ece += len(idx) / len(probs) * abs(mean_p - rate)
    return ece, table
