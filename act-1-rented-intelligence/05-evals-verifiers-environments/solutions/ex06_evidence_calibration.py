"""Exercise 05.6: does a judge lose anything when it reads only the evidence?

Lesson 05.6 compares each judge's verdicts with and without the agent's final reply. A verdict is
a threshold on a stated probability, so the question extends to the probabilities: are they as
calibrated without the reply? Per judge, kappa against the verifier and the expected calibration
error (ECE), with the reply and on the tool results alone. Both change by 0.05 or less:
the reply carries nothing the tool results do not show on these episodes, and a judge that reads
only the evidence is as useful as one that reads the claim too, without the channel through which
a claim could sway it.

    uv run python act-1-rented-intelligence/05-evals-verifiers-environments/solutions/ex06_evidence_calibration.py
"""

from __future__ import annotations

from lab.evals import examples as ex
from lab.evals.judge import agreement, calibration


def main() -> None:
    labels = [r.passed for _, r in ex.judged_runs()]
    for j in ex.PROVIDERS:
        row = []
        for name, judgments in (
            ("with the reply", ex.judgments(j)),
            ("evidence only", ex.evidence_judgments(j)),
        ):
            kappa = agreement(labels, [x.passed for x in judgments]).kappa
            ece, _ = calibration([x.p_correct for x in judgments], labels)
            row.append((kappa, ece))
            print(f"{j:<10}{name:<15} kappa {kappa:.2f}  ECE {ece:.2f}")
        (k1, e1), (k2, e2) = row
        assert abs(k1 - k2) < 0.1 and abs(e1 - e2) < 0.1


if __name__ == "__main__":
    main()
