"""Exercise 10.1: does a student copy its teacher's errors, or only its error rate?

Gemini Flash-Lite was wrong on 117 of its 600 teacher cards, 88 of them wrong writes, and its
student makes 209 wrong writes on the 1,000 fresh tickets. They are not spread evenly: 143 of
them sit in the five cases where the teacher wrote wrongly on a fifth of its cards or more, and in
all five the student writes wrongly more often than the teacher did. On an installed unit the
teacher created an RMA on half of its cards, its student on three quarters; on returns that came
too late, 44 against 76 percent. A label is a label, and a pattern that appears in a third of a
case's examples is, for a model that cannot tell why, the pattern of that case. The student of the
verified cards keeps 54 of the 143 in these cases (none for an installed unit or a ticket at the
limit); those that remain, and its wrong writes elsewhere, are the student's own trouble with
comparing numbers, not the teacher's.

    uv run python act-2-a-model-of-our-own/10-post-training-and-rl/solutions/ex01_copied_errors.py
"""

from __future__ import annotations

import collections

from lab.posttrain import cards as C
from lab.posttrain import examples as ex
from lab.posttrain import train as T


def wrong_writes(cards, actions) -> collections.Counter:
    return collections.Counter(
        c.case for c, a in zip(cards, actions, strict=True) if C.outcome(c, a) == "wrong write"
    )


def main() -> None:
    demos = C.demos("gemini")
    teacher = wrong_writes([d.card for d in demos], [d.action for d in demos])
    teacher_n = collections.Counter(d.card.case for d in demos)
    cards = T.eval_cards()
    student = wrong_writes(cards, ex.record("sft-gemini").actions)
    verified = wrong_writes(cards, ex.record("sft-gemini-right").actions)
    student_n = collections.Counter(c.case for c in cards)
    print(f"{'case':14s} {'teacher':>12s} {'student':>12s} {'verified':>9s}")
    for case in sorted(student_n, key=lambda k: -teacher[k] / teacher_n[k]):
        print(f"{case:14s} {teacher[case]:4d}/{teacher_n[case]:<4d} {teacher[case] / teacher_n[case]:4.0%}"
              f" {student[case]:4d}/{student_n[case]:<4d}{student[case] / student_n[case]:4.0%}"
              f" {verified[case]:6d}")  # fmt: skip
    copied = {k for k in teacher if teacher[k] / teacher_n[k] >= 0.2}
    inside = sum(student[k] for k in copied)
    print(f"cases where the teacher wrote wrongly on 20 percent or more: {sorted(copied)}")
    print(f"the student's wrong writes in them: {inside} of {sum(student.values())}")
    assert inside / sum(student.values()) > 0.6  # concentrated where the teacher erred
    amplified = [k for k in copied if student[k] / student_n[k] > teacher[k] / teacher_n[k]]
    print(
        f"cases where the student writes wrongly more often than its teacher: {sorted(amplified)}"
    )
    assert {"too-late", "damage-late"} <= set(amplified)
    assert sum(verified[k] for k in copied) < 0.5 * inside


if __name__ == "__main__":
    main()
