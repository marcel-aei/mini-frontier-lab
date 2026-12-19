"""Interview exercise 11 (without AI): reference solution, for comparing afterwards.

1. A reward model scores the chosen answer 1.5 and the rejected one 0.3. What probability does
   the Bradley-Terry model give the preference, and what is the loss on this pair?
2. DPO with beta 0.1. On one pair, the policy's log-probabilities of chosen and rejected answer
   are -12 and -15, the reference's -10 and -11. What is the margin, the loss, and the derivative
   of the loss with respect to the margin? Did the chosen answer become more likely?
3. A router's predictions on 100 requests fall into three bins: 50 requests predicted 0.1 of
   which 10 passed, 30 predicted 0.5 of which 12 passed, 20 predicted 0.9 of which 19 passed.
   What is the expected calibration error?
4. The API costs 0.004 USD per request and handles 95 of 100 right. A router sends 30 percent of
   the requests to an own model that handles 29 of those 30 right; the API would have handled
   all 30. Below which cost per request does the own model make the whole system cheaper, and
   what does the system's success become?
5. A refusal eval reports that DPO raised the refusal rate on 68 harmful requests from 70 to 96
   percent. What second number do you ask for before you call it an improvement, and why?
"""

from __future__ import annotations

import math


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


# 1. Bradley-Terry: P = sigmoid(r_w - r_l), loss = -log P
p = sigmoid(1.5 - 0.3)
loss = -math.log(p)
print(f"1. P = {p:.3f}, loss {loss:.3f}")
assert round(p, 3) == 0.769 and round(loss, 3) == 0.263

# 2. DPO: margin = (log pi_w - log ref_w) - (log pi_l - log ref_l)
beta = 0.1
margin = (-12 - -10) - (-15 - -11)
dpo = -math.log(sigmoid(beta * margin))
grad = -beta * (1 - sigmoid(beta * margin))  # d loss / d margin
print(
    f"2. margin {margin:+d}, loss {dpo:.3f}, d loss / d margin {grad:.4f}; "
    f"the chosen answer fell by 2 nats against the reference, the rejected one by 4"
)
assert margin == 2 and round(dpo, 3) == 0.598 and round(grad, 4) == -0.0450

# 3. ECE: bin weight times |mean prediction - observed share|
bins = [(50, 0.1, 10), (30, 0.5, 12), (20, 0.9, 19)]
n = sum(m for m, _, _ in bins)
ece = sum(m / n * abs(pred - k / m) for m, pred, k in bins)
print(f"3. ECE = {ece:.3f}")
assert round(ece, 3) == 0.090

# 4. break-even: the own model replaces the API on 30 requests that cost 30 * 0.004 at the API
api_usd, share_own = 0.004, 0.30
break_even = api_usd  # per request, on exactly the requests it gets
success = (95 - 1) / 100  # the 30 requests lose the one the own model gets wrong
print(f"4. own model below {break_even} USD per request; success {success:.0%} instead of 95%")
assert success == 0.94

# 5. the over-refusal rate on the benign twins: refusing everything also raises refusal to 100
print("5. the over-refusal rate on legitimate twins of the same requests, with its interval")
