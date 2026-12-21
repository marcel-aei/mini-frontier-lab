"""The decision model of chapter 11: one calibrated probability, used in two places.

* As a **router**, before any work: will the lab's own model get this request right? If the
  probability is high enough, the request goes to the own model, otherwise to the frontier API.
* As a **judge**, after the work: did the agent handle every ticket right? The probability sorts
  each result into one of three bands: accept it, have it revised, or escalate it to a person.

Both are the same object, a logistic regression on typed features (``lab.decision.model``),
trained with log loss on the verifier's labels from chapter 05's environment. It generates no
text and reads no final reply. Its probabilities are only useful if they mean what they say, so
every measurement reports the expected calibration error with an interval over tasks
(``lab.decision.calibration``), next to the LLM judge of chapter 05 on the same episodes.

| Module | What it holds |
|---|---|
| ``calibration`` | ECE with a task-level interval, reliability table, log loss, Brier score, AUC |
| ``model`` | ``DecisionModel`` (L2 logistic regression) and cross-fitting by task |
| ``features`` | what the router may see before the work, what the judge sees after it |
| ``bands`` | the three bands, how their thresholds are chosen, what a pipeline with them yields |
| ``router`` | routing curves: success and API share for every threshold |
| ``examples`` | chapter 11's measurements on chapter 05's recorded episodes |
"""
