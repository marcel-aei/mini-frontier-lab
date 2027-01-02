# Chapter 16 · The Lab Improves Itself

**Act III · Scale and Operate** · in progress

## The customer's problem

The installers' batches run every night on the customer's own model, and every morning people finish three of four by hand. The model stands still while the work changes, and every improvement so far was found by somebody who read results, had an idea and measured again. The customer asks whether the system can get better without the lab, and how anybody would know that it did.

## The problem

A program that improves a system tries many things, and the best of many results looks good even if nothing improved. It can also find ways to raise the number that do not help the customer. So the chapter starts with what counts as an improvement, before anything is improved: where the batches fail, how large a test has to be, and what the number of attempts does to the result.

## Lessons

### What counts as an improvement

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 16.1 | [Where the Batches Fail](lessons/01-where-the-batches-fail.ipynb) | Are the tickets too hard, or too many? | Both: among ten tickets each is handled right in 67 percent of all cases instead of 86 among three, and a batch needs all of them |
| 16.2 | [A Test Nobody Has Tuned On](lessons/02-a-test-nobody-has-tuned-on.ipynb) | How many batches does a test need? | 1,536 runs of 48 batches leave 9 points open in each direction, 400 batches with 8 trials 3.3 (calculation); the 400 are sealed |
| 16.3 | [The Best of Twenty Looks Better Than It Is](lessons/03-the-best-of-twenty-looks-better-than-it-is.ipynb) | How much improvement does trying alone produce? | Seven points for the best of twenty runs of the same model, and none when the winner runs again |

### The system around the model

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 16.4 | [One Ticket at a Time](lessons/04-one-ticket-at-a-time.ipynb) | Does it help to take a batch apart, without any training? | Yes, 62 instead of 23 percent of the batches are solved, and 75 once the ticket history shows which returns were already issued |

### A program that writes instructions

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 16.5 | [Search or Reflect](lessons/05-search-or-reflect.ipynb) | Does a large model find better instructions if it reads the failures? | On the 50 batches of the search yes, in all three searches; on new batches none of the three winners is measurably better |
| 16.6 | [Skills Written from Failures](lessons/06-skills-written-from-failures.ipynb) | Which rules written from failures can you keep? | One of six helps by itself (6 points), one costs 13, and all six together bring nothing measurable |

## Exercises and solutions

| No. | Exercise | Solution |
|---|---|---|
| 16.1 | Which workflow suffers most when a batch grows | [`ex01_what_a_long_batch_breaks.py`](solutions/ex01_what_a_long_batch_breaks.py) |
| 16.2 | More batches or more trials for a fixed amount of money | [`ex02_tasks_or_trials.py`](solutions/ex02_tasks_or_trials.py) |
| 16.3 | Choose on one half of the batches, look at the other half | [`ex03_the_other_half.py`](solutions/ex03_the_other_half.py) |
| 16.4 | What a solved batch costs in tokens | [`ex04_tokens_per_solved_batch.py`](solutions/ex04_tokens_per_solved_batch.py) |
| 16.5 | What a rule repairs and what it breaks | [`ex05_what_a_rule_breaks.py`](solutions/ex05_what_a_rule_breaks.py) |
| 16.6 | Six skills at the gate, and whether their order matters | [`ex06_skills_at_the_gate.py`](solutions/ex06_skills_at_the_gate.py) |

```bash
make exercises CHAPTER=16
```
