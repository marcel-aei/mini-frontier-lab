# Design Doc 15 · A Platform for a Customer Whose GPU Mostly Waits

**Chapter:** [15 Platform on Kubernetes](../act-3-scale-and-operate/15-platform-on-kubernetes/) · **As of:** 2027-01-01 · **Customer:** its batches may only run on systems it controls, its chat and its tickets need an answer in seconds, and its load fills a card for minutes a day; which platform serves all three inside the EU, survives an outage and an update, and what does it cost per day and per department?

Written as an engineering design doc for the customer: requirements first, numbers before boxes, and a decision that a measurement can prove wrong. Every measured share carries its n and a 95 percent interval; every number that is a calculation says so. The measurements come from rented Kubernetes clusters at Nebius in `eu-north1` with L40S cards, on hosts with an Intel or an AMD processor, whichever was free. The engine is chapter 14's vLLM 0.35.0 with the customer's model (chapter 10's Qwen3.5-2B after GRPO). Traffic is chapter 13's synthetic day; "x32" means 32 times the customer's load.

## 1. Problem and requirements

- **Functional:** answer the installer batches by the next morning, the chat and the tickets within chapter 13's objectives (chat: first token within 1 s and 50 ms per token; tickets: 10 s of model time; each for 99 percent); replace the model during working hours; say what each department costs.
- **Non-functional:** no machine and no request of a batch outside the EU or at an API, in any state of the platform; no GPU that runs because somebody forgot it; an outage of the API or of a replica that the staff do not notice as a missing answer; alarms that wake somebody only for a loss that matters; no text of a customer in a log.
- **Out of scope:** a better model (chapter 16); several regions; a contract with committed capacity.

## 2. Back of the envelope

| Quantity | Assumption | Calculation | Result |
|---|---|---|---|
| A card all day | list price of an L40S with an Intel host, chapter 13's day | `lab.ops.costs.always` and the small nodes, per reply token | 26.24 USD per million reply tokens (calculation) |
| A card on demand | a start of 658 s, an empty node for 664 s | lesson 15.1 | never off between the first and the last request: 10.13 h, 18.43 USD a day (calculation) |
| One night | the same two times and chapter 14's 0.19 h of work | lesson 15.1 | 0.56 h, 1.02 USD; measured later 0.94 |
| The nodes around the GPU | two small nodes, day and night | `costs.small_nodes` | 6.34 USD a day, more than six nights of GPU (calculation) |
| Errors allowed | 99 percent, about 19,000 requests in four weeks | lesson 15.11 | 190 misses |
| A canary | INT4 against bf16, 80 percent power, 5 percent false alarms | lesson 15.12 | 132 tickets per version by the stops, 9,817 by the solved tickets |

## 3. Options

| Option | How it works | Measured or calculated here | Risk |
|---|---|---|---|
| Everything on an own card, all day | one replica, always on | 26.24 USD per million reply tokens today, 0.82 at x32 (calculation) | one card is one point of failure |
| Everything on demand | the first request orders the card | 18.43 USD a day, and the first 13 callers wait for a start (calculation) | the provider has no free machine |
| Batches at night, the rest at the API | a job rents and returns the card | 7.46 USD a day, 1.02 of it for the GPU (calculation; three measured nights cost 0.94) | the night has one attempt to get a machine, until its deadline |
| An autoscaler for the peak | follows the open requests | with starts of 658 s, no signal keeps the objective cheaper than two fixed replicas (simulation) | late by the length of a start, and the provider may have no card: measured once (lesson 15.9) |
| Two fixed replicas in a known peak | ordered by the clock | 1.11 GPU hours for the simulated morning, every chat in time | pays for a peak that may not come |

## 4. Decision

The batches run at night in a job that orders one L40S, works through the list and gives the card back. The chat and the tickets stay at the API; the customer's own engine stands in only while it is running. One gateway is the only door to both. If the load grows to where a card is worth running all day, the platform starts replicas by the clock before the known peak, not by a signal during it. Before that it keeps the batches for the night: without them one card carries the chat and the tickets of the morning at x64 (3,820 of 3,820 and 199 of 199 in time, simulation, exercise 15.9).

One argument decides it: at the customer's load the bill is for waiting. Of 7.46 USD a day, 7.01 are for the small nodes, the start and the empty node (calculation). A form of operation that waits less saves more than any engine could.

```mermaid
flowchart LR
    shop["shop, help desk"] --> gateway
    installers["installers"] --> night["night job"]
    night -->|"0 to 1, 1 to 0"| engine["engine, one L40S"]
    night --> gateway["gateway<br/>a rule per class"]
    gateway -->|"chat, tickets"| api["API"]
    gateway -->|"batches; chat and tickets<br/>if the API fails"| engine
    gateway --> log["log: times, counts,<br/>no text"]
    log --> alarms["burn-rate alarms"]
    log --> bill["bill by cause"]
```

**The order** (`lab.ops.cluster`) is checked against a list of EU countries before it is sent, because the name of a region is only a name: `eu-north2` is Iceland. **The gateway** (`lab.ops.pod.gateway`) looks a class up in the set of places it may go to and only then asks which of them answer; a batch without a GPU waits, and after its deadline a person gets it. Among several replicas it keeps a conversation on the one that has read it. **The night job** (`lab.ops.pod.night`) scales the engine from zero to one and back. **The engine's pod** goes on for 50 s after it is told to stop, so that the callers who still find it get their answer. **The switches against a forgotten GPU** are four and independent: the session's own end, the last step of its job, a pod in the cluster, and the watchdog.

## 5. Measurement

| Measurement | n | Result | Source |
|---|---|---|---|
| Cold start from no node | 1 start, then 3 with the image fetched in parallel | 658 s: machine 212, image 274, weights 52, engine 116; then 531, 558 and 533 s | lessons 15.3, 15.4 |
| Start with something kept | 3 each | node kept 174, 188 and 175 s; pod kept 41 s three times | lesson 15.4 |
| A start without a free machine | 1 | 1,469 s, the difference being the wait for the provider | lesson 15.3 |
| A night from zero to zero | 3 nights, 4,098 batches | all answered (99.9 to 100 percent); 2,187 s on average, 35 percent of it work; 0.94 USD, 0.50 per million reply tokens | lesson 15.5 |
| Batches at the API during an outage | 1,000 in five states | with a rule per class 0 (0 to 0.4 percent); with one fallback list 200 of 200 in each of the two states without the own engine | lesson 15.6 |
| Keeping a conversation on its replica | two L40S, five minutes, two runs per rule | 6.0 instead of 8.5 million prompt tokens computed at x64, every objective kept with both rules; at x80 chat in time 95 percent (881 of 925, 94 to 96) and 94 (867, 92 to 95) instead of 74 (689, 72 to 77) and 72 (669, 69 to 75) | lesson 15.7 |
| A morning at x64 with one card and an autoscaler | 2,000 s, 3,820 chat requests | second card ordered 19 s after nine, none free at the provider; chat in time 24 percent (899 of 3,820, 22 to 25); the gateway died 813 s after nine and lost 1,999 open requests | lesson 15.9 |
| A preemptible card by day | 1 | taken back after 128 s, then 1,253 s without a replica | lesson 15.9 |
| Largest measured load that one L40S keeps behind the gateway | five minutes of the peak hour | x32: chat 376 of 376 (99 to 100 percent), tickets 19 of 19 (83 to 100); at x48 chat 51 percent (296 of 582, 47 to 55), tickets 29 (9 of 31, 16 to 47) | lessons 15.10, 15.16 |
| What makes a ticket late at x48 | 22 late tickets | 12 had every first token within a second: the pace falls before the queue grows | lesson 15.10 |
| Alarms in a healthy month | 20 simulated months | the share of the last five minutes rings 89 times a month, the burn-rate alarms that wake somebody never; a total failure is noticed after two minutes | lesson 15.11 |
| A canary of 132 tickets per version | 1,000 resampled canaries | finds the INT4 model in 86 percent (855, 83 to 88), stops the unchanged one in 7 (68, 5 to 9) | lesson 15.12 |
| An update and its way back at x32 | two L40S, 4,916 tasks per window | without a pause 264 unfinished: chat 3 percent (64 of 1,898, 3 to 4), tickets 5 (4 of 87, 2 to 11), batches 7 (196 of 2,931, 6 to 8); with a pause of 40 s none of 19,329 requests lost | lesson 15.13 |
| The API gone for three minutes, a stand-in for it | two windows at x32 per gateway | chat in time 82 percent (736 of 898, 79 to 84) and 81 (732 of 899) while the gateway waited for a connection without a limit; with 0.5 s, 899 of 899 and 898 of 898 (99.6 to 100) | lesson 15.14 |
| A replica killed at x32 | four windows, 1,443 batches each | 10 to 12 batches unfinished, about 1 percent; every answered chat in time; the callers knew after 2 to 11 s in the first drill and after 300 in the second | lesson 15.14 |
| Price at the objective, a whole day (calculation) | measured loads, list prices | 3.91 USD per million reply tokens today, 0.35 at x32; the API 0.80; the platform is cheaper from x6.6 | lesson 15.16 |

What would have changed the decision: a start short enough to follow the load, a provider that takes an empty node back at once, or a chat and ticket load that fills a card. What puts the batches into operation is still a model that solves them: today it solves 26 percent (chapter 14).

## 6. Cost and operations

The bill of a working day is 7.46 USD (calculation): 6.34 for two small nodes, 1.02 for the night's GPU, 0.10 for the API. Split by cause, the installers pay 3.13, the shop 2.18 and the help desk 2.15 USD. A single price per token would charge the installers 7.13 and raise the shop's bill from 0.28 to 5.60 on the day the installers leave.

The pause before a replica stops was 40 s when it was measured. The recording says that this was partly luck, because a stopped replica may be found for about 30 s more and the longest answer took 19, so the manifest now says 50 (exercise 15.13, calculation). During an update one replica carries everything: at a load that needs both, a third one has to come first.

Failure modes that the measurements found and that are repaired: a gateway that recognized a conversation by its first 2,048 tokens lost half of the turns of short prompts to the other replica, because the beginning changes while it grows; a name service that kept old addresses for half a minute turned everybody away during an update; a missing API did not refuse connections but left them hanging for more than two minutes, so the rule for its outage was never applied. A fourth one is repaired and only tested on a small program: the answers of a killed replica may fall silent instead of ending, and the gateway now gives them up after 10 s. A fifth one likewise: a gateway without a limit on open requests died with 1,999 of them. The cluster recorded no reason; memory is the likely one, because the program needs 461 MiB for 2,000 on another machine and may use 512. It now refuses above 1,000, which takes 276 there. The night has one weakness that no code repairs: if the provider has no free card until the deadline, the list goes to people in the morning.

## 7. Trade-offs and open questions

| Decision | Alternative | Why this way |
|---|---|---|
| A job per night | a card all day | a seventh of the price at the customer's load (calculation) |
| Two small nodes around the clock | none | they carry the queue and the gateway; they are also the largest item, and a customer without a chat should not have them |
| Capacity by the clock | an autoscaler for the peak | the start takes longer than the peak needs to arrive, and an early order that is refused leaves time to send the chat to the API |
| On-demand cards | preemptible ones | the provider takes them back in the middle of the morning; at night a repetition would cost only time |
| Keep the conversation together | take turns | a third fewer prompt tokens computed; the price is a rule with an exception for a full replica |
| Signals that need no checked answer in a canary | the share of solved tickets | 132 instead of 9,817 tickets; the signal was chosen after INT4's failure was known and may miss another one |
| A bill by cause | a price per token | a department sees the saving that the platform really gets |

Open: most results are one window of five minutes on synthetic traffic, and the tickets are few (19 at x32). The network policies let five kinds of pods open connections to any public address; closing this takes one exit that knows names (exercise 15.2). The morning with the autoscaler was measured once, and no second card came. A scale-up that succeeds under load is therefore only simulated (64 percent of the chat in time when the card is ordered at nine and comes after 658 s), and that two cards are enough was measured at ten o'clock, not at nine (lesson 15.7). How often a card is free was seen on a few days at one provider, so no share is given for it. The nights replay recorded conversations, so they measure time and money and not solved batches.
