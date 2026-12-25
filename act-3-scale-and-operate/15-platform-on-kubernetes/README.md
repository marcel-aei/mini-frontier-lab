# Chapter 15 · Platform on Kubernetes

**Act III · Scale and Operate** · 16 lessons, 1 build session, 16 exercises, 1 checkpoint · branch `stage/15-platform-on-kubernetes`

## The customer's problem

Chapter 14 ended with a price: at 32 times the customer's load, a token on the customer's own card costs a fifth of what the API charges. The customer does not have that load. Its batches keep the card busy for a few minutes a night, and its installers, its shop and its help desk do not care about a card at all. They want an answer in time, on the day the provider has no machine, on the day the API is gone, and on the day somebody replaces the model. The customer asks what the model with its router costs when all of that is included, and who should pay for it.

## The problem

A load test measures an engine that is already running. A platform also has to order the machine, fetch the engine, notice that something failed, send the request somewhere else, replace the model without losing an answer, and give the machine back. Each of these takes time that is paid for, and none of it appears in a price per token from a full card.

So this chapter follows the waiting instead of the computing: where it comes from, which part can be shortened, what happens to a request during it, and which department caused it.

## What the lab can do afterwards

Order a Kubernetes cluster that cannot leave the EU and cannot be forgotten; take a cold start apart by the cluster's own time stamps; run a nightly job that rents a GPU and gives it back; route each class of request by what is allowed and not only by what answers; choose a signal for an autoscaler and say when none is early enough; follow one request through two logs; turn an objective into an error budget with alarms; calculate the size of a canary; replace a model under load without losing a request; and state the price of a million tokens for a whole day, split by cause.

```mermaid
flowchart LR
    callers["shop, help desk,<br/>installers"] --> gateway["gateway<br/>a rule per class"]
    gateway -->|"chat, tickets"| api["API"]
    gateway -->|"batches; the rest<br/>if the API fails"| engine["engine on L40S<br/>0 to n replicas"]
    night["night job"] -->|"orders and<br/>gives back"| engine
    scaler["autoscaler"] --> engine
    gateway --> log["log without text"]
    log --> scaler
    log --> alarms["error budget<br/>and alarms"]
    log --> bill["bill by cause"]
    engine --> bill
```

## Prerequisites

Chapter 06 (the rules for the customer's data, the queue and its manifests), chapter 13 (the load and the objectives), chapter 14 (the production engine and its price). No API key and no GPU. Every lesson runs on a CPU from recordings of rented clusters at Nebius with L40S cards (workflow *Train on GPU*, action `cluster`) and from simulations (`scripts/simulate_chapter15.py`). What the lessons use of Kubernetes (a desired state, probes, node groups that scale from zero, a pause before a pod stops) is explained where it is needed.

## Lessons

### The form of operation

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 15.1 | [What an Idle Hour Costs](lessons/01-what-an-idle-hour-costs.ipynb) | Which class needs a GPU all day, on demand, or only at night? | Batches at night for 1.02 USD, chat and tickets on the API; a GPU on demand runs all day for 18.43 USD, and the small nodes around it cost 6.34 USD a day before the first token (calculation) |
| 15.2 | [A Cluster That Stays in the EU](lessons/02-a-cluster-that-stays-in-the-eu.ipynb) | Is a region called `eu-` in the EU? | Not always: `eu-north2` is Iceland. A list of countries refuses it; five kinds of pods can still open connections to any public address |

### The start

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 15.3 | [Where a Cold Start Spends Its Minutes](lessons/03-where-a-cold-start-spends-its-minutes.ipynb) | Which stage of a start is worth shortening? | Of 658 s the machine takes 212, the engine's image 274, the model's weights 52; without a free machine at the provider, the first stage has no limit |
| 15.4 | [A Shorter Cold Start](lessons/04-a-shorter-cold-start.ipynb) | What do a faster image, a kept node and a kept cache save? | 541 s on average with the image fetched in parallel, 179 with the node kept, 41 with the pod kept; keeping the node costs as much as running it |
| 15.5 | [The Night Job](lessons/05-the-night-job.ipynb) | What does a night cost from zero GPUs back to zero? | 0.94 USD for 1,366 batches; 35 percent of the paid time is work |

### Where a request goes

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 15.6 | [Where a Request May Go](lessons/06-where-a-request-may-go.ipynb) | What does an outage do to data that may not leave? | One fallback list sends every batch to the API as soon as the GPU is missing (200 of 200); a rule per class sends none (0 of 1,000) |
| 15.7 | [The Replica That Knows the Prompt](lessons/07-the-replica-that-knows-the-prompt.ipynb) | Should a conversation stay on its replica? | Yes: 30 percent fewer prompt tokens computed. At 64 times the load nobody notices; at 80 it keeps 95 and 94 instead of 74 and 72 percent of the chat in time |
| 15.8 | [The Signal to Scale On](lessons/08-the-signal-to-scale-on.ipynb) | Which number should an autoscaler follow? | The open requests; utilization is at 100 percent before and after the peak. No signal beats a second replica that is already there (simulation) |
| 15.9 | [Can the Autoscaler Catch the Peak?](lessons/09-can-the-autoscaler-catch-the-peak.ipynb) | What happens at nine when the second card is ordered and does not come? | In the one measured morning the provider had none: 24 percent of the chat in time, and the gateway died with 1,999 open requests. What a known peak needs must already be running. A second card that arrives during the peak is only simulated |

### Seeing what goes wrong

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 15.10 | [One Request, One Trace](lessons/10-one-request-one-trace.ipynb) | Which station made a ticket late? | At 48 times the load, the engine's pace before its queue: 12 of 22 late tickets had every first token within a second |
| 15.11 | [An Error Budget and Its Alarms](lessons/11-an-error-budget-and-its-alarms.ipynb) | Which alarm rings for a loss and stays quiet otherwise? | The one on the burn rate: two minutes after a total failure and never in 20 healthy months, where the obvious alarm rings 89 times a month (simulation) |

### Changing the model

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 15.12 | [How Many Tickets Reveal a Worse Model](lessons/12-how-many-tickets-reveal-a-worse-model.ipynb) | How long must a canary run? | 132 tickets per version by the stops at the step limit, 9,817 by the solved tickets; with 50 tickets a day only the first is possible |
| 15.13 | [A Rollout Without Lost Requests](lessons/13-a-rollout-without-lost-requests.ipynb) | Does an update under load lose requests? | As it comes, 264 of 4,916 tasks stay unfinished; with a pause before the engine stops, none of 19,329 requests is lost |
| 15.14 | [The Outage Drill](lessons/14-the-outage-drill.ipynb) | Do the rules for an outage work in a real one? | Only with a limit: without one the gateway waited over two minutes for a missing API, and 82 and 81 percent of the chat was in time; with half a second, all of it |

### The price

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 15.15 | [Who Pays for the Waiting](lessons/15-who-pays-for-the-waiting.ipynb) | How is a bill split that is mostly waiting? | By cause: 94 percent of 7.46 USD a day are waiting, and a price per token would raise the shop's bill twentyfold when the installers leave (calculation) |
| 15.16 | [The Price at a Held Objective](lessons/16-the-price-at-a-held-objective.ipynb) | What does a million tokens cost over a whole day? | 3.91 USD today and 0.35 at 32 times the load, against 0.80 at the API; the platform is cheaper from 6.6 times the load (calculation from measured loads) |

### Build

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 15.17 | [Build: The Platform](lessons/17-build-the-platform.py) | How are the gateway, the guards and the bill built? | `lab.ops` in five commits, accepted against an outage and the recorded clusters |

## Exercises and solutions

Every lesson ends with an exercise. The reference solutions in [`solutions/`](solutions/) run on a CPU without an API key, check their own result, and are executed in CI (`tests/test_solutions.py`).

| No. | Exercise | Solution |
|---|---|---|
| 15.1 | How small a customer must be for a GPU on demand to be off half of the day | [`ex01_how_small_for_on_demand.py`](solutions/ex01_how_small_for_on_demand.py) |
| 15.2 | Close every way to a public address except one | [`ex02_one_way_out.py`](solutions/ex02_one_way_out.py) |
| 15.3 | What each idea takes off the first recorded cold start | [`ex03_what_shortens_a_start.py`](solutions/ex03_what_shortens_a_start.py) |
| 15.4 | What the same saved seconds are worth at night and at nine o'clock | [`ex04_what_a_second_is_worth.py`](solutions/ex04_what_a_second_is_worth.py) |
| 15.5 | Two GPUs, a faster engine, or a node that goes at once | [`ex05_three_ways_to_shorten_a_night.py`](solutions/ex05_three_ways_to_shorten_a_night.py) |
| 15.6 | Take the class from who is calling, not from what the caller writes | [`ex06_who_is_calling.py`](solutions/ex06_who_is_calling.py) |
| 15.7 | Which turns a gateway loses that recognizes a conversation by its beginning | [`ex07_a_key_that_grows.py`](solutions/ex07_a_key_that_grows.py) |
| 15.8 | When each signal crosses its best target, and what the delay costs | [`ex08_seconds_until_noticed.py`](solutions/ex08_seconds_until_noticed.py) |
| 15.9 | The same peak without the requests that may wait | [`ex09_who_has_to_be_there_at_nine.py`](solutions/ex09_who_has_to_be_there_at_nine.py) |
| 15.10 | Which alarm sees the late tickets, the wait or the pace | [`ex10_which_alarm_sees_it.py`](solutions/ex10_which_alarm_sees_it.py) |
| 15.11 | The alarm on the last five minutes at ten times the requests | [`ex11_ten_times_the_requests.py`](solutions/ex11_ten_times_the_requests.py) |
| 15.12 | Tokens per ticket as a canary's signal | [`ex12_tokens_as_a_signal.py`](solutions/ex12_tokens_as_a_signal.py) |
| 15.13 | Whether a pause of 40 seconds was enough, or luck | [`ex13_how_long_a_pause.py`](solutions/ex13_how_long_a_pause.py) |
| 15.14 | What saves the tickets, the limit for a connection or the memory of a failure | [`ex14_limit_or_memory.py`](solutions/ex14_limit_or_memory.py) |
| 15.15 | A fourth department joins the night's job | [`ex15_a_second_list_in_the_night.py`](solutions/ex15_a_second_list_in_the_night.py) |
| 15.16 | The platform's price per batch that the model really solves | [`ex16_the_price_of_a_solved_batch.py`](solutions/ex16_the_price_of_a_solved_batch.py) |

```bash
make exercises CHAPTER=15
```

## Interview exercise (without AI)

A service answers 1,000 requests a day, evenly over ten hours, on 20 working days in four weeks. Its objective: 99 percent within the time limit over the four weeks. How many requests may miss it? The only GPU fails for three quarters of an hour and nothing takes over: what share of the budget is gone, and at which burn rate is it spent during the outage? An alarm shall ring when one hour has used 2 percent of the four weeks' budget, a second one when six hours have used 5 percent: which burn rates are that, with time counted around the clock, and how long after the start of a full outage does each ring? Write the alarm in NumPy, from the misses and requests of each minute. At night four requests come in an hour and one of them is slow: what does the alarm do, and what do you change? The service solves 44 percent of its tasks, and a new version may be four points worse: how many requests must the new version answer until that is found with 80 percent power, at 5 percent false alarms (one-sided), if it gets 5 percent of the traffic? How many days is that? Name two ways to a faster answer. Reference solution: [`solutions/interview_operations.py`](solutions/interview_operations.py).

## The next question

The model runs on a cluster the customer controls, and its price is known with everything included: 3.91 USD per million reply tokens today, most of it for machines that wait. More load would lower it, and so would a better model, because today a person still finishes three of four batches. Each step to a better or cheaper system in this repository was found by somebody who read results, had an idea, changed one thing and measured again. Chapter 16 asks how much of that loop the lab can run by itself, and what has to be watched while it does.

## Design doc

[design/15-platform-on-kubernetes.md](../../design/15-platform-on-kubernetes.md): which form of operation, which rules and which alarms the customer's platform gets, and what it costs per day.

## Checkpoint

[checkpoint/README.md](checkpoint/README.md): the cluster stays in the EU, a batch never reaches the API, the night runs by itself, an outage wakes somebody, a rollout loses nothing, and the price per million tokens holds at the objective.

```bash
make checkpoint CHAPTER=15
```

## Code in this chapter

| File | Content |
|---|---|
| `src/lab/ops/cluster.py` | the order of a cluster, its guards, its deletion |
| `src/lab/ops/residency.py` | where the customer's data can get to: regions, nodes, connections |
| `src/lab/ops/coldstart.py` | the stages of a start from the cluster's time stamps |
| `src/lab/ops/routes.py` | the rule per class, and the budget for repeated requests |
| `src/lab/ops/fleet.py` | several replicas of chapter 14's engine with an autoscaler, simulated |
| `src/lab/ops/trace.py`, `load.py` | one task put together from two logs; the traffic of the load generator |
| `src/lab/ops/budget.py`, `canary.py` | error budgets and their alarms; the size of a canary |
| `src/lab/ops/costs.py` | the price of each form of operation, the bill and its split |
| `src/lab/ops/pod/` | the programs inside the cluster, standard library only: gateway, night job, autoscaler, load generator, and the switch that ends a forgotten session |
| `src/lab/ops/fakes.py`, `examples.py` | places that note what reaches them; the recordings the lessons read |
| `deploy/` | the manifests: the platform, a stand-in for a local cluster, and an API that can be switched off |
| `scripts/gpu/cluster.py` | the plans `k8s-*`, started by the workflow *Train on GPU* |
| `scripts/rehearse_cluster.py` | the same program on a local cluster (workflow *Rehearse the cluster*) |
| `scripts/simulate_chapter15.py` | the simulated mornings of lesson 15.8 |

## Atlas

Everything that does not get its own lesson. The links are starting points, check them before publishing.

- [Google: The Site Reliability Workbook, Alerting on SLOs](https://sre.google/workbook/alerting-on-slos/): the alarms with a long and a short window of lesson 15.11
- [Google: Handling Overload](https://sre.google/sre-book/handling-overload/): the budget for repeated requests
- [Kubernetes: Pod Lifecycle, Termination of Pods](https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle/#pod-termination): the order of events behind lesson 15.13
- [Kubernetes: Network Policies](https://kubernetes.io/docs/concepts/services-networking/network-policies/): what a policy can name, and what it cannot
- [KEDA](https://keda.sh/) and [Knative](https://knative.dev/): scaling to zero as a product
- [Gateway API Inference Extension](https://gateway-api-inference-extension.sigs.k8s.io/): choosing a replica by its queue and its cache
- [Shapley: A value for n-person games](https://doi.org/10.1515/9781400881970-018): the split of lesson 15.15
