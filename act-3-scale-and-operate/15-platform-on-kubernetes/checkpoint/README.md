# Checkpoint 15 · Platform on Kubernetes

**Goal:** the platform keeps its promises when something is missing, and its price is stated with everything it needs: the cluster stays in the EU, a batch never reaches the API, the GPU comes and goes by itself, an outage wakes somebody and the staff do not notice it, a new version loses no request, and the dollars per million tokens hold at the objective.

| Check | Measurement | Ground truth |
|---|---|---|
| Place | the ordered region passes; Iceland, whose region is called `eu-north2`, and the United States are refused before the order; the GPU group starts from zero nodes | the list of EU countries |
| Route of a batch | never the API, in every combination of places that answer and with every deadline; twenty batches and twenty chats through the real gateway, with and without a GPU | what the two places wrote down |
| Cold start | the stages of six recorded starts add up to the measured time within two seconds; with the node kept, the slowest start takes less than half of the fastest one from nothing | the cluster's own time stamps |
| The night's job | three recorded nights, every batch answered, the GPU node gone afterwards; the calculation made before is right within 10 percent | the recorded nights |
| Alarms and canary | a total failure wakes somebody within ten minutes, a single slow answer nobody; a canary of the calculated size finds the worse model in at least 750 of 1,000 attempts and stops the unchanged one in at most 100 | a known fault; 2,048 recorded episodes per model |
| Rollout | with a pause before the engine stops, none of the recorded requests is lost; without one, some are | the callers' own log |
| Outage of the API | with the API gone for three minutes at 32 times the load, chat and tickets keep their objectives in both windows; with the gateway before the drill in neither | two recorded drills |
| Price at the objective | at 32 times the load every objective holds and the platform is cheaper per million tokens than the API with every class priced; at the customer's own load it is dearer; both ways of splitting the bill leave no rest | measured loads, list prices |

```bash
make checkpoint CHAPTER=15
```

## What is really being checked

The first two checks test rules, so they try every state and not the usual one: a router that sends batches to the API during an outage looks perfect on a healthy system. The other checks hold the chapter's claims to its recordings, so a claim that no longer follows from the data fails.

The rollout is one window with a pause and one without. It shows that the pause works, not that a loss is impossible; exercise 15.13 calculates how long the pause has to be.

Nothing here needs an API key or a GPU. The measurements on rented clusters need the workflow *Train on GPU* with the action `cluster` (`docs/gpu-providers.md`).
