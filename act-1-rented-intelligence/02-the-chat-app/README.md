# Chapter 02 · The Chat App

**Act I · Rented Intelligence** · 6 lessons, 1 build session, 6 exercises, 1 checkpoint · branch `stage/02-the-chat-app`

## The customer's problem

The customer's staff want an assistant of their own, like the chat products they use at home: long conversations, edits, regenerated answers, and an assistant that remembers what they told it last week. The customer's question is what a conversation costs and whether the assistant still knows the facts after a hundred turns. The conversations of this chapter are generated from a seed with planted facts and their ground truth (`lab.chat.conversations`); chapter 03 grows the same generator into the whole synthetic company.

## The problem

Chapter 01 showed that every step of a loop resends the whole history, and that only prompt caching keeps that affordable. A chat app is that loop with a human in it, for hundreds of turns. Users edit old messages, regenerate answers, close the tab in the middle of a stream and come back days later expecting the app to remember them. The history outgrows any budget, and the app has to decide what the model still sees.

## What the lab can do afterwards

Run a Claude-like chat app on any of the three providers: a conversation tree with edits and regenerations, a cache-friendly prompt layout, a token budget held by compaction or memory, and streams that can be cancelled and resumed. Recall at half the budget is measured against ground truth.

```mermaid
flowchart LR
    user["user message"] --> tree[("conversation tree<br/>append-only")]
    tree -- "path root to leaf" --> strategy["context strategy<br/>window · compaction · memory"]
    memory[("memory store")] <--> strategy
    strategy --> layout["prompt layout<br/>stable first, time last"]
    layout --> client["lab.clients<br/>stream"]
    client --> log[("stream log")]
    log -- "SSE, Last-Event-ID" --> view["chat view"]
    log -- "answer + usage" --> tree
```

## Lessons

| No. | Lesson | Format | Core idea |
|---|---|---|---|
| 02.1 | [Anatomy of a Chat Product](lessons/01-anatomy-of-a-chat-product.excalidraw) | Whiteboard | Client, backend, context builder, model gateway; one turn in seven steps |
| 02.2 | [The Conversation Tree](lessons/02-the-conversation-tree.ipynb) | Concept | Edits and regenerations add siblings; a request sends one path |
| 02.3 | [Cache-Friendly Prompt Layout](lessons/03-cache-friendly-prompt-layout.ipynb) | Concept | Stable parts first, the time at the end: one timestamp at the top caches nothing |
| 02.4 | [Context Rot, Measured](lessons/04-context-rot-measured.ipynb) | Concept | Recall against conversation length, with changed facts and distractors |
| 02.5 | [Compaction and Memory](lessons/05-compaction-and-memory.ipynb) | Concept | Four strategies at half the budget, by recall and cost |
| 02.6 | [Streaming: Cancel and Resume](lessons/06-streaming-cancel-and-resume.py) | Program | Server-sent events of three providers, TTFT, a log to resume from |
| 02.7 | [Build: Mini Chat App](lessons/07-build-mini-chat-app.py) | Build session | `lab.chat` in seven commits, accepted against the recorded scenarios |

Open the whiteboard on [excalidraw.com](https://excalidraw.com) via *Open*.

## Exercises and solutions

Every lesson ends with an exercise. The reference solutions in [`solutions/`](solutions/) run without an API key, check their own result, and are executed in CI (`tests/test_solutions.py`).

| No. | Exercise | Solution |
|---|---|---|
| 02.2 | Copy a branch into a new chat, and compare what a tree stores with copying on every edit | [`ex02_branch_to_new_chat.py`](solutions/ex02_branch_to_new_chat.py) |
| 02.3 | Three places for the current time, and which one a product can afford | [`ex03_coarse_time.py`](solutions/ex03_coarse_time.py) |
| 02.4 | Recall by kind of fact and by position in the conversation | [`ex04_recall_by_position.py`](solutions/ex04_recall_by_position.py) |
| 02.5 | A fifth strategy without model calls: pinning statements with a regular expression | [`ex05_pinned_facts.py`](solutions/ex05_pinned_facts.py) |
| 02.6 | Cancel at 40 percent and estimate the cost, then a client that drops twice | [`ex06_cancel_and_resume.py`](solutions/ex06_cancel_and_resume.py) |
| 02.7 | Memory across two chats in a file, and deleting a memory | [`ex07_memory_across_chats.py`](solutions/ex07_memory_across_chats.py) |

```bash
make exercises CHAPTER=02
```

## Interview exercise (without AI)

A chat assistant may send at most 7,800 tokens of history per request; a turn is a question of 100 and an answer of 300 tokens. When the history would exceed the budget, the oldest turns are replaced by a summary of 200 tokens and the newest messages, starting at a question, are kept within half the budget. Design the compaction by hand: in which turn does the first compaction happen and how many turns stay verbatim, how many compactions does a conversation of 100 turns need, and how much history does a request send on average compared with the full history? Reference solution for comparing afterwards: [`interview_compaction_budget.py`](solutions/interview_compaction_budget.py).

## The next question

The assistant keeps a long conversation affordable and remembers what the staff told it, but it knows nothing of the customer's own documents. Asked what an error code means on one of the customer's heat pumps, or how long the warranty of a given model runs, it answers from general knowledge or guesses. Which search makes thirty installation manuals, the service bulletins, the policies and years of tickets usable, and how does the lab know it finds the right section before the assistant faces the customer's own customers? Chapter 03 builds that search and measures it against a ground truth.

## Design doc

[design/02-the-chat-app.md](../../design/02-the-chat-app.md): cache layout and compaction for the customer's assistant, with the numbers measured in this chapter.

## Checkpoint

[checkpoint/README.md](checkpoint/README.md): on 10 conversations of 100 turns with planted facts, compaction and memory keep the facts at half the token budget, measured against ground truth for three providers.

```bash
make checkpoint CHAPTER=02
```

## Code in this chapter

| File | Content |
|---|---|
| `src/lab/chat/tree.py` | `ConversationTree`: append, edit, switch, path, JSON |
| `src/lab/chat/conversations.py` | seeded generator of long conversations with facts, ground truth, scoring, oracle reader |
| `src/lab/chat/layout.py` | `PromptLayout`, `simulate_cache`, `AnthropicChatClient` with two cache breakpoints |
| `src/lab/chat/context.py` | `FullHistory`, `Window`, `Compaction`, `MemoryNotes` |
| `src/lab/chat/memory.py` | `MemoryStore`, memory extraction |
| `src/lab/chat/resume.py` | `StreamLog`: cancel and resume |
| `src/lab/chat/app.py` | `ChatApp`: send, edit, regenerate, stream |
| `src/lab/chat/examples.py` | the recorded scenarios of the chapter |
| `src/lab/clients/streaming.py` | server-sent events of Anthropic, OpenAI and Gemini |
| `src/lab/clients/recorder.py` | request digests for long prompts, recorded streams |

## Atlas

Everything that does not get its own lesson. The links are starting points, check them before publishing.

- [Chroma: Context Rot](https://www.trychroma.com/research/context-rot): how 18 models degrade with input length, with distractors
- [Anthropic: Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents): compaction, note-taking and sub-agents as context strategies
- [OpenAI: Prompt caching](https://developers.openai.com/api/docs/guides/prompt-caching) and [Anthropic: Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)
- [Anthropic: Streaming messages](https://platform.claude.com/docs/en/build-with-claude/streaming): the event types parsed in `lab.clients.streaming`
- [WHATWG: Server-sent events](https://html.spec.whatwg.org/multipage/server-sent-events.html): the format, including `Last-Event-ID`
- [Lost in the Middle (Liu et al., 2023)](https://arxiv.org/abs/2307.03172) and [MemGPT (Packer et al., 2023)](https://arxiv.org/abs/2310.08560): position effects in long contexts, and memory as an operating system

## A note on the cassettes

The cassettes in `data/fixtures/02` store a SHA-256 digest of each request body instead of the body, because a 400-turn conversation would make them megabytes large. Strict replay compares digests, so any change in a request still fails loudly. Streams are stored as the list of server-sent events with their arrival times. Every cassette says in its `meta` whether it is synthetic or recorded, and the plot captions follow it. Real responses are recorded with `make record CHAPTER=02` or the workflow *Record fixtures*, see [docs/api-keys.md](../../docs/api-keys.md).
