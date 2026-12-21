# Chapter 01 · First Contact

**Act I · Rented Intelligence** · 5 lessons, 1 build session, 5 exercises, 1 checkpoint · branch `stage/01-first-contact`

## The customer's problem

The course follows one customer: a synthetic mid-sized company, generated from a seed, with staff, documents, tickets and support conversations whose correct answers are known. The generator arrives in chapter 03 and builds on the conversation generator of chapter 02; until then the customer appears through its questions. The first ones are plain: which model should we rent, what does one request cost, and how long does a user wait for it? Nobody at the customer can answer them yet, and without the answers there is no budget for anything that follows.

## The problem

The lab has nothing yet except an idea. Before there is a product, an agent or a model of its own, it has to be able to talk to every frontier model: Anthropic, OpenAI, Gemini and local ones. And for every request it has to know what it costs and how long it takes.

## What the lab can do afterwards

Talk to every frontier model through *one* client, without an SDK, with cost per request, structured output and a tool loop that works the same for every provider.

```mermaid
flowchart LR
    subgraph lab["lab.clients"]
        direction TB
        loop["run_tool_loop"] --> client["HttpClient<br/>build_request · parse_response"]
        client --> transport{"mode"}
    end
    transport -- sample --> cassette[("cassette<br/>data/fixtures/01")]
    transport -- live --> apis["Anthropic · OpenAI · Gemini · local"]
    transport -- record --> apis
    apis -. store .-> cassette
    loop --> cost["lab.core.cost<br/>USD per response"]
```

## Lessons

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 01.1 | [Tokens, Cost and Latency](lessons/01-tokens-cost-and-latency.ipynb) | What does a request cost, and how long does it take? | Cost is tokens times price, latency is about output length divided by speed; for the same work the cheapest and the dearest model are a factor of 80 apart |
| 01.2 | [Chat Templates and Thinking](lessons/02-chat-templates-and-thinking.ipynb) | What does the model really see, and what is thinking paid for? | One text built by a template; thinking doubled the output tokens here (184 and 224 against 93) for the same answer |
| 01.3 | [Structured Output and Constrained Decoding](lessons/03-structured-output-and-constrained-decoding.ipynb) | Why is native structured output always valid JSON, and what does that cost? | A mask over the logits makes every output valid at every temperature, and silently moves the model's preference onto the values the schema allows |
| 01.4 | [Tool Calls Under the Hood](lessons/04-tool-calls-under-the-hood.ipynb) | What does a tool loop cost over many steps? | Every step resends the history, so the input grows quadratically: at 30 steps almost twice the input of 30 single calls |
| 01.5 | [MCP Architecture](lessons/05-mcp-architecture.excalidraw) (whiteboard) | How do host, client and server of MCP fit together? | Host, client, server; tools, resources, prompts; stdio and Streamable HTTP |
| 01.6 | [Build: Client and Tool Loop](lessons/06-build-client-and-tool-loop.py) | How is one client for every provider built without an SDK? | `lab.clients` in six commits, accepted against the invoice |

Open the whiteboard on [excalidraw.com](https://excalidraw.com) via *Open*. The short version as a diagram:

```mermaid
flowchart LR
    subgraph host["Host: chat app, IDE, agent"]
        llm["LLM"] --> c1["MCP client"] & c2["MCP client"]
    end
    c1 <-- stdio --> s1["Knowledge server<br/>tools · resources · prompts"]
    c2 <-- "Streamable HTTP + OAuth" --> s2["Remote server"]
```

## Exercises and solutions

Every lesson ends with an exercise. The reference solutions in [`solutions/`](solutions/) run without an API key, check their own result, and are executed in CI (`tests/test_solutions.py`).

| No. | Exercise | Solution |
|---|---|---|
| 01.1 | The monthly bill of 60 million requests with and without prompt caching, and why output is the next lever | [`ex01_caching_bill.py`](solutions/ex01_caching_bill.py) |
| 01.2 | How fast old thinking fills the context over 10 turns, for three template policies | [`ex02_thinking_in_context.py`](solutions/ex02_thinking_in_context.py) |
| 01.3 | Add "mixed" to the schema and measure how the model's answers change | [`ex03_allow_mixed.py`](solutions/ex03_allow_mixed.py) |
| 01.4 | A new tool, driven by a scripted model: normal answer, unknown tool, step limit | [`ex04_new_tool.py`](solutions/ex04_new_tool.py) |
| 01.6 | A fourth dialect: the tool loop against a local OpenAI-compatible server | [`ex06_local_server.py`](solutions/ex06_local_server.py) |

```bash
make exercises CHAPTER=01
```

The solutions are a reference, not the only correct answer. Try the exercise first, then compare.

## Interview exercise (without AI)

A support assistant on `claude-sonnet-5-5` has a system prompt of 2,000 tokens; a conversation has 10 turns with questions of 100 and answers of 300 tokens, and every request sets cache breakpoints after the system prompt and after the last message. By hand: how many tokens does each request read from the cache, write to it and pay at the full price; what does the conversation cost with and without caching; and from which turn on is caching cheaper, given that a cache write costs 1.25 times the input? Reference solution for comparing afterwards: [`interview_cached_conversation_cost.py`](solutions/interview_cached_conversation_cost.py).

## The next question

The lab can now price a request before it is sent, see what a model reads behind the chat interface, force output into a schema and run a tool loop by hand. The customer's staff take the next step themselves: they want an assistant of their own, like the chat products they use at home, with long conversations, edits and regenerated answers, and an assistant that remembers what they told it last week. What does a conversation of a hundred turns cost, and does the assistant still know the facts at the end of it? Chapter 02 builds the chat app and measures both.

## Design doc

[design/01-first-contact.md](../../design/01-first-contact.md): model choice and cost per request for the customer's first assistant, with the numbers measured in this chapter.

## Checkpoint

[checkpoint/README.md](checkpoint/README.md): the tool loop passes the fixture suite for all three providers, and the cost of every request matches the invoice to a billionth of a dollar. The checkpoint tests the code in `src/lab`; the code there is its reference solution.

```bash
make checkpoint CHAPTER=01
```

## Code in this chapter

| File | Content |
|---|---|
| `src/lab/clients/base.py` | shared types: `Message`, `Text`, `ToolCall`, `ToolResult`, `Thinking`, `Usage`, `Response` |
| `src/lab/clients/anthropic.py`, `openai.py`, `gemini.py`, `local.py` | one adapter per dialect: `build_request` and `parse_response` |
| `src/lab/clients/recorder.py` | record cassettes and replay them strictly |
| `src/lab/clients/tools.py` | `run_tool_loop`, `function_tool` |
| `src/lab/clients/structured.py`, `constrained.py` | schema validator, toy constrained decoding |
| `src/lab/clients/templates.py` | ChatML and Llama 3 templates |
| `src/lab/core/cost.py` | price table with date and sources, `cost_usd` |

## Atlas

Everything that does not get its own lesson. The links are starting points, check them before publishing.

- [Anthropic: Tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview) and [Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)
- [OpenAI: Responses API and function calling](https://developers.openai.com/api/docs/guides/function-calling)
- [Gemini: Function calling](https://ai.google.dev/gemini-api/docs/function-calling)
- [Model Context Protocol: specification](https://modelcontextprotocol.io/specification)
- [Chip Huyen: AI Engineering](https://www.oreilly.com/library/view/ai-engineering/9781098166298/), chapters 2 and 9 (sampling, inference cost)
- Constrained decoding in practice: [Outlines](https://github.com/dottxt-ai/outlines), [XGrammar](https://github.com/mlc-ai/xgrammar)

## A note on the cassettes

The responses in `data/fixtures/01` are **recorded** from the real APIs. Every cassette says in its `meta` whether it is synthetic or recorded, and the plot captions follow it. Synthetic cassettes have exactly the JSON format of the real APIs, but generated content, token counts and latencies (`scripts/make_synthetic_fixtures.py`); `make fixtures` writes them for a new chapter before its first recording, and refuses to overwrite recorded ones without `--force`.

New recordings, after a change of the request format, are made in one of two ways:

- **Locally:** keys in `.env`, then `make record CHAPTER=01`.
- **On GitHub:** run the workflow *Record fixtures* (Actions tab, *Run workflow*, chapter `01`). It uses the repository secrets, records, executes the notebooks again and opens a pull request with the new cassettes. See [docs/api-keys.md](../../docs/api-keys.md).
