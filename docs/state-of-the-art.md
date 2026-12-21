# State of the Art

Updated quarterly. Volatile topics live here with a forecast until one is stable enough for its own lesson. Every entry: what it is, where it stands today, a forecast, and when it moves into the course.

**As of: 2026-12-15.**

## Relevant for Act I

| Topic | State today | Forecast | Where in the course |
|---|---|---|---|
| Thinking control | Fixed thinking budgets have been replaced by effort levels at the major providers; on several models thinking can no longer be switched off | Effort becomes the standard lever for cost versus quality | 01.2; effort against the solve rate of the environment of 05 is a task with own keys (checkpoint 05) |
| Structured output | Native constrained decoding in all three major APIs; strict tool schemas | Free-form JSON plus a parser disappears from production code | 01.3 |
| Prompt caching | Explicit breakpoints (Anthropic) and implicit caching (OpenAI, Gemini); cache reads cost 2.5 to 10 % of the input price | A cache-friendly prompt layout becomes required knowledge for every app | 01.4, 02 |
| MCP | The standard for tool integration in all major hosts, remote servers with OAuth; revision 2026-07-28 is stateless (no handshake, version in every request) | Registries and signed servers; supply-chain questions move to the front | 01.5, 03.9, 04 |
| Embeddings and retrieval | Embedding APIs with variable output size (Matryoshka); hosted file search at every provider; contextual retrieval and rerankers as standard steps | Retrieval moves into the agent as a tool; fixed retrieve-then-answer pipelines shrink to a fallback | 03 |
| Agent harnesses and skills | Skills (a name and description in the prompt, instructions loaded on demand) and subagents with their own context are common patterns in agent products and SDKs | A portable skill format across hosts; harness design matters as much as the model | 04.5 |
| Tool interfaces | Typed tool schemas (function calling, MCP) next to a single shell tool through which coding agents run command-line programs; services expose command-line programs for agents as well as servers | Both stay; what a result contains (units, filters, guards) matters more than whether it arrives as a schema call or a command | 04.3, 04.4 |
| Deep agents and multi-agent frameworks | Planning tools, a file system as memory, automatic compaction and subagents ship in the providers' agent SDKs and in open frameworks with checkpointers; multi-agent handoffs are a framework feature | The parts converge on one shape (loop, checkpoint, subagent, compaction); the open questions are when to compact and what a resume replays | 04.10, 04.13 |
| Model judges | Model-graded evals are common in products and benchmarks; validation is often a single accuracy on a small labelled set, rarely TPR, TNR and calibration | Judges are reported with both error rates and corrected rates, and re-validated with every model update; judges of agents read the tool results, not only the agent's report | 05.5, 05.6 |
| Prompt-injection defenses | Prompt-level defenses (delimiters, spotlighting, classifiers) at all providers; capability-based designs that keep untrusted data away from tool arguments are published but not yet a product standard | Agent hosts enforce per-tool scopes and data-flow rules outside the model | 05.7, 05.8 |
| LLM gateways | Open-source and hosted gateways (LiteLLM, Envoy AI Gateway, Portkey and the gateways of the cloud platforms) route requests to several providers with keys, quotas, budgets, caching and logs per tenant; PII filters and guardrails are plug-ins | The gateway becomes the standard control point of an enterprise's model traffic, like an API gateway for services; what stays hard is measuring its filters | 06.10, 06.11 |
| Detecting and pseudonymizing personal data | Pattern rules plus trained recognizers (Presidio, small open named-entity models such as GLiNER, the DLP services of the cloud providers), reversible tokenization in some gateways; recall is rarely reported per value and per message on the customer's own data | Recognizers built on small language models raise recall in free text; the legal question, whether pseudonymized data at a provider meet a data-processing agreement, stays with the lawyers | 06.12, 06.13 |
| Guardrail models | Open classifiers for requests and answers against a policy (Llama Guard and its successors, the providers' moderation endpoints); tool-call policies in agent hosts | Policies move from text classifiers to checks on tool calls and data flow; a guard model is validated like a judge, with both error rates | 06.9, 05.5 |
| Computer use | Screenshot and accessibility-tree agents at the major providers; many more steps and lower reliability than API tools on the same task | Used where no API exists; browser agents and computer use converge | 04.9 |

## Relevant for Act II

| Topic | State today | Forecast | Where in the course |
|---|---|---|---|
| Hybrid attention | Several open-weight families mix linear-attention layers with a fixed state per sequence (Gated DeltaNet, state-space layers) and a few full-attention layers; Qwen3.5 keeps a KV cache in one layer of four | The KV cache per token, the number that sizes serving, depends on the layer mix, not on the parameter count; the formula stays, counted over the layers that keep a cache | 07.6, 07.9, 13 |
| Low-precision formats | bf16 is the default for training; fp8 training with per-tensor or per-block scales is used for large runs; 4-bit floating-point formats with block scales (MXFP4, NVFP4) on the newest accelerators; int4 weight-only quantization common for serving | Fewer bits per weight with finer-grained scales; the measurement on held-out data, paired against full precision, stays the test | 07.7, 12, 14 |
| Matrix optimizers | Muon (orthogonalized momentum for the block matrices, AdamW for the rest) trains the speedrun references; nanochat replaces the fixed Newton-Schulz polynomial by per-step coefficients ([Polar Express](https://arxiv.org/abs/2505.16932)) and adds a per-neuron normalization of the update ([NorMuon](https://arxiv.org/abs/2510.05491)) | The orthogonalized update stays; the iteration and the normalization around it keep changing | 09.1 (Muon with the fixed quintic) |
| Pretraining data for small runs | nanochat moved from FineWeb-Edu to a ClimbMix-based mixture ([karpathy/climbmix-400b-shuffle](https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle)) and reports clear gains at equal compute, after FineWeb, DCLM and Olmo mixtures did not help | The best public mixture for small runs changes every few months; a comparison of results across mixtures needs the mixture named | 09.18 (the lab trains on FineWeb-Edu and compares with nanochat's FineWeb-Edu entries) |
| Decision models | Hosted models that return typed decisions with probabilities instead of text, in one forward pass (TypeSafe's Jev, closed API in early access); open encoder reproductions trained with proper scoring rules (Laya, Apache 2.0). Speed, cost and calibration claims are so far self-reported | Routing, triage and tool-call guards move from prompted LLMs to small calibrated scorers; the open question is calibration on the customer's own labels | 11 (router), 13 (prefill-only cost) |

## Watch list without a lesson

| Topic | Why not yet | Criterion for a lesson |
|---|---|---|
| Diffusion LMs | Text quality below autoregressive models of the same size | An open model that matches on standard evals |
| Titans, test-time training | Many variants, no consensus on the architecture | One variant in a major open model |
| Agentic long-term memory | Product features change quickly | A stable API pattern at two or more providers |
