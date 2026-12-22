# API Keys and Real Cassettes

Everything in this repository runs without an API key, against recorded responses (cassettes). Keys are only needed to record real responses, which costs from a few cents for chapter 01 to tens of dollars for chapter 06, or to call the APIs live. Chapter 07 makes no API calls and needs no key: its recordings are training runs on a CPU, trained again with `uv run python scripts/train_chapter07.py` (about an hour per run). Chapter 08 needs no key either: its web sample and the counts of Qwen's tokenizer are downloaded from Hugging Face without an account, and its runs train on a CPU; the commands are in the chapter's README under "A note on the recordings".

## Create the keys

| Provider | Where | Notes |
|---|---|---|
| Anthropic | [platform.claude.com/keys/api-keys](https://platform.claude.com/keys/api-keys), **Create key** | If the dialog offers other ways to connect, choose *Continue with an API key*. Linked account: yourself; scope: your default workspace. The key is shown only once. Buy credits under *Billing* first. |
| OpenAI | [platform.openai.com](https://platform.openai.com), *API keys*, **Create new secret key** | Create it in a project. The organization needs a prepaid credit balance first, otherwise every call fails with status 429. |
| Google (Gemini) | [aistudio.google.com/apikey](https://aistudio.google.com/apikey), **Create API key** | Every key belongs to a project, which the page creates for you if you have none. The free tier works for recording, but prompts on the free tier may be used to improve Google products; with billing set up (*Set up billing* on the same page) they are not. |

Give each key a name that says what it is for (for example `mini-frontier-lab`), set a spending limit or budget alert where the provider offers one, and never paste a key into a notebook, an issue or a commit.

## Use them locally

```bash
cp .env.example .env      # .env is in .gitignore
# fill in ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY
make record CHAPTER=01    # records real cassettes, under 5 cents for chapter 01
make record CHAPTER=02    # about 500 requests, under one dollar for chapter 02
make record CHAPTER=03    # about 1,200 requests, under one dollar, takes most of an hour
make record CHAPTER=04    # about 20,000 requests, about 10 to 15 dollars, six cassettes at a time
make record CHAPTER=03 RECORD_ARGS="--only synthetic"  # only the cassettes of chapter 03 that are still synthetic
make record CHAPTER=04 RECORD_ARGS="--only agents"  # lessons 04.10 to 04.16 only: only cassettes that are still synthetic; all are recorded (queues and roles about 3.40, sweeps about 3.20 dollars)
make record CHAPTER=04 RECORD_ARGS="--only synthetic"  # every cassette of chapter 04 that is still synthetic
make record CHAPTER=05    # about 8,000 requests, under 5 dollars
make record CHAPTER=05 RECORD_ARGS="--only synthetic"  # only the cassettes of chapter 05 that are still synthetic
make record CHAPTER=10    # the teachers of chapter 10 (episodes of the three API models on other customers' tasks), under 3 dollars
make record CHAPTER=06 RECORD_ARGS=--smoke    # trial run, under one dollar, writes to build/
make record CHAPTER=06 RECORD_ARGS="--budget 60 --fresh"  # up to about 40,000 requests, about 25 to 60 dollars
uv run python scripts/run_notebooks.py --inplace
make test
```

A new recording of chapter 05 or chapter 10 changes what later chapters were trained or fitted on: [reproducing.md](reproducing.md) lists what has to follow.

## Use them on GitHub

1. **Secrets:** repository *Settings*, *Secrets and variables*, *Actions*, **New repository secret**. Create three secrets with exactly these names: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`.
2. **Permission to open pull requests:** *Settings*, *Actions*, *General*, *Workflow permissions*: enable **Allow GitHub Actions to create and approve pull requests** and save.
3. **Run:** *Actions* tab, workflow **Record fixtures**, **Run workflow**, chapter `01`. To record a chapter that is still on a branch, choose that branch under *Use workflow from*; the pull request with the cassettes then targets that branch.

Chapter 06 is long and costs real money, so its recording has safeguards. Run the workflow with **smoke** first: a few episodes of every scenario on every model, under one dollar, written to an artifact instead of the repository, then replayed and audited the way the tests will, with a projection of what the full recording costs. The full run stops itself at **budget** and at signs of a broken run: answers cut off at `max_tokens` or refused, a client error (HTTP 4xx), repeated server errors, a job that raises. Everything recorded until then is pushed to a branch `fixtures/06-partial-<run>`; running the workflow again from the original branch with **continue_from** set to that branch continues where it stopped, with the current code, and pays nothing twice.

The workflow records the cassettes, executes the chapter's notebooks again, runs the tests and opens a pull request `Real cassettes for chapter NN`. Its CI is started by the workflow itself, because pull requests opened by `GITHUB_TOKEN` start no CI on their own. Before merging, check that the numbers in the notebook text still match the new outputs; plots and captions update themselves, prose does not.

## How keys stay out of the repository

- Cassettes store the URL, the request body (or, from chapter 02 on, its SHA-256 digest) and the response, never request headers. Anthropic, OpenAI and Gemini all receive the key in a header (`x-api-key`, `Authorization`, `x-goog-api-key`), so it never reaches a cassette.
- `scripts/scan_secrets.py` runs after every recording in the workflow. It looks for the exact key values from the environment and for known key formats and header names in the cassettes, the executed notebooks and the test log, and stops the workflow before anything is committed. It prints file names only, never the secret.
- GitHub masks secret values in workflow logs. The keys are passed only to the two steps that need them.
- The checkpoint test `test_fixtures_contain_no_secrets` and the `gitleaks` pre-commit hook check the same again.
