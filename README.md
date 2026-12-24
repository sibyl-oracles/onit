# OnIt

*OnIt* — the AI is working on the given task and will deliver the results shortly.

OnIt is an agent harness: it hands a language model a set of tools — shell, file
editing, web search, weather, search over your own documents — a working directory,
and a memory of what it has already done, then runs the loop until the task is
finished. The same agent is reachable from a terminal, a browser, or a native
macOS app — one `pip install` covers the first two, one build script adds the
third (Xcode required).

## Quick Start (~10 minutes)

Install, point OnIt at a model, run. Steps 2 and 3 take two minutes; step 1 is the
rest of the clock. The one install covers the text UI *and* the web UI — both are
below. A native macOS app is one build script more (step 3).

### 1. Install

Python **3.10–3.12** (3.12 recommended), in its own environment, using
[`uv`](https://docs.astral.sh/uv/):

```bash
# one-time: install uv (macOS/Linux) — skip if `uv --version` already works
curl -LsSf https://astral.sh/uv/install.sh | sh

# from anywhere: clone the repo, then move into the repo folder
git clone https://github.com/sibyl-oracles/onit.git
cd onit

# everything below runs inside the repo folder (where pyproject.toml lives)
uv venv --python 3.12
source .venv/bin/activate
uv pip install -U -e '.[all]'
```

Install from source, not the PyPI wheel, which lags.

<details>
<summary>Prefer <code>conda</code>?</summary>

Same steps in a conda environment:

```bash
# skip this if `conda --version` already works

# from anywhere: clone the repo, then move into the repo folder
git clone https://github.com/sibyl-oracles/onit.git
cd onit

# everything below runs inside the repo folder (where pyproject.toml lives)
conda create -n onit python=3.12 -y
conda activate onit
pip install -U --upgrade-strategy eager -e '.[all]'
```

</details>

### 2. Point OnIt at a model

Any OpenAI-compatible endpoint. Two hosted options, no hardware needed — pick one:

```bash
# Ollama cloud — free tier
export OLLAMA_API_KEY=...                                  # key from ollama.com
onit --host https://ollama.com --model glm-5.3:cloud

# Optional: Tavily as the first web-search tier (free 1,000 credits/mo)
export TAVILY_API_KEY=...                                  # key from app.tavily.com

# OpenRouter — one key, many models, paid per token
export OPENROUTER_API_KEY=...                              # key from openrouter.ai
onit --host https://openrouter.ai/api/v1 --model google/gemini-2.5-pro
```

The model must support **tool calling** — OnIt acts through tools, so a model
without them will talk but not act. Prefer your own hardware? Local Ollama needs no
key: `ollama pull qwen3:30b`, then `onit --host http://localhost:11434/v1 --model qwen3:30b`.
vLLM, SGLang, and MLX work the same way — [docs/RUN_A_MODEL_SERVER.md](docs/RUN_A_MODEL_SERVER.md).

To make it stick, `onit setup` walks through URL, key, and model once; keys go into
your OS keychain, never into a file. The endpoint prompt takes a number for any of
the built-in presets — `1` local Ollama, `2` vLLM, `3` SGLang, `4` OpenRouter,
`5` Vercel AI Gateway, `6` OpenAI, `7` Claude, `8` Ollama cloud — or a URL of your
own. Point OnIt at as many of them as you like: a `serving.endpoints` list ranks
them, and requests fail over down the list when one is down.

`onit doctor --endpoints` smoke-tests every endpoint you know about — the ones in
your config, the presets, and any host with a stored key — with a model listing,
so a dead key or an unreachable server is reported once, here, instead of mid-task.

### 3. Run

Check the install first:

```bash
onit --version    # 0.1.5
```

**Text UI** — the agent in your terminal:

```bash
onit
```

Tools start automatically, the agent works out of the data path (`~/sandbox`
unless you set another with `onit setup --data-path <dir>`), and `\bye` leaves.
Run `onit` again and the conversation picks up where it left off. Give the
session a name to find it later: `onit --session "trip planning"`.

**Web UI** — the same agent, same sessions, in the browser:

```bash
onit serve web --no-login     # trusted network (LAN, localhost)
```

Then open <http://localhost:9000>. There is no build step: the interface ships as
static files inside the package you just installed. For anything reachable beyond
your machine, add Google login (~5 minutes): create an OAuth client at
[console.cloud.google.com](https://console.cloud.google.com/) → *APIs & Services*
→ *Credentials*, add `http://localhost:9000/auth/callback` as an authorized
redirect URI (a mismatch there is the classic `Error 400: redirect_uri_mismatch`),
then set `GOOGLE_CLIENT_ID` and `GOOGLE_CLIENT_SECRET`. For a public server you
also need HTTPS — the full path, including Docker Compose and reverse proxy, is
in [docs/DEPLOYMENT_WEB.md](docs/DEPLOYMENT_WEB.md), with session isolation and
command approvals in [docs/ISOLATION.md](docs/ISOLATION.md) and
[docs/WEB_AUTHENTICATION.md](docs/WEB_AUTHENTICATION.md).

**macOS app** — the same agent in a native window. Xcode 15+ is the one
prerequisite pip cannot install (`xcodebuild -version` to check); after that it
is one script:

```bash
cd apps/macos
./Scripts/build.sh --run     # builds (~10 s), then launches OnIt.app
```

No Xcode project needed. On first launch the app finds a Python that can import
`onit`, starts the harness on a free port, and shows the session list and the
transcript. Build variants, `--bundle-harness`, and troubleshooting live in
[apps/macos/README.md](apps/macos/README.md).

## Four things to try

### 1. Ask questions over your local documents

Drop PDFs, notes, or reports into a folder and ask. OnIt indexes them (BM25 +
embeddings) and cites the file and section it answered from — no web round trip,
nothing leaves the machine.

```text
> What does our refund policy say about annual plans? Check ~/docs/policies/

◆ search    indexing 14 documents in ~/docs/policies/
◆ search    "refund policy annual plans" → 3 hits, top: policies/billing.pdf
◆ read      policies/billing.pdf, section 4.2
Annual plans are refundable pro rata within the first 60 days only
(section 4.2 of policies/billing.pdf). Monthly plans have no such window.
```

Works on PDF, DOCX, XLSX, CSV, and Markdown. See [docs/LOCAL_SEARCH.md](docs/LOCAL_SEARCH.md).

### 2. Build a web application from scratch

Describe the app. OnIt scaffolds it, writes and runs the tests, fixes what fails,
and commits — iterating until the test suite is green.

```text
> build a URL shortener in Flask: POST /shorten returns a code,
  GET /<code> redirects, SQLite storage, pytest tests, then commit

◆ write     app.py, templates/, tests/test_app.py
◆ bash      pytest -q → 1 failed: redirect returns 200, expected 302
◆ edit      app.py — redirect(..., 302)
◆ bash      pytest -q → 6 passed
◆ bash      git init && git commit -m "URL shortener: shorten + redirect"
Done. app.py + tests, all green, committed.
```

Add a GitHub token (below) and the same session can push, open PRs, and fix CI.

### 3. Run an automated security audit on a server

Point OnIt at a host you administer and let it sweep: exposed services, weak
configs, stale packages, world-writable paths — with every command it runs shown
and approval-gated.

```text
> security audit this server: open ports, outdated packages,
  weak SSH settings, world-writable files. Write findings to audit.md

◆ bash      ss -tlnp → 0.0.0.0:6379 (Redis, no auth)
◆ bash      apt list --upgradable → 11 packages, incl. openssl
◆ bash      grep -E 'PermitRootLogin|PasswordAuth' /etc/ssh/sshd_config
◆ write     audit.md — 3 critical, 4 high, 2 low, with fixes
Redis is reachable from all interfaces without a password — bind it to
127.0.0.1 or enable ACLs (audit.md, finding 1 of 9).
```

Run it on a schedule with `onit serve loop "re-audit and diff against audit.md" --period 86400`.

### 4. Have it read the answer aloud

OnIt ships a local text-to-speech tool (Kokoro, offline, no API key, included
in `.[all]`). Ask in plain language:

```text
> summarize your last answer in two sentences and read it aloud

◆ speak     Kokoro (af_heart) → answer.wav (11 s)
```

Weights (~330 MB) download once on first use. The web UI has a speaker toggle
for the same thing; `ONIT_DISABLE_TTS=1` removes the tool.

## Memory: the agent remembers between sessions

OnIt can keep what it learns across sessions in a **memory wiki** — linked
pages written and maintained by a background *dreaming* pass. The loop is:

1. **Record** — sessions write findings to a per-session note store.
2. **Dream** — when the agent is idle, a consolidation pass reads recent
   session transcripts, extracts what they *established*, verifies each fact
   against the transcript, reconciles it with the pages (correct wrong notes,
   prune stale ones, resolve contradictions), and writes the wiki. One writer
   per store, running exactly when nothing else is; a task arriving mid-dream
   preempts the pass.
3. **Recall** — later sessions get a `wiki_search` tool that queries the wiki
   before re-deriving answers from scratch.

Two guards keep memory honest:

- **Operational facts are never recorded.** A pass drops candidates that
  narrate actions on the environment ("pushed to origin/main", "restarted the
  server") — those are session state, not knowledge.
- **The feature is gated behind measurement.** Memory is **off by default**
  (`learn.memory.enabled`, or `ONIT_MEMORY_ENABLED`); it flips on only after
  a clean A/B gate shows a positive effect. `onit eval --wiki-ab` runs the
  gate itself: two arms at the same autonomy level, differing only in the
  wiki's master switch, seeded identically, with coverage tripwires and a
  verdict that names what it measured.

Enable it with:

```yaml
learn:
  memory:
    enabled: true
```

The store lives under `learn.memory.path` (default: beside the learned
store). Inspect it by hand: `onit learn --memory` shows the pages and what
the last pass changed; `onit learn --dream` runs one consolidation pass now.
Design and measurement history: [docs/MEMORY_PLAN.md](docs/MEMORY_PLAN.md).

## API keys

| Key | Needed for | Priority |
| --- | --- | --- |
| `GITHUB_TOKEN` | Automated git workflows — clone, commit, push, PRs, CI fixes | Important |
| `OLLAMA_API_KEY` | Ollama cloud models + web search | Core |
| `TAVILY_API_KEY` | Web search — optional first tier, tried before Ollama | Optional — free 1,000 credits/mo |
| `OPENROUTER_API_KEY` | OpenRouter models | Core (alternative to Ollama) |
| `OPENWEATHER_API_KEY` | Weather tool | Optional — free anyway |
| `HF_TOKEN` | HuggingFace-hosted endpoints; downloading gated models/datasets during training | Needed for HF endpoints |

HuggingFace: create a token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
(read scope is enough for gated downloads; inference needs the appropriate
fine-grained permission), then set it one of three ways — OnIt resolves it
through `get_secret("huggingface_token")`, which checks in this order:

1. **Environment variable** (checked first):
   ```bash
   export HF_TOKEN="hf_..."   # add to ~/.zshrc to make it stick
   ```
2. **OS keychain** via `onit setup` → *HuggingFace token* (no env var needed
   on future launches).
3. **Plaintext fallback**, headless machines only: put the token in
   `~/.onit/secrets.yaml` and launch with `ONIT_ALLOW_FILE_SECRETS=1`
   (off by default; stores the token unencrypted).

It is only required when your serving endpoint is `huggingface.co` /
`router.huggingface.co`, or when a training job needs to download gated
models or datasets — local serving (e.g. Ollama) does not use it.

GitHub: create a token at [github.com/settings/tokens](https://github.com/settings/tokens)
(repo scope), then `onit setup` → *GitHub access token* (stored in the OS keychain).
A typical delegation once it's stored:

```text
> clone github.com/sibyl-oracles/onit, fix the typo in README line 12,
  commit as "docs: fix typo", and push

◆ bash     git clone https://github.com/sibyl-oracles/onit.git
◆ bash     edit + git commit -m "docs: fix typo"
◆ bash     git push origin main
Pushed to main.
```

## Inside a session

Lines starting with `\` are answered by OnIt itself: `\help` (the list),
`\setup` (endpoints, keys and paths in use), `\doctor` (live self-check —
servers, tools, prompts, endpoint; `\doctor deep` adds a real model turn),
`\rate up` (rate the newest answer — the strongest outcome signal there is),
`\model <name>` (switch model), `\host add <url>` (add an endpoint to the
rotation), `\key`, `\save`, `\rename <name>`, `\bye`. Everything else goes to
the model, which works until the task is done — each tool call is shown as it
runs.

## Sessions: save and come back

A session takes its name from its first message, or from the name you give
`--session`. Naming an existing session resumes it instead of making a
duplicate — one flag does both:

```bash
onit --session "chapter 3"   # start or resume "chapter 3"
onit --session               # same, but OnIt picks the name
onit sessions                # list sessions; # is the handle
```

Come back later by name or row number:

```bash
onit --session "chapter 3"   # resume by name
onit --session 2             # ...or by row number from `onit sessions`
onit rename 2 "ch3 draft"    # rename row 2
onit sessions --delete 2     # delete row 2, a range (20-32), or by name
onit sessions --delete 20-32
```

Housekeeping — `onit sessions --help` has the full list:

```bash
onit sessions --combine 2 3 --into 2   # merge sessions; extras are deleted
onit sessions --delete-empty           # drop sessions that were never used
```

Delete by anything you have: `onit sessions --delete 2` (row), `--delete 20-32`
(range), `--delete "chapter 3"` (name).

## Other front ends

| | |
|---|---|
| `onit serve web` | Browser chat UI — [Quick Start §3](#3-run) |
| `apps/macos` | Native macOS app — [its README](apps/macos/README.md) |
| `onit serve loop "task" --period 60` | Repeat a task on a timer |
| `onit --container` | Hardened Docker container ([docs/DOCKER.md](docs/DOCKER.md)) |

The A2A server and the Telegram and Viber gateways were removed from the
tree in 0.1.5. They are still in git history (before commit `legacy` was
deleted) for anyone who wants to revive them; nothing in `onit/` referenced
them, and their tests lived apart from the suite.

## Documentation

[CLI](docs/CLI.md) · [Configuration](docs/CONFIGURATION.md) · [Tools](docs/TOOLS.md) ·
[macOS app](apps/macos/README.md) ·
[Local document search](docs/LOCAL_SEARCH.md) · [Run a Model Server](docs/RUN_A_MODEL_SERVER.md) ·
[Model Serving](docs/MODEL_SERVING.md) · [Web deployment](docs/DEPLOYMENT_WEB.md) ·
[HTTPS](docs/HTTPS_DEPLOYMENT.md) · [Isolation](docs/ISOLATION.md) ·
[Web authentication](docs/WEB_AUTHENTICATION.md) · [Docker](docs/DOCKER.md) ·
[Architecture](docs/ARCHITECTURE.md) · [Testing](docs/TESTING.md) · [Memory plan](docs/MEMORY_PLAN.md) · [Benchmarks](benchmarks/README.md)

## Size

| Category | Files | Lines |
|---|---|---|
| **Production code** (`onit/`, excl. tests) | 85 `.py` | **55,031** |
| Frontend (`onit/ui/static/`, excl. vendor) | 8 | 3,421 |
| Prompt templates + configs (YAML) | 6 | 519 |
| **Test suites** (`onit/test/`, `benchmarks/test_*`) | 81 `.py` | 50,861 |
| Benchmarks (non-test) | 14 `.py` | 1,853 |
| Docs (`docs/`, README, RELEASE) | 29 `.md` | 9,915 |
| **Total Python** (all `.py`, excl. `__pycache__`) | 163 | **105,363** |

Production code by module: `model` 11,998 · `mcp` 11,990 · `learn` 11,383 · `ui` 9,014 · `onit.py` 2,963 · `cli.py` 2,660 · `setup.py` 1,211 · `type` 969 · `lib` 921 · `sessions.py` 768 · `container_launcher.py` 575 · `__init__.py` 30.

*Recompute:* `find onit -name '*.py' -not -path '*/__pycache__/*' -not -path 'onit/test/*' -exec cat {} + | wc -l`

## License

Apache License 2.0. See [LICENSE](LICENSE) for details.
