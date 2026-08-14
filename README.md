# Agent Orchestration System

A multi-agent orchestration platform where a **Supervisor** agent decomposes complex requests, delegates subtasks to **specialist** agents with their own tools, has a **Reviewer** validate the results, and (eventually) escalates to a human when confidence is low or a task is sensitive — with persistent memory across runs and full observability into every decision.

Built as a portfolio/learning project to demonstrate real multi-agent architecture: tool use, structured planning, human-in-the-loop escalation, and long-term memory — not a single-agent chatbot demo.

## Status

This project is being built in 6 phases. **Phases 1 and 2 are functional**; everything after that is still ahead.

| Phase | What it covers | Status |
|---|---|---|
| 1. Agent architecture | Supervisor / Specialists / Reviewer hierarchy, task decomposition, tool registry, LangGraph state machine with conditional edges | ✅ Working end-to-end on both `MockLLM` and a real LLM; hardened against real-LLM failure modes (hallucinated specs, language drift, thin search results) found through testing |
| 2. Memory | Redis working memory, ChromaDB long-term memory, memory-informed planning, importance scoring / consolidation / expiration, dashboard, delete-user data | ✅ Working (dashboard and delete-user are CLI scripts, not a web UI yet) |
| 3. Human-in-the-loop | Approval queue, review UI, granular approval levels | 🟡 Escalation branch stubbed in the graph; no real queue/UI yet |
| 4. Observability | Tracing, cost tracking, trace explorer UI, replay | 🟡 Basic in-memory tool-call logging only |
| 5. Integration & testing | Docker Compose, end-to-end tests, demo script | ⬜ Not started |
| 6. Polish | Demo recording, narrative, architecture diagram | ⬜ Not started |

You can run the current pipeline today — see [Getting started](#getting-started) below. It runs against a deterministic mock LLM by default, so no API key is required to see it work.

## Architecture

Three layers, wired together as a LangGraph state machine:

```mermaid
flowchart TD
    User([User request]) --> Plan[Supervisor: create_plan]
    Plan -->|confidence < 0.5| Escalate[[Escalate to human — stub]]
    Plan -->|confidence OK| Research[Researcher]
    Research -->|failed, retry| Research
    Research -->|ok| Analyze[Analyst]
    Analyze -->|failed, retry| Analyze
    Analyze -->|ok| Code[CodeExecutor]
    Code -->|failed, retry| Code
    Code -->|ok| Write[Writer]
    Write -->|failed, retry| Write
    Write -->|ok| Review[Reviewer]
    Review -->|rejected, capped retries| Write
    Review -->|unverified factual claims| Escalate
    Review -->|approved| Consolidate[Consolidate: save to long-term memory]
    Consolidate --> Done([Final output])
    Escalate --> Done
```

- **Supervisor** (`src/agents/Supervisor.py`) — the only agent that plans. Turns a request into an `ExecutionPlan`: an ordered list of subtasks, each with a description, an assigned specialist, dependencies, an expected output format, and an estimated complexity. Forced into that exact shape via structured output (Pydantic schemas in `src/schemas/models.py`).
- **Specialists** — each owns one domain and only handles subtasks assigned to it:
  - `Researcher` — gathers background info via `web_search` (title/url/snippet only), then `fetch_page` on the top 2 results to pull real page content — snippets alone weren't enough to answer accurately, see caveats below.
  - `Analyst` — analyzes upstream findings.
  - `CodeExecutor` — writes and runs a short Python snippet (via the `run_code` tool, sandboxed-ish — see caveat below).
  - `Writer` — synthesizes everything into a final piece of writing (can persist it via the `write_text` tool).
- **Reviewer** (`src/agents/Reviewer.py`) — judges the Writer's output on two independent axes: `approved` (quality/format — send back for a rewrite if it fails) and `needs_human_verification` (does it state prices/specs/dates/stats without citing a source — escalate regardless of how well-written it is).

All tool calls go through a central **Tool Registry** (`src/tools/registry.py` + `src/tools/setup.py`), which enforces who's allowed to call what, applies a per-tool rate limit, and logs every invocation (inputs, output, latency, success/failure).

The LangGraph state machine (`src/graph/graph.py`) is what turns these agents into an actual pipeline. It's built around one shared state object, `AgentState` (`src/schemas/models.py`), which every node reads from and writes back to. Execution order between the four specialists isn't fixed — after "plan" and after each specialist finishes, `_next_ready_specialist` picks whichever pending subtask has all its `depends_on` already satisfied in `state.outputs`, so the actual run order follows what the Supervisor's plan declared, not a hardcoded sequence (the diagram below shows the typical order; it's not the only possible one). Four conditional branches are wired in on top of that: escalate on low plan confidence, retry a specialist on failure (capped), loop back to the Writer on a Reviewer rejection (also capped), and escalate (regardless of `approved`) when the Reviewer flags unverified factual claims. `AgentState.escalation_reason` records which of the two escalation triggers fired.

## Memory

Two separate stores, `src/memory/`:

- **Working memory** (`short_term.py`) — scoped to one task (`AgentState.task_id`). The plan, every specialist's output, and any errors get written here as the graph runs, and it's cleared the moment the task ends (approved or escalated). Backed by Redis if `REDIS_URL` is set and reachable; otherwise falls back to an in-process dict automatically, the same way `LLMProvider` falls back to `MockLLM`.
- **Long-term memory** (`long_term.py`) — scoped to a user (`AgentState.user_id`, currently a single shared `"default_user"` since there's no auth yet), persists across tasks. When a task finishes AND the Reviewer approved it, `consolidate_node` embeds a short summary (request, specialists used, tools called, outcome) into ChromaDB — a run that was never reviewed (no "writing" subtask) or got escalated/rejected is deliberately NOT remembered, so unverified content can't get reinforced as "this approach worked" for future planning. Before planning a *new* task, the Supervisor queries it for similar past tasks and folds the results into the planning prompt (`Supervisor._build_memory_context`, with an explicit "answer in the request's language" instruction so an English-language memory summary can't flip a non-English plan). Runs embedded (no server needed), persisted to `CHROMA_PERSIST_DIR`.

`src/memory/management.py` adds importance scoring (recency + how often a memory gets retrieved), consolidation (merges near-duplicate memories), and expiration (drops old, rarely-used ones). Neither the guideline's "dashboard" nor "delete endpoint" have a web UI yet (no server exists in this project) — they're two small scripts instead:

```bash
python -m scripts.memory_dashboard [user_id]   # what the system remembers
python -m scripts.forget_user <user_id>        # delete everything for a user
```

Both long-term memory and its management degrade to no-ops if `chromadb` isn't installed, matching the pattern already used for optional tools like `serpapi`.

## Tech stack

| Component | Tool | Notes |
|---|---|---|
| Language | Python 3.11+ | |
| Orchestration | LangGraph | State machine wiring all agents together |
| LLM providers | Anthropic / OpenAI | Selected automatically if a key is present (`src/llm/provider.py`); falls back to a deterministic `MockLLM` otherwise |
| Schemas | Pydantic | `ExecutionPlan`, `SubTask`, `ReviewResult`, `AgentState` |
| Tools | Custom registry | Web search, file read/write, sandboxed(-ish) code execution |
| Memory | Redis + ChromaDB | Working — Redis falls back to an in-process dict if unset/unreachable |
| Human review | Streamlit / React | Planned — Phase 3 |
| Containerization | Docker Compose | Planned — Phase 5 |

## Getting started

```bash
git clone <this-repo>
cd agent-orchestration-system

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS/Linux

pip install -r requirements.txt
copy .env.example .env         # Windows: copy | macOS/Linux: cp
```

No API key is required to try it — leaving `.env` untouched runs everything on `MockLLM`. To use a real model instead, drop an `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` into `.env` and set `USE_MOCK=false`.

Run the pipeline:

```bash
python -m scripts.run_demo "Write a short report on renewable energy trends"
```

or with no arguments, to be prompted for the request interactively:

```bash
python -m scripts.run_demo
```

You'll see the generated plan, each specialist's output, the final review, and a tool call log (including a preview of what each tool actually returned) printed to the terminal. If the Reviewer flags unverified claims or the plan's confidence is too low, you'll see an `*** ESCALATED ***` message instead of a delivered result — see [Known caveats](#known-caveats) for why that's a stub today.

## Project structure

```
src/
  agents/       Supervisor, Researcher, Analyst, CodeExecutor, Writer, Reviewer
  graph/        LangGraph wiring: nodes, edges, conditional routing
  llm/          MockLLM + the provider that picks mock vs. a real model
  memory/       Working memory (Redis/fallback) + long-term memory (ChromaDB) + management
  schemas/      Pydantic models shared across the whole system
  tools/        Web search, file I/O, code execution, and the registry gating all of them
scripts/
  run_demo.py         Minimal terminal entry point
  memory_dashboard.py CLI report of what the system remembers about a user
  forget_user.py      CLI delete-all-memories-for-a-user
tests/          (empty — Phase 5)
```

## Known caveats

- `CodeExecutor`'s tool runs code in a plain subprocess with a timeout — it is **not** a real sandbox (no network/filesystem isolation). Don't point it at untrusted input yet.
- The Tool Registry's logs are in-memory only; they reset every run. A persistent backend is Phase 4 work.
- The human-escalation branch is a stub — it flags `escalated=True` and ends the run. No approval queue or UI exists yet (Phase 3).
- ChromaDB's default embedding model downloads on first use, so the very first run needs internet even under `MockLLM`. After that it's cached locally.
- Consolidation and expiration (`src/memory/management.py`) don't run automatically — call them yourself; running them after every task would be needlessly expensive.
- `importance_score()` is a hand-picked heuristic (recency + retrieval count), not a learned score — expect to retune the weights once there's real usage data.
- `Analyst` has no real market/pricing data source — its `database_query` call always hits a small local test table, unrelated to whatever the subtask is actually about. Its prompt now tells it to say so instead of inventing numbers, but that's an honesty fix, not a real fix; a genuine market-data tool is still missing.
- `needs_human_verification` is the Reviewer's own (LLM) judgment call about whether a claim looks cited — it's a heuristic flag, not real fact-checking. It caught a hallucinated GPU spec sheet in testing, but it can miss things or over-flag.
- `fetch_page` (Researcher) is a static fetch — no JavaScript execution. Confirmed by testing against a real product page: plain-text facts in the page body come through fine, but content that only renders client-side (interactive comparison widgets, etc.) doesn't.
- Real-page navigation menus (confirmed against nvidia.com in testing) can be big enough to eat the entire truncation budget before any real sentence shows up. `_strip_navigation_noise` (Researcher.py) filters lines with UI-chrome keywords ("icon", "caret", "accordion"...) or several markdown links back to back, which cut ~53% of the noise out of a reconstructed sample while keeping the real fact — but it's a heuristic, verified against a reconstruction, NOT against MarkItDown's actual output (no internet in the dev sandbox to test that directly). A short real line (e.g. a spec table row) could still get dropped. A dedicated content-extraction library (trafilatura, readability-lxml) would do this properly if the heuristic isn't enough in practice.
- `SubTask.id`/`depends_on` are generated by the LLM (needed so it can express dependencies), and `graph.py` now actually schedules specialists by dependency order instead of a fixed chain (`_next_ready_specialist`). It still assumes at most one subtask per specialist (4 total) — a plan with two "research" subtasks would silently only ever run the first.
