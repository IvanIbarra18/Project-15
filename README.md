# Agent Orchestration System

A multi-agent orchestration platform where a **Supervisor** agent decomposes complex requests, delegates subtasks to **specialist** agents with their own tools, has a **Reviewer** validate the results, and (eventually) escalates to a human when confidence is low or a task is sensitive — with persistent memory across runs and full observability into every decision.

Built as a portfolio/learning project to demonstrate real multi-agent architecture: tool use, structured planning, human-in-the-loop escalation, and long-term memory — not a single-agent chatbot demo.

## Status

This project is being built in 6 phases. **Phase 1 is functional**; everything after it is still ahead.

| Phase | What it covers | Status |
|---|---|---|
| 1. Agent architecture | Supervisor / Specialists / Reviewer hierarchy, task decomposition, tool registry, LangGraph state machine with conditional edges | ✅ Working end-to-end (on a mock LLM) |
| 2. Memory | Redis working memory, ChromaDB long-term memory, memory-informed planning | ⬜ Not started |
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
    Review -->|approved| Done([Final output])
    Escalate --> Done
```

- **Supervisor** (`src/agents/Supervisor.py`) — the only agent that plans. Turns a request into an `ExecutionPlan`: an ordered list of subtasks, each with a description, an assigned specialist, dependencies, an expected output format, and an estimated complexity. Forced into that exact shape via structured output (Pydantic schemas in `src/schemas/models.py`).
- **Specialists** — each owns one domain and only handles subtasks assigned to it:
  - `Researcher` — gathers background info (via the `web_search` tool).
  - `Analyst` — analyzes upstream findings.
  - `CodeExecutor` — writes and runs a short Python snippet (via the `run_code` tool, sandboxed-ish — see caveat below).
  - `Writer` — synthesizes everything into a final piece of writing (can persist it via the `write_text` tool).
- **Reviewer** (`src/agents/Reviewer.py`) — validates the Writer's output and either approves it or sends it back with feedback.

All tool calls go through a central **Tool Registry** (`src/tools/registry.py` + `src/tools/setup.py`), which enforces who's allowed to call what, applies a per-tool rate limit, and logs every invocation (inputs, output, latency, success/failure).

The LangGraph state machine (`src/graph/graph.py`) is what turns these agents into an actual pipeline. It's built around one shared state object, `AgentState` (`src/schemas/models.py`), which every node reads from and writes back to. Three conditional branches are already wired in: escalate on low plan confidence, retry a specialist on failure (capped), and loop back to the Writer on a Reviewer rejection (also capped, so it can't loop forever).

## Tech stack

| Component | Tool | Notes |
|---|---|---|
| Language | Python 3.11+ | |
| Orchestration | LangGraph | State machine wiring all agents together |
| LLM providers | Anthropic / OpenAI | Selected automatically if a key is present (`src/llm/provider.py`); falls back to a deterministic `MockLLM` otherwise |
| Schemas | Pydantic | `ExecutionPlan`, `SubTask`, `ReviewResult`, `AgentState` |
| Tools | Custom registry | Web search, file read/write, sandboxed(-ish) code execution |
| Memory | Redis + ChromaDB | Planned — Phase 2 |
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

You'll see the generated plan, each specialist's output, and the final review printed to the terminal.

## Project structure

```
src/
  agents/       Supervisor, Researcher, Analyst, CodeExecutor, Writer, Reviewer
  graph/        LangGraph wiring: nodes, edges, conditional routing
  llm/          MockLLM + the provider that picks mock vs. a real model
  memory/       (empty — Phase 2)
  schemas/      Pydantic models shared across the whole system
  tools/        Web search, file I/O, code execution, and the registry gating all of them
scripts/
  run_demo.py   Minimal terminal entry point
tests/          (empty — Phase 5)
```

## Known caveats

- `CodeExecutor`'s tool runs code in a plain subprocess with a timeout — it is **not** a real sandbox (no network/filesystem isolation). Don't point it at untrusted input yet.
- The Tool Registry's logs are in-memory only; they reset every run. A persistent backend is Phase 4 work.
- The human-escalation branch is a stub — it flags `escalated=True` and ends the run. No approval queue or UI exists yet (Phase 3).
