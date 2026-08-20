# Agent Orchestration System

A multi-agent orchestration platform where a **Supervisor** agent decomposes complex requests, delegates subtasks to **specialist** agents with their own tools, has a **Reviewer** validate the results, and (eventually) escalates to a human when confidence is low or a task is sensitive — with persistent memory across runs and full observability into every decision.

Built as a portfolio/learning project to demonstrate real multi-agent architecture: tool use, structured planning, human-in-the-loop escalation, and long-term memory — not a single-agent chatbot demo.

## Status

This project is being built in 6 phases. **Phases 1, 2, and 3 are functional**; everything after that is still ahead.

| Phase | What it covers | Status |
|---|---|---|
| 1. Agent architecture | Supervisor / Specialists / Reviewer hierarchy, task decomposition, tool registry, LangGraph state machine with conditional edges | ✅ Working end-to-end on both `MockLLM` and a real LLM; hardened against real-LLM failure modes (hallucinated specs, language drift, thin search results) found through testing |
| 2. Memory | Redis working memory, ChromaDB long-term memory, memory-informed planning, importance scoring / consolidation / expiration, dashboard, delete-user data | ✅ Working (dashboard and delete-user are CLI scripts, not a web UI yet) |
| 3. Human-in-the-loop | Approval queue, review UI, granular approval levels | ✅ All 5 escalation triggers wired, the run genuinely pauses (LangGraph `interrupt()`), 4 granular approval levels (notify / approve_action / approve_plan / take_over) actually change what happens on resume, and a real cross-process queue exists (`scripts/review_queue.py`, persistent `SqliteSaver`). Confirmed live against real LangGraph for approve_action, approve_plan (approve), and take_over — see caveats for the two remaining untested paths and two real bugs found + fixed during this testing. Review interface is a CLI, not a web UI — same pattern as Phase 2's dashboard/delete scripts |
| 4. Observability | Tracing, cost tracking, trace explorer UI, replay | 🟡 Basic in-memory tool-call logging only |
| 5. Integration & testing | Docker Compose, end-to-end tests, demo script | ⬜ Not started |
| 6. Polish | Demo recording, narrative, architecture diagram | ⬜ Not started |

You can run the current pipeline today — see [Getting started](#getting-started) below. It runs against a deterministic mock LLM by default, so no API key is required to see it work.

## Architecture

Three layers, wired together as a LangGraph state machine:

```mermaid
flowchart TD
    User([User request]) --> Plan[Supervisor: create_plan]
    Plan -->|low confidence, or sensitive operation| Escalate[["Escalate: interrupt() pauses here"]]
    Plan -->|confidence OK, not sensitive| Research[Researcher]
    Research -->|failed, retry, capped| Research
    Research -->|gave up after cap| Escalate
    Research -->|ok| Analyze[Analyst]
    Analyze -->|failed, retry, capped| Analyze
    Analyze -->|gave up after cap| Escalate
    Analyze -->|ok| Code[CodeExecutor]
    Code -->|failed, retry, capped| Code
    Code -->|gave up after cap| Escalate
    Code -->|ok| Write[Writer]
    Write -->|failed, retry, capped| Write
    Write -->|gave up after cap| Escalate
    Write -->|ok| Review[Reviewer]
    Review -->|ordinary rejection, capped retries| Write
    Review -->|unverified claims, quality too low, or --review| Escalate
    Review -->|approved| Consolidate[Consolidate: save to long-term memory]
    Consolidate --> Done([Final output])
    Escalate -->|approve_plan: rejected| Done
    Escalate -->|approve_action: approved| Consolidate
    Escalate -->|approve_action: rejected -- redo| Write
    Escalate -.->|approve_plan: approved, or take_over: answer given| Research
```

(The dashed edge is illustrative — it actually resumes into whichever specialist is next ready, or `Review`, via the same dynamic scheduler a normal success would use, not always `Research` specifically. `notify` isn't shown separately — it's treated the same as an approval at whichever phase it fired in.)

- **Supervisor** (`src/agents/Supervisor.py`) — the only agent that plans. Turns a request into an `ExecutionPlan`: an ordered list of subtasks, each with a description, an assigned specialist, dependencies, an expected output format, and an estimated complexity, plus `confidence` and (new) `involves_sensitive_operations`/`sensitivity_reason` — the Supervisor's own judgment on whether the request touches money, data deletion, external communications, or anything irreversible. Forced into that exact shape via structured output (Pydantic schemas in `src/schemas/models.py`). Note: no agent in this codebase has a persistent system prompt or any standing awareness of the project's own mechanisms (memory, retries, escalation) — every prompt is built fresh per call from just what that method needs. `SENSITIVE_OPS_INSTRUCTION` is the one exception: it's plain text telling the Supervisor about a concept (sensitivity) that exists purely for the system's benefit, not the task's.
- **Specialists** — each owns one domain and only handles subtasks assigned to it:
  - `Researcher` — gathers background info via `web_search` (title/url/snippet only), then `fetch_page` on the top 2 results to pull real page content — snippets alone weren't enough to answer accurately, see caveats below.
  - `Analyst` — analyzes upstream findings.
  - `CodeExecutor` — writes and runs a short Python snippet (via the `run_code` tool, sandboxed-ish — see caveat below).
  - `Writer` — synthesizes everything into a final piece of writing (can persist it via the `write_text` tool).
- **Reviewer** (`src/agents/Reviewer.py`) — judges the Writer's output on two independent axes: `approved` (quality/format — send back for a rewrite if it fails) and `needs_human_verification` (does it state prices/specs/dates/stats without citing a source — escalate regardless of how well-written it is). `quality_score` is 0.0-1.0, same scale/convention as the Supervisor's `confidence` — both communicated to the LLM via a Pydantic `Field(description=...)` on the schema itself (`src/schemas/models.py`), not just a prompt instruction, since that's what actually reaches the model through `with_structured_output`.

All tool calls go through a central **Tool Registry** (`src/tools/registry.py` + `src/tools/setup.py`), which enforces who's allowed to call what, applies a per-tool rate limit, and logs every invocation (inputs, output, latency, success/failure).

The LangGraph state machine (`src/graph/graph.py`) is what turns these agents into an actual pipeline. It's built around one shared state object, `AgentState` (`src/schemas/models.py`), which every node reads from and writes back to. Execution order between the four specialists isn't fixed — after "plan" and after each specialist finishes, `_next_ready_specialist` picks whichever pending subtask has all its `depends_on` already satisfied in `state.outputs`, so the actual run order follows what the Supervisor's plan declared, not a hardcoded sequence (the diagram below shows the typical order; it's not the only possible one).

**Escalation triggers (Phase 3), five total** — each is detected by whichever node first has enough information to know it fired, which then sets `AgentState.escalation_reason` directly (`escalate_node` just reads it, doesn't re-derive it):
1. Low plan confidence (`plan_node`).
2. The plan involves a sensitive operation — money, data deletion, external communications, anything irreversible (`plan_node`, based on the Supervisor's own `involves_sensitive_operations` judgment).
3. A specialist fails `MAX_SPECIALIST_RETRIES` times in a row on the same subtask — used to silently ship a `[gave up...]` placeholder as that subtask's output; now escalates instead.
4. The Reviewer flags `needs_human_verification`, OR `quality_score` falls below `QUALITY_SCORE_ESCALATION_THRESHOLD` — both fire immediately, no retry-then-give-up first, since neither is a "needs a rewrite" problem a retry loop would fix.
5. `AgentState.force_human_review` — a deterministic flag set by the caller (e.g. `run_demo.py --review`), not inferred by any LLM; a human explicitly asked to sign off regardless of what the Reviewer decides.

Ordinary per-subtask retry loops (a specialist exception, or the Reviewer's normal `approved=False` rejection) are unchanged — retry up to a cap, then give up and proceed, distinct from the five triggers above.

When a trigger fires, `escalate_node` genuinely pauses the run via LangGraph's `interrupt()` — it doesn't just end it. The graph is compiled with a persistent checkpointer (`SqliteSaver`, writing to `CHECKPOINT_DB_PATH`, keyed on `AgentState.task_id` as `thread_id`; falls back to an in-process `MemorySaver` if `langgraph-checkpoint-sqlite` isn't installed), so a paused run can be resumed with `Command(resume=decision)` — from the same process OR a completely different one — and pick up exactly where it left off.

**Granular approval levels (`ApprovalLevel`, `src/schemas/models.py`)** — assigned by whichever node sets `escalation_reason`. What happens on resume genuinely depends on the level AND on whether a human approved or rejected (`route_after_escalate` + `_is_rejected`, loose matching — anything starting with "reject", or "no"/"deny"/"cancel", counts as a rejection; everything else, including an empty answer, counts as approval):
- `notify` — skip the pause entirely, log and continue automatically (treated the same as an approval below). No trigger defaults to this today (all 5 are treated as real blocking concerns) — implemented so the level exists for whatever future trigger needs it.
- `approve_plan` — pause BEFORE any specialist has run. Default for low confidence and sensitive operations. **Approve** → the plan actually runs now, via the same dynamic scheduler an ordinary run uses. **Reject** → ends; nothing ran, nothing to undo.
- `approve_action` — pause AFTER the whole pipeline already ran once, human reviews the finished output. Default for the Reviewer's three triggers (`needs_human_verification`, low `quality_score`, `--review`). **Approve** → `consolidate`, finishes exactly like an ordinary Reviewer approval (saved to long-term memory). **Reject** → `write`, the SAME capped retry loop an ordinary Reviewer rejection already uses.
- `take_over` — pause, human supplies the missing output directly (not a yes/no — the human IS the output). Default for "a specialist gave up." `route_after_escalate` folds the answer into `state.outputs` and hands off to the normal scheduler, so the pipeline continues from there.

Two ways to resolve a pause:
- **`run_demo.py`**, live, in the same terminal session that triggered it — loops in case a `take_over` resume runs straight into a second, unrelated pause further down the pipeline.
- **`scripts/review_queue.py`**, from a separate process/terminal, any time later — lists every paused `task_id` (by walking the checkpointer for threads with a pending interrupt), lets you inspect one, and resumes it the same way. This only sees runs from OTHER processes if the checkpointer actually persisted to disk (`SqliteSaver`, not the `MemorySaver` fallback).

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
| Human review | LangGraph `interrupt()`/`Command` + `SqliteSaver` + CLI (`run_demo.py`, `review_queue.py`) | Working — falls back to in-process `MemorySaver` if `langgraph-checkpoint-sqlite` isn't installed. A web UI was the original Phase 3 plan; a CLI matches Phase 2's dashboard/delete-script pattern instead |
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

or to force a human-review escalation regardless of what the Reviewer decides:

```bash
python -m scripts.run_demo --review "Write a short report on renewable energy trends"
```

You'll see the generated plan, each specialist's output, the final review, and a tool call log (including a preview of what each tool actually returned) printed to the terminal. If any of the five escalation triggers fires (see [Architecture](#architecture)), the run pauses right there: you'll see a `*** PAUSED FOR HUMAN REVIEW [level] ***` block with the reason, the approval level, and what's been produced so far, then a prompt. For `take_over` specifically, type the actual missing output — the run continues instead of ending.

If you close the terminal (or the run is escalated from a background/scheduled invocation) instead of answering the prompt right there, come back to it later, from a separate process:

```bash
python -m scripts.review_queue                # lists every paused task_id
python -m scripts.review_queue <task_id>       # inspect + resume one
```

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
  run_demo.py         Minimal terminal entry point; handles pauses live
  review_queue.py     CLI review interface -- list/inspect/resume paused runs, any time, any process
  memory_dashboard.py CLI report of what the system remembers about a user
  forget_user.py      CLI delete-all-memories-for-a-user
tests/          (empty — Phase 5)
```

## Known caveats

- `CodeExecutor`'s tool runs code in a plain subprocess with a timeout — it is **not** a real sandbox (no network/filesystem isolation). Don't point it at untrusted input yet.
- The Tool Registry's logs are in-memory only; they reset every run. A persistent backend is Phase 4 work.
- Phase 3's pause/resume mechanism (`interrupt()`/`Command(resume=...)`, `SqliteSaver`, cross-process pickup via `scripts/review_queue.py`) is **confirmed working end-to-end against real LangGraph, live, for all 4 approval levels**: `approve_action` (approve and reject), `approve_plan` (approve -- confirmed the plan genuinely didn't run until approved), and `take_over` (a specialist forced to fail twice via temporary fault injection, then a human-typed answer folded back in and the pipeline continued to a normal finish). Only `approve_plan`'s reject path and `notify` remain untested live (notify has no trigger defaulting to it to test with). Everything here was originally written blind (no network in the dev sandbox to install `langgraph`/`langgraph-checkpoint-sqlite`) and then fixed against real failures found during that testing -- see the bullets below.
- **Found in testing:** this repo folder is OneDrive-synced, and `SqliteSaver`'s default WAL journal mode (a `-wal`/`-shm` file pair needing real cross-process file locking) doesn't play well with that -- a second connection got `disk I/O error` trying to read it. Fixed by forcing `PRAGMA journal_mode=DELETE` on connect (single file, no shared memory needed). That PRAGMA itself needs exclusive access, though, so if another connection already has the file open (e.g. `run_demo.py` sitting at a live pause) it's wrapped in a try/except and just proceeds with whatever mode is already active rather than crash `review_queue.py` on startup.
- **Found in testing:** `escalate_node` used to leave `escalation_reason`/`approval_level`/`escalated_subtask_id` set after a resume that continues the run -- every `route_after_*` function checks `escalation_reason` first, so the very next node (even an ordinary success) immediately re-escalated with the SAME stale reason. Confirmed live: a one-subtask `approve_plan` run needed 3 approvals in a row, each reporting the identical original reason, to finish what should've taken 1. Fixed: `escalate_node` now clears all three fields whenever `_escalate_continues(...)` says the run is continuing. That clearing then broke the final report the same way (a run that escalated and then finished normally showed `*** NEEDED HUMAN INPUT: None ***`) -- fixed with a second field, `AgentState.escalation_history` (append-only, never cleared, never read by any routing function), which `run_demo.py`'s final summary uses instead.
- `notify` (the fourth `ApprovalLevel`) has no trigger that defaults to it today — implemented for completeness, not exercised by anything yet.
- `route_after_escalate`'s `take_over` continuation assumes the human's replacement output is good enough to build on — nothing re-validates it (no Reviewer pass on a taken-over subtask specifically) before the pipeline keeps going with it.
- The "Deserializing unregistered type" warnings LangGraph prints for every checkpoint read (our custom Pydantic models/Enums aren't natively msgpack-serializable) are filtered out in `graph.py` by matching on message content, not by the "proper" fix the warning itself suggests (`allowed_msgpack_modules`) -- that API wasn't verified against the actual installed package. If a future `langgraph-checkpoint` version changes how it emits this, the filter may stop matching and the warnings could come back.
- `involves_sensitive_operations` is the Supervisor's own (LLM) judgment call, same caveat as `needs_human_verification` below — a heuristic, not a guarantee. It's also plan-level, not per-subtask, so a plan mixing one sensitive subtask with three ordinary ones escalates the whole plan.
- ChromaDB's default embedding model downloads on first use, so the very first run needs internet even under `MockLLM`. After that it's cached locally.
- Consolidation and expiration (`src/memory/management.py`) don't run automatically — call them yourself; running them after every task would be needlessly expensive.
- `importance_score()` is a hand-picked heuristic (recency + retrieval count), not a learned score — expect to retune the weights once there's real usage data.
- `Analyst` has no real market/pricing data source — its `database_query` call always hits a small local test table, unrelated to whatever the subtask is actually about. Its prompt now tells it to say so instead of inventing numbers, but that's an honesty fix, not a real fix; a genuine market-data tool is still missing.
- `needs_human_verification` is the Reviewer's own (LLM) judgment call about whether a claim looks cited — it's a heuristic flag, not real fact-checking. It caught a hallucinated GPU spec sheet in testing, but it can miss things or over-flag.
- `fetch_page` (Researcher) is a static fetch — no JavaScript execution. Confirmed by testing against a real product page: plain-text facts in the page body come through fine, but content that only renders client-side (interactive comparison widgets, etc.) doesn't.
- Real-page navigation menus (confirmed against nvidia.com in testing) can be big enough to eat the entire truncation budget before any real sentence shows up. `_strip_navigation_noise` (Researcher.py) filters lines with UI-chrome keywords ("icon", "caret", "accordion"...) or several markdown links back to back, which cut ~53% of the noise out of a reconstructed sample while keeping the real fact — but it's a heuristic, verified against a reconstruction, NOT against MarkItDown's actual output (no internet in the dev sandbox to test that directly). A short real line (e.g. a spec table row) could still get dropped. A dedicated content-extraction library (trafilatura, readability-lxml) would do this properly if the heuristic isn't enough in practice.
- `SubTask.id`/`depends_on` are generated by the LLM (needed so it can express dependencies), and `graph.py` now actually schedules specialists by dependency order instead of a fixed chain (`_next_ready_specialist`). It still assumes at most one subtask per specialist (4 total) — a plan with two "research" subtasks would silently only ever run the first.
