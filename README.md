# 🚨 Multi-Agent Incident Response System

> An autonomous SRE assistant that diagnoses production incidents from logs and
> metrics, retrieves the right remediation via vector search, routes through a
> human-approval gate, and produces an audited incident report — built on
> **LangGraph**, **CrewAI**, and **local LLMs (Ollama)**, with a **LangSmith**
> evaluation harness.

<p align="left">
  <img alt="Python" src="https://img.shields.io/badge/python-3.11-blue">
  <img alt="LangGraph" src="https://img.shields.io/badge/LangGraph-ReAct%20agent-1f6feb">
  <img alt="CrewAI" src="https://img.shields.io/badge/CrewAI-multi--agent-8957e5">
  <img alt="Vector" src="https://img.shields.io/badge/Chroma-RAG%20%2F%20vector%20store-ff7b72">
  <img alt="LangSmith" src="https://img.shields.io/badge/LangSmith-evaluation-2ea043">
  <img alt="LLM" src="https://img.shields.io/badge/LLM-Ollama%20(local%2C%20free)-fb950b">
  <img alt="Tests" src="https://img.shields.io/badge/tests-17%20passing-2ea043">
</p>

---

## Why this project exists

Most "AI agent" demos are a single model with a calculator and a web-search tool.
This project is built to look like a **real production system**: it operates on
realistic logs, metrics, and runbooks; it has **side effects gated behind human
approval**; it is **measured**, not just vibe-checked; and it **degrades
gracefully** when things go wrong.

The domain is **DevOps / SRE incident response** — a workflow with genuine
engineering depth: detect → diagnose → remediate → approve → communicate.

---

## 🎬 What it does (end-to-end)

```
                            ┌──────────────────────────────────────────────┐
   "checkout-service is     │                ORCHESTRATOR                   │
    timing out on        ──▶│   (structured handoffs + conditional routing) │
    payments"               └───────┬───────────────┬───────────────┬──────┘
                                    ▼               ▼               ▼
                          ┌───────────────┐ ┌───────────────┐ ┌───────────────┐
                          │ DIAGNOSTICIAN │ │  REMEDIATOR   │ │ COMMUNICATOR  │
                          │ logs + metrics│ │ runbook (RAG) │ │  incident     │
                          │ → root cause  │ │ → fix + risk  │ │  report       │
                          └───────┬───────┘ └───────┬───────┘ └───────┬───────┘
                                  │                 │                 │
                          Diagnosis{...}     Remediation{...}    IncidentReport{...}
                                                    │
                                          approval_needed?  ──► 🧑 HUMAN REVIEW GATE
                                                                 (blocks customer-
                                                                  impacting fixes)
```

**A real run produced this route:**

```
diagnose → remediate → human_review_gate → rejected_hold → report
status: "HELD: remediation rejected by reviewer"
```

The agent correctly identified `GatewayTimeout`, matched the gateway-timeout
runbook, recognized that restarting pods is customer-impacting, and **refused to
proceed without sign-off**. That safety behavior is the whole point.

---

## 🧩 Architecture & key decisions

| Concern | Choice | Why |
|---|---|---|
| Reasoning loop | **LangGraph** ReAct agent | Fine-grained control of the reason→act loop; streaming + step caps |
| Multi-agent orchestration | **CrewAI** | Higher-level role/task abstraction for specialists |
| Control flow / routing | **Plain Python orchestrator** | CrewAI's sequential process can't branch on content; framework for *execution*, code for *control flow* |
| Long-term memory | **Chroma** vector store (HNSW/ANN) | Semantic retrieval ("payments are hanging" → gateway-timeout runbook) |
| Short-term memory | **LangGraph checkpointer** | Multi-turn conversations keyed by `thread_id` |
| LLM | **Ollama** (`qwen2.5:7b`) | Free, local, private; centralized in `llm.py` so swapping to OpenAI is one line |
| Evaluation | **LangSmith** + local runner | Measure quality; catch regressions; compare prompt/model changes |
| Safety | **Human-in-the-loop gate** | Customer-impacting actions require explicit approval, fully audited |

### Two design principles you'll see throughout
1. **Business logic is separate from any framework.** The three tools are plain,
   tested functions in `src/tools/`. They're wrapped *thinly* for LangChain
   (`src/agent/tools.py`) and for CrewAI (`src/crew/crew_tools.py`). Two agent
   frameworks, one tool core.
2. **Do math in code, not in the LLM.** The metrics tool computes peaks and
   threshold breaches itself and hands the agent conclusions — LLMs are unreliable
   at arithmetic over many numbers.

---

## 🛠️ The three tools

| Tool | Real-world analog | What it does |
|---|---|---|
| `get_logs` | Loki / CloudWatch / Elastic | Filter logs by service, severity, text; caps output to protect the context window |
| `get_metrics` | Prometheus / Timescale | Fetch time-series; **compute** peaks + threshold breaches in code |
| `find_runbook` | Internal runbook KB | **Semantic search** (vector store) over remediation docs |

---

## 🧠 Memory (RAG)

- **Long-term:** runbooks are embedded (`nomic-embed-text`) and stored in Chroma.
  Retrieval is by *meaning*, so a vague report like *"payments are hanging"* finds
  the **gateway-timeout** runbook despite **zero shared keywords** — where naive
  keyword search returns nothing.
- **Short-term:** a LangGraph checkpointer lets follow-ups work without restating
  context (*"which step needs approval?"* → answered from the prior turn).

---

## 📊 Evaluation (the part that proves it works)

A labeled dataset of incident scenarios scored on four dimensions:
**runbook retrieval · evidence coverage · human-approval detection · tool usage.**

```
                     BEFORE    AFTER
high_cpu                0.33  →  1.00   (real fix: added the missing scenario data)
db_pool                 0.75  →  1.00   (evaluator fix: recognized "coordinate with DBA")
OVERALL                 0.771 →  1.000
```

The first run scored **0.77** and pinpointed a retrieval failure. Closing the loop
distinguished a **genuine system improvement** (new data → correct runbook) from an
**evaluator correction** (too-narrow scoring) — and that distinction matters more
than the number going up.

---

## 🔒 Production hardening

- **Structured logging** → console + persistent `logs/agent.log`, each incident
  tagged with a correlation id so the full run is reconstructable for audit.
- **Resilience** → `retry` with exponential backoff for transient failures;
  `run_stage` converts any crash into a structured `AgentError` the orchestrator
  routes on, so the pipeline degrades gracefully instead of dying.
- **Human-review gate** → pluggable approver (`InteractiveApprover` for humans,
  `AutoApprover` for CI). Customer-impacting fixes are **blocked** until approved,
  and every decision is logged with the reviewer's identity.

---

## 🚀 Quickstart

```bash
# 1. Environment (LangGraph/CrewAI need Python 3.10+)
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Local LLM — free, no API key (uses the official Ollama app on macOS)
brew install --cask ollama-app
open -a Ollama
ollama pull qwen2.5:7b          # tool-calling model
ollama pull nomic-embed-text    # embeddings for the vector store

# 3. (optional) LangSmith tracing/eval
cp .env.example .env            # add LANGSMITH_API_KEY
```

### Run it

```bash
# Single ReAct agent (LangGraph) — streams each reasoning/tool step
python -m src.agent.react_agent "checkout-service is failing for customers"

# Multi-turn agent with short-term memory
python -m src.agent.memory_demo

# Full multi-agent incident response (3 agents + routing + logging + human gate)
python -m src.crew.incident_orchestrator "checkout-service is timing out on payments"

# ...non-interactive (safe default: auto-denies customer-impacting fixes)
python -m src.crew.incident_orchestrator --auto "checkout-service is timing out"

# Evaluation
python -m src.eval.run_eval          # local, immediate scores
python -m src.eval.langsmith_eval    # upload traces/scores (needs LangSmith key)

# Tests
python -m pytest -v
```

---

## 📁 Project layout

```
data/
  logs/                  realistic service logs (checkout, recommendation)
  metrics/               time-series metrics with threshold breaches
  runbooks/              remediation docs → embedded into the vector store
src/
  tools/                 the 3 tools as standalone, tested functions
  memory/vector_store.py long-term memory: Chroma RAG over runbooks
  agent/                 LangGraph ReAct agent + short-term memory (Conversation)
  crew/                  CrewAI multi-agent system
    crew_tools.py          CrewAI tool wrappers (BaseTool + arg coercion)
    schemas.py             typed handoff contracts (Diagnosis/Remediation/Report)
    incident_orchestrator.py  3 agents + conditional routing + safety
  eval/                  dataset, evaluators, local + LangSmith runners
  observability/         logging, retry/error-handling, human-review gate
  config.py              central settings (reads .env)
  llm.py                 LLM factory (Ollama local / OpenAI) — one swap point
tests/                   tool isolation tests + Phase 7 resilience/review tests
logs/                    persistent audit log (gitignored)
```

---

## 🧭 How it was built (7 phases)

| Phase | Milestone |
|---|---|
| 1 | Three production-style tools, tested in isolation |
| 2 | ReAct agent (LangGraph) that picks tools autonomously |
| 3 | Memory — short-term conversation + long-term vector store (RAG) |
| 4 | Evaluation harness (local + LangSmith); found a gap, closed the loop |
| 5 | Multi-agent crew (CrewAI): planner + specialists with scoped tools |
| 6 | Third agent + structured handoffs + conditional routing |
| 7 | Logging, error handling, human-in-the-loop approval |

### Engineering stories worth telling
- Made an **unreliable small model behave reliably** through prompt design,
  step ordering, and model choice (3b → 7b) — enabled by centralizing the LLM.
- Hit and fixed **three real CrewAI integration bugs** (strict schemas marking
  optional args required; `@tool` vs `BaseTool` API; the model passing a dict
  where a string was expected → fixed with a Pydantic coercion validator).
- **Structured handoffs** fixed a subtle multi-agent failure where the diagnostician
  passed *symptoms* instead of a *root cause*, causing the wrong runbook to match.

---

## ⚖️ Honest limitations

- Eval scores are on a small dataset — the **methodology** scales, not the literal 1.0.
- Small local models occasionally **fabricate details** (e.g. plausible-looking log
  lines); a production version would validate agent claims against source data.
- The human-review gate is console-based; a real deployment would wire it to Slack
  or PagerDuty.
- At millions of logs/metrics you'd swap backends (Loki/Prometheus) and add
  **hybrid search (BM25 + ANN) with rank fusion** for runbooks — the clean tool
  interfaces make those swaps local.

---

## 🧰 Tech stack

**LangGraph · CrewAI · LangChain · Chroma · Ollama (qwen2.5, nomic-embed-text) ·
LangSmith · Pydantic · pytest · Python 3.11**
