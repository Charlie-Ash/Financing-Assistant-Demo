A locally-hosted, multi-agent knowledge assistant built on **Google's Agent-to-Agent (A2A) protocol** and **LangGraph**, running entirely on a single consumer GPU via **vLLM**, or Gemini's API. It is being adapted into a **Traditional Chinese (Taiwan)** sales and financing assistant.

## About

A2ASystem is an orchestrator ("Secretary") that routes each user message to the right specialist agent using vLLM guided/structured decoding, rather than a hand-parsed prompt:

- **Regulation & Policy Agent** (`rag`) — answers questions about Taiwanese financing law (動產擔保交易法, 消費者保護法, 個人資料保護法, 洗錢防制法) and internal policies, citing the exact article (《法規名》第X條) for every claim.
- **Credit Lookup Agent** (`credit_lookup`) — looks up a customer's contracts, payments and late payments in a synthetic SQLite database and summarises them, showing only what the caller's role (`sales` or `credit`) may see, with ID numbers and phones masked. It can also quote what a customer would pay to repay a contract early. It never approves or rejects credit.
- **Loan Calculator Agent** (`loan_calc`) — quotes monthly payments, total interest and 總費用年百分率 for car loans (equal instalments, equal principal, balloon/殘值型, 0% promotions). The LLM only reads the numbers out of the question; every figure is computed by Python, and anything the user didn't state is asked for or listed as an assumption.

Each agent is its own long-running process, and the orchestrator talks to them over the network using the A2A protocol rather than calling them as local functions. All of them generate text through **one shared vLLM server** (see [Architecture](#architecture)).

> **Branch `gemini-backend`:** this branch adds an option to have any agent generate text through **Google's Gemini API** instead of the local vLLM server, chosen per agent in its `.env`. `main` stays local-only. See [Using the Gemini API](#using-the-gemini-api).

This repository is also the codebase behind an ongoing case-study research paper (submitted to **ICS2026**) on incrementally promoting a local multi-agent assistant onto a real networked agent protocol on constrained, single-GPU consumer hardware, and measuring what that promotion actually costs in latency, routing accuracy, and VRAM. See [Project evolution & branches](#project-evolution--branches) below.

## Architecture

One vLLM server process holds the GPU's LLM, and three independent agent processes call it over its OpenAI-compatible HTTP API:

| Process | Role | Entry point | Default address |
|---|---|---|---|
| **LLM server** | The only process that loads an LLM: one Chinese-capable FP8 model, served as `hotai-llm` | `src/llm/serve.py` | `http://0.0.0.0:8000/v1` |
| **Orchestrator** | User-facing REPL; A2A **client**; decides which agent to call and composes the final reply | `src/main.py` | (local, stdin/stdout) |
| **Regulation & Policy Agent** | A2A **server**; answers regulation/policy questions with article citations | `src/tools/ragTool/a2a/a2a_server.py` | `http://0.0.0.0:8001` |
| **Credit Lookup Agent** | A2A **server**; role-filtered customer history lookups | `src/tools/creditLookupTool/a2a/a2a_server.py` | `http://0.0.0.0:8002` |
| **Loan Calculator Agent** | A2A **server**; car-loan payment quotes | `src/tools/loanCalcTool/a2a/a2a_server.py` | `http://0.0.0.0:8003` |

Internally, every agent is its own compiled **LangGraph** graph:

- **Orchestrator** — `decide_tool` (guided-decoding tool routing) → route to the local `default` tool or a discovered remote agent → `generate_response` → `update_memory`.
- **Regulation & Policy Agent** — `extract_query` → `retrieve` (Qdrant vector search for 20 candidates, then `bge-reranker-v2-m3` keeps the best 4) → `generate_answer` (labelled sources in the prompt; a code-built 參考來源 list and disclaimer appended to the answer).
- **Credit Lookup Agent** — `check_caller` → `extract_request` (guided decoding: which customer, which aspect) → `resolve_customer` (fixed SQL; not found / several matches end here) → `lookup` (role filter + masking in code) → `summarise` (LLM summary over the masked facts, code-rendered facts block appended).
- **Loan Calculator Agent** — `extract` (guided decoding: only the numbers the user stated) → `resolve` (code: ground every number in the user's own words, pick the plan, ask for anything missing, check ranges) → `calculate` (code: `finance/loan_calc.py`, then render the quote).

At startup, the orchestrator discovers each configured remote agent's `AgentCard` over HTTP; an agent that's unreachable is simply excluded from routing for that session rather than causing a crash. Since the Credit Lookup agent needs conversation context (e.g. 「他最近有逾期嗎？」 after a question about 王大明) and the caller's identity but lives in a different process, the orchestrator attaches a slice of recent chat history and the caller (`{user_id, role}`, from `main.py --user/--role`) to the outgoing A2A message's metadata, and the remote agent reconstructs both on its side.

### One shared LLM server

The agents never see the Hugging Face model ID. They only request the served name `hotai-llm`, so swapping models means restarting the server with a different profile from [src/llm/profiles.py](src/llm/profiles.py); no agent needs a change or a restart:

| Profile | Model | Weights | Role |
|---|---|---|---|
| `qwen3-14b-fp8` (default) | `Qwen/Qwen3-14B-FP8` | ~15.5 GiB | Strongest routing / structured output that still fits |
| `qwen3-8b-fp8` | `Qwen/Qwen3-8B-FP8` | ~8.8 GiB | Lighter fallback |
| `llama3-taiwan-8b-fp8` | `yentinglin/Llama-3-Taiwan-8B-Instruct`, FP8 at load | ~8.5 GiB | Taiwan-tuned challenger |

Every prompt asks for Traditional Chinese, and every output passes through an OpenCC `s2twp` safety net, which converts Simplified characters and mainland vocabulary to Taiwan usage.

This replaces the earlier design, where each agent loaded its own vLLM engine. That design measured 4–5 GiB short of fitting all three agents on one RTX 5090, because every process paid for its own weights, KV cache and roughly 1 GiB of fixed CUDA overhead.

**VRAM budget** (RTX 5090, 31.85 GiB, default profile):

| Item | GiB |
|---|---|
| Qwen3-14B-FP8 weights | ~15.5 |
| CUDA graphs + activations | ~1.5 |
| KV cache (fp8, ~95k tokens) | ~7.5 |
| **Server fraction, `LLM_GPU_MEMORY_UTILIZATION=0.77`** (sum of the rows above) | **~24.5** |
| Fixed per-process overhead outside the fraction | ~1.3 |
| RAG process: bge-m3 + reranker in fp16 on CUDA | ~2.7 |
| Desktop | ~0.2 |
| **Total / margin** | **~28.7 / +3.1** |

The orchestrator, the Credit Lookup agent and any future agent add about 0 GiB. If the margin is tight, set `RAG_EMBED_DEVICE=cpu` (frees 2.7 GiB) or serve `qwen3-8b-fp8` (frees about 6.7 GiB). These figures are estimates from earlier measurements; confirm them with `nvidia-smi` on the box.

### State and memory

Conversation state is checkpointed across turns with LangGraph's `AsyncSqliteSaver` (`data/checkpoints/checkpoints.db`), so the orchestrator can restart without losing the current conversation. A separate, LLM-summarized memory log (`data/chat_log/chat_log.md`) is also kept per session.

## Project structure

```
A2ASystem/
├── README.md
├── pytest.ini                    # pythonpath=src, asyncio_mode=auto
├── requirements.txt
├── evals/                        # model-selection evals (run on the GPU box, see Choosing the model)
│   ├── routing_zh.jsonl          # Experiment 2 routing questions, in Traditional Chinese
│   ├── run_routing_eval.py       # routing accuracy + Simplified-leakage per served model
│   ├── run_rag_qa.py             # collects RAG answers into a CSV for rubric scoring
│   └── rag_qa_zh.jsonl           # 20 regulation/policy QA pairs with reference answers and source articles
├── data/                         # documents + runtime data
│   ├── regulations/              # what the regulation agent answers from (RAG_DATA_DIR)
│   │   ├── laws/*.json           # 4 laws from law.moj.gov.tw (python -m tools.ragTool.fetch_laws)
│   │   └── policies/*.md         # fictional demo SOPs (one superseded v1 kept to show versioning)
│   ├── Test_PDF.pdf              # old sample document, no longer ingested
│   # created at runtime: chat_log/, checkpoints/, credit/ (synthetic customer DB + audit log)
├── src/
│   ├── main.py                   # CLI entry point (Orchestrator REPL)
│   ├── web/                      # browser interface: server.py (FastAPI), session.py, static/ (page)
│   ├── finance/                  # loan_calc.py (all loan arithmetic), plans.py (demo plans), numbers.py (reads 120萬/兩成/四十八期)
│   ├── chat_history.py           # shared LangChain-messages <-> wire-format helpers
│   ├── llm/                      # the shared LLM layer
│   │   ├── serve.py              # starts the one vLLM server (python -m llm.serve)
│   │   ├── profiles.py           # model profiles (Hugging Face ID, quantization, context length)
│   │   ├── settings.py           # server settings + the LLM-client settings every agent inherits
│   │   ├── client.py             # ChatLLM: what every agent calls to generate text
│   │   ├── sampling.py           # SamplingConfig (per-call generation settings)
│   │   ├── text_norm.py          # OpenCC Simplified -> Traditional safety net
│   │   └── .env.example          # copy to .env in this folder to override defaults (see Configuration)
│   ├── orchestrator/              # the Orchestrator agent (A2A client)
│   │   ├── orchestrator.py       # session/thread lifecycle, run_orchestrator() / run_turn()
│   │   ├── config.py             # REMOTE_AGENTS list, checkpoint DB path, LLM server address
│   │   ├── .env.example          # copy to .env in this folder to override defaults (see Configuration)
│   │   ├── memory_manager.py     # chat_log.md + thread_id.txt file I/O
│   │   ├── agents/
│   │   │   ├── remote_agent.py   # A2A client: discover + call remote agents
│   │   │   └── tool_router.py    # local "default" tool + discovered remote agents
│   │   └── pipeline/
│   │       ├── graph.py          # orchestrator's LangGraph StateGraph
│   │       ├── state.py          # OrchestratorState
│   │       ├── llm.py            # OrchestratorLLM (routing, reply, memory calls via ChatLLM)
│   │       └── prompts.py        # prompt builders
│   ├── schemas/
│   │   ├── tool_call.py          # ToolCall pydantic model
│   │   └── tool_schema.py        # guided-decoding schema builder
│   └── tools/
│       ├── base.py               # Tool protocol + ToolResult contract
│       ├── gpu_utils.py          # VRAM pre-flight check (run by llm/serve.py)
│       ├── defaultTool/          # trivial in-process fallback tool
│       ├── ragTool/              # standalone Regulation & Policy A2A agent (own process)
│       │   ├── config.py
│       │   ├── .env.example      # copy to .env in this folder to override defaults (see Configuration)
│       │   ├── fetch_laws.py     # refreshes data/regulations/laws/ from law.moj.gov.tw
│       │   ├── rag/              # dataIngestion, userQuery, models (embedding + reranker), graph, state, tool_class
│       │   └── a2a/              # a2a_server.py, agent_executor.py
│       ├── creditLookupTool/     # standalone Credit Lookup A2A agent (own process)
│       │   ├── config.py
│       │   ├── .env.example      # copy to .env in this folder to override defaults (see Configuration)
│       │   ├── seed_db.py        # builds the synthetic SQLite customer database (fixed seed)
│       │   ├── credit_lookup/    # datasource (fixed queries), policy (roles + masking + payoff), audit, graph, state, tool_class
│       │   └── a2a/              # a2a_server.py, agent_executor.py
│       └── loanCalcTool/         # standalone Loan Calculator A2A agent (own process)
│           ├── config.py
│           ├── .env.example
│           ├── calculator/       # request_schema, resolve (grounding + checks), render, graph, state, tool_class
│           └── a2a/              # a2a_server.py, agent_executor.py
└── tests/
    ├── fake_dependencies.py      # GPU-free, network-free fakes for testing
    ├── test_*.py                 # A2A servers, executors, graph structure/flow, checkpointer,
    │                             # LLM client, settings validation, real agent subgraphs
    └── graph_visualization/      # standalone scripts (not pytest) to render graphs to PNG
```

## Project evolution & branches

This repository documents three incremental phases of the same system, each a deliberate stepping stone toward the next — the subject of the accompanying ICS2026 paper.

| Phase | Branch | Summary |
|---|---|---|
| **System I** | [`guided-decoding-system`](../../tree/guided-decoding-system) | The original hand-rolled, single-process orchestrator: vLLM guided/structured decoding drives tool routing directly, with a flat markdown file as memory. |
| **System II** | [`lang-graph-intergration-system`](../../tree/lang-graph-intergration-system) | The same control flow re-expressed as an explicit LangGraph `StateGraph` (supervisor pattern). RAG is promoted to a compiled subgraph and a checkpointer adds real graph-state chat history — still a single process. |
| **System III** | `main` (this branch) | RAG and a second agent (originally note-writing, since replaced by the Credit Lookup agent) are promoted out-of-process into standalone agents speaking the A2A protocol. The orchestrator becomes a genuine A2A client with cross-process memory and persistent checkpointing. |

Each phase keeps the same underlying scenario (route a user request to the right agent, or answer directly) so the cost of each architectural step — latency, routing accuracy, GPU memory — can be measured and compared directly.

## Environment & requirements

- **Python**: developed against Python 3.14.
- **GPU**: an NVIDIA CUDA-capable GPU is required for the LLM server only; the agents need no GPU to generate text (the RAG agent can optionally run its embedding and reranker models on CUDA). Developed on a single RTX 5090 (~32 GiB VRAM). `LLM_GPU_MEMORY_UTILIZATION` (see [Configuration](#configuration)) sets how much of the card the server reserves, and `src/tools/gpu_utils.py` runs a pre-flight check before it loads. All agents can run at the same time; see the VRAM budget under [Architecture](#architecture).
- **Models used by default**: `Qwen/Qwen3-14B-FP8` for every agent (via the shared server), `BAAI/bge-m3` embeddings and `BAAI/bge-reranker-v2-m3` reranking for RAG.
- **vLLM on Windows**: vLLM won't build on native Windows. It is only needed on the Linux machine that runs `python -m llm.serve`; comment it out of `requirements.txt` elsewhere, since the agents and tests don't import it.
- **Key dependencies** (see `requirements.txt`): `vllm` (server only), `openai` (agents' client for the server), `opencc-python-reimplemented`, `langgraph` + `langgraph-checkpoint-sqlite`, `langchain-core`, `a2a-sdk[http-server]`, `uvicorn`, `llama-index` + `qdrant-client` (RAG), `pymupdf`, `sentence-transformers`, `pydantic-settings` (per-agent config, see [Configuration](#configuration)), `pytest` + `pytest-asyncio`.

## Setup

```bash
git clone https://github.com/Charlie-Ash/Financing-Assistant-Demo.git
cd Financing-Assistant-Demo
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/macOS

pip install -r requirements.txt

# CUDA-enabled torch is installed separately (see requirements.txt):
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

Everything above gets the code and dependencies installed with sensible defaults already built in — you don't strictly need to touch any config to run the project. See [Configuration](#configuration) below if you want to change a model, a port, a VRAM budget, or anything else.

## Regulation documents

The regulation agent answers only from the documents under `RAG_DATA_DIR` (default `data/regulations/`):

- **Laws** (`laws/*.json`): 動產擔保交易法, 消費者保護法, 個人資料保護法 and 洗錢防制法, taken from the Ministry of Justice's open-data download. Each article is indexed separately with its chapter, amendment date and a link to that article on law.moj.gov.tw. Deleted articles are skipped. A law whose newest amendments don't yet have a start date (currently 個資法) gets a warning on every citation.
- **Policies** (`policies/*.md`): **fictional demo SOPs**, clearly marked 【示範用虛構文件】. Each file starts with a `title`/`version`/`effective_date`/`superseded` header and uses `## 第X條 標題` sections. Files marked `superseded: true` are kept for the record but never indexed.
- **Any `*.pdf`** in the folder is ingested as plain text, without article-level citations.

To update the laws, or add one (edit `LAWS` in `src/tools/ragTool/fetch_laws.py`):

```bash
cd src
python -m tools.ragTool.fetch_laws      # rewrites data/regulations/laws/*.json
rm -rf tools/ragTool/qdrant_db          # the index is only built when missing, so delete it after any document change
```

## Credit Lookup agent

Answers questions about one customer's history with the company — 「王大明有沒有逾期紀錄？」, 「查一下 C0003 的合約」, 「他最近一年繳款正常嗎？」 — from a **synthetic** SQLite database. No real customer data is used.

- **Data:** `python -m tools.creditLookupTool.seed_db` (or the agent itself on first start) builds `data/credit/credit_demo.db` from a fixed random seed: 30 customers, ~37 contracts (車貸 / 殘值型車貸 / 租賃), ~1,000 payment rows, measured from the date the file was built. Demo customers: 王大明 (clean record), 陳美玲 (two late payments), 林志強 (two instalments overdue, risk note), and two customers named 王志明. National IDs are random and deliberately fail the official checksum.
- **No text-to-SQL:** the LLM only extracts *who* and *what* (structured output); fixed, parameterised queries in `credit_lookup/datasource.py` fetch the data. A real CRM can replace SQLite by implementing the same four methods.
- **Roles** (`python main.py --role sales|credit`, default `sales`), enforced in code before any LLM sees the data:

  | | `sales` | `credit` |
  |---|---|---|
  | Name, customer since, branch, contracts and their status | ✓ | ✓ |
  | National ID / phone | masked (`A******789`, `0912-***-678`) | masked |
  | Monthly payment, outstanding balance | ✗ | ✓ |
  | Late payments | 「近12個月有逾期紀錄：有／無」 only | count, max days late, each late period, currently overdue |
  | Internal risk note | ✗ | ✓ |

- **Exact facts:** the facts block is rendered by code, so numbers can't be hallucinated; the LLM writes only a short summary above it. Every reply ends with the access level used and 「本摘要僅供參考，不構成授信核准或拒絕之決定」.
- **Audit:** each request appends a line to `data/credit/audit_log.jsonl` — user, role, question, outcome (`ok` / `not_found` / `ambiguous` / `no_customer` / `denied` / `error`), customer ids.
- **Same name, several customers:** returns a masked candidate list and asks for the customer number; no record data.
- The role is self-declared on the command line for the demo; real authentication is Phase 5. Enforcement already lives in the agent, so a real login only changes where the role comes from.

## Loan Calculator agent

Quotes car-loan payments: 「車價 120 萬，頭期兩成，分 60 期，月付多少？」, 「RAV4 120萬，頭期兩成，殘值型48期」, 「0利率24期，借60萬」, follow-ups like 「那改成 48 期呢？」.

- **All arithmetic is Python** (`src/finance/loan_calc.py`): 本息平均攤還 `M = P·r / (1 − (1+r)^−n)`, 本金平均攤還, 殘值型 `M = (P − B/(1+r)^n)·r / (1 − (1+r)^−n)` with the balloon paid with the last instalment, 0% plans, the repayment schedule, and 總費用年百分率 (the monthly rate at which the payments' present value equals the loan minus upfront fees, × 12 — a simplified estimate). The LLM makes exactly one call per question, to read the numbers; no LLM writes or rewrites any figure.
- **No invented inputs.** Every number the LLM extracts must match something the user actually wrote (`finance/numbers.py` reads 1,200,000 / 120萬 / 一百二十萬 / 兩成 / 3.5% / 四十八期 / 5年); anything else is treated as not given. A loan amount (or car price) and a term are **required** — if either is missing the agent asks, echoing what it already understood. Rate, residual, fees and plan fall back to the plan's defaults and are always listed under 試算假設. Impossible or conflicting inputs (down payment above the price, a term the plan doesn't offer, a rate above 20%) are explained instead of calculated.
- **Demo plans** (`data/products/financing_plans.json`, fictional): 一般車貸 3.88%, 12–84 months; 殘值型車貸 3.5%, 36/48/60 months, residual 30% of the car price; 0利率專案 0%, up to 24 months, with an 開辦費 that makes its APR above 0.
- **Existing customers' payoff** is a Credit Lookup question (「王大明現在提前清償要付多少？」): it uses the same library on the customer's own contract — remaining principal + unpaid instalments + the early-repayment fee from 《提前清償作業規範》第2條 (2% within 12 months, 1% within 24, then none). `credit` sees the amounts; `sales` sees only which fee tier applies.
- The customer database is now **version 2**: each contract stores its rate, residual and fees, and its payments and balance come from the same library. The Credit Lookup agent rebuilds an older database automatically on start (the audit log is kept).

## Configuration

The LLM server and each of the three agents (Orchestrator, RAG, Credit Lookup) read their own settings independently, in this order of priority: **a real OS environment variable** you've exported, then **that agent's own `.env` file**, then **the built-in default** baked into its `config.py`. You never have to set anything for the project to run — the built-in defaults are what's been used throughout development — but if you want to change a model, a port, or a GPU memory budget, a `.env` file is the easiest way.

**How to set one up:** each agent ships a `.env.example` right next to its `config.py`, listing every setting it accepts with its default already filled in (just commented out). Copy it to `.env` **in that same folder**, then uncomment and edit only the lines you actually want to change:

```bash
# do this for whichever agent(s) you want to customize — none are required
cp src/llm/.env.example src/llm/.env
cp src/orchestrator/.env.example src/orchestrator/.env
cp src/tools/ragTool/.env.example src/tools/ragTool/.env
cp src/tools/creditLookupTool/.env.example src/tools/creditLookupTool/.env
```

A few things worth knowing:
- **Each agent has its own `.env`, not one shared file.** This matches how they actually run — three independent processes — so RAG's `.env` has no effect on the orchestrator or Credit Lookup, and vice versa.
- **`.env` files are never committed.** They're covered by `.gitignore`; only the `.env.example` templates are checked in. If you put a real API key or path in a `.env`, it stays local to your machine.
- **A bad value fails immediately, not mysteriously later.** Every setting is type- and range-checked at process startup (e.g. a GPU memory fraction must be between 0 and 1, a port must be a valid port number). If you typo a value, you'll get a clear error naming the exact setting and the exact problem the moment you try to run that agent — not a confusing crash from inside vLLM several seconds in.
- **A real environment variable always wins** over anything in `.env`, which always wins over the built-in default — so you can still do a one-off override (e.g. `RAG_A2A_PORT=8005 python -m tools.ragTool.a2a.a2a_server`) without touching any file.

**Every available setting**, grouped by which agent's `.env` it belongs in:

| Agent | Variable | Default | Purpose |
|---|---|---|---|
| Orchestrator | `REMOTE_AGENTS` | `rag@http://localhost:8001,credit_lookup@http://localhost:8002,loan_calc@http://localhost:8003` | Which A2A agents the orchestrator discovers, as `name@url` pairs |
| Orchestrator | `REMOTE_AGENTS_VERBATIM` | `rag,credit_lookup,loan_calc` | Which agents' successful results are relayed to the user as-is instead of composed into a reply |
| Orchestrator | `CHECKPOINT_DB_PATH` | `data/checkpoints/checkpoints.db` | Where the persistent LangGraph checkpointer writes conversation state |
| Orchestrator | `REMOTE_AGENT_TIMEOUT_SECONDS` | `180` | How long the orchestrator waits for a remote agent's A2A response before giving up |
| LLM server | `LLM_PROFILE` | `qwen3-14b-fp8` | Which model to serve (a key in `src/llm/profiles.py`) |
| LLM server | `LLM_GPU_MEMORY_UTILIZATION` | `0.77` | Fraction of VRAM the server reserves for weights, CUDA graphs and KV cache |
| LLM server | `LLM_MAX_MODEL_LEN` | (profile's own) | Overrides the profile's context window |
| LLM server | `LLM_HOST` / `LLM_PORT` | `0.0.0.0` / `8000` | Server bind address |
| LLM server + every agent | `LLM_SERVED_NAME` | `hotai-llm` | Name the model is served and requested under; must match on both sides |
| Every agent | `LLM_BASE_URL` | `http://localhost:8000/v1` | Where the agent reaches the LLM server |
| Every agent | `LLM_TIMEOUT_SECONDS` | `120` | Per-request timeout for LLM calls |
| Every agent | `LLM_STARTUP_WAIT_SECONDS` | `300` | How long the agent waits at startup for the server to finish loading |
| Every agent | `LLM_PROVIDER` | `vllm` | `vllm` (shared local server) or `gemini` (Google's API, see [Using the Gemini API](#using-the-gemini-api)) |
| Every agent | `LLM_GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model id, used when `LLM_PROVIDER=gemini` |
| Every agent | `LLM_REASONING_EFFORT` | `minimal` | Gemini thinking level (`none`/`minimal`/`low`/`medium`/`high`); keep it as low as the model accepts |
| Every agent | `GEMINI_API_KEY` | (none) | Gemini API key; required when `LLM_PROVIDER=gemini`. Keep it in the git-ignored `.env`, never in `.env.example` |
| Every agent | `LLM_TRADITIONAL_MODE` | `s2twp` (`chars` for RAG) | Simplified→Traditional safety net: `s2twp` also converts mainland vocabulary; `chars` only fixes non-Traditional characters and never alters valid Traditional text, so quoted law stays exact |
| RAG | `RAG_EMBEDDING_MODEL` | `BAAI/bge-m3` | Embedding model used to index and search documents |
| RAG | `RAG_DATA_DIR` | `data/regulations` | Folder of documents to ingest (`laws/*.json`, `policies/*.md`, any `*.pdf`); relative paths resolve against the project root |
| RAG | `RAG_COLLECTION_NAME` | `regulations` | Base Qdrant collection name; the embedding model is appended (`regulations__bge-m3`), so switching models rebuilds the index |
| RAG | `RAG_RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` | Cross-encoder that re-scores retrieved chunks |
| RAG | `RAG_EMBED_DEVICE` | `cuda` | Where the embedding and reranker run (`cuda` or `cpu`) |
| RAG | `RAG_RETRIEVE_TOP_K` / `RAG_RERANK_TOP_N` | `20` / `4` | Vector-search candidates, and how many survive reranking into the prompt |
| RAG | `RAG_A2A_HOST` / `RAG_A2A_PORT` | `0.0.0.0` / `8001` | RAG agent server bind address |
| Credit Lookup | `CREDIT_LOOKUP_DB_PATH` | `data/credit/credit_demo.db` | Synthetic customer database (built automatically if missing) |
| Credit Lookup | `CREDIT_LOOKUP_AUDIT_LOG_PATH` | `data/credit/audit_log.jsonl` | Append-only log of every lookup: who, role, question, outcome, customer ids |
| Credit Lookup | `CREDIT_LOOKUP_PAYMENT_MONTHS` | `12` | How many months of payment history a lookup summarises |
| Credit Lookup | `CREDIT_LOOKUP_A2A_HOST` / `CREDIT_LOOKUP_A2A_PORT` | `0.0.0.0` / `8002` | Credit Lookup agent server bind address |
| Loan Calculator | `LOAN_CALC_A2A_HOST` / `LOAN_CALC_A2A_PORT` | `0.0.0.0` / `8003` | Loan Calculator agent server bind address |

## Running the project

Start the LLM server, then the two agent servers, then the orchestrator. Each agent waits for the LLM server to finish loading (up to `LLM_STARTUP_WAIT_SECONDS`), so the agents can be started straight away. Agent discovery happens once, at orchestrator startup, and an agent that isn't reachable yet is simply skipped for that session.

```bash
# Terminal 0 — shared LLM server (http://0.0.0.0:8000/v1)
cd src
python -m llm.serve                    # or: python -m llm.serve --profile qwen3-8b-fp8

# Terminal 1 — RAG agent (http://0.0.0.0:8001)
cd src
python -m tools.ragTool.a2a.a2a_server

# Terminal 2 — Credit Lookup agent (http://0.0.0.0:8002)
cd src
python -m tools.creditLookupTool.a2a.a2a_server

# Terminal 3 — Loan Calculator agent (http://0.0.0.0:8003)
cd src
python -m tools.loanCalcTool.a2a.a2a_server

# Terminal 4 — Orchestrator (REPL); --role sales (default) or credit
cd src
python main.py --user wang01 --role sales
```

Type `bye` in the orchestrator REPL to exit (you'll be asked whether to save a summarized memory of the session).

Instead of the REPL in terminal 4, you can use the browser interface: run `python -m web.server` from `src/` and open http://localhost:8080 (see [Web interface](#web-interface)).

Want to change a model, a port, or a GPU memory budget first? See [Configuration](#configuration) above.

## Web interface

A browser chat page in Traditional Chinese that works like the REPL, served by one small FastAPI server (page and API on the same port; no Node.js or build step).

- **Welcome screen:** enter a user ID and pick 業務 (`sales`) or 授信 (`credit`) — the same identity `main.py --user/--role` sets, locked for that chat.
- **Chat:** each reply shows which agent answered (法規查詢 / 客戶查詢 / 一般對話), the response time and a copy button; replies are rendered as formatted text with clickable 參考來源 links. Clickable example questions appear before the first message.
- **說明 (help):** what each agent does, which agents are currently connected, what each role can see, and data/privacy notes.
- **結束對話 (end chat):** choose 儲存 or 不儲存, as with `bye`. Saving writes the same `data/<name>_chat_points.md` summary and offers a 下載摘要 button.
- One chat at a time (the end-of-chat summary is a single shared file); reloading the page keeps the current chat. Every new web chat starts a fresh conversation thread.

Run it after the agents are up:

```bash
cd src
python -m web.server        # → http://127.0.0.1:8080
```

The server listens on `127.0.0.1` only, because the system has no login yet. To open it from another computer (e.g. your Windows browser while it runs on the Ubuntu box):

- **VS Code Remote-SSH:** with the box open in VS Code, the port is forwarded automatically — use *Open in Browser* in the **Ports** tab.
- **SSH tunnel:** keep `ssh -L 8080:localhost:8080 <user>@<box>` running, then open http://localhost:8080.

| Variable (`src/web/.env`) | Default | Purpose |
|---|---|---|
| `WEB_HOST` | `127.0.0.1` | Bind address. Keep it local until there is authentication (Phase 5) |
| `WEB_PORT` | `8080` | Port for both the page and its API |

## Using the Gemini API

Any agent can generate text through Google's Gemini API instead of the local vLLM server. Gemini's OpenAI-compatible endpoint is used, so it goes through the same `ChatLLM` client (`src/llm/client.py`); graphs, prompts, the A2A protocol and the OpenCC safety net are unchanged. RAG embeddings and reranking still run locally; only text generation moves.

**Modes** (set `LLM_PROVIDER` in each agent's own `.env`):

| Mode | Orchestrator | RAG | Credit Lookup / Loan Calculator | Local VRAM |
|---|---|---|---|---|
| All-Gemini | gemini | gemini | gemini | ~2.7 GiB (RAG models on CUDA), or 0 with `RAG_EMBED_DEVICE=cpu`. No `llm.serve` needed |
| Hybrid | gemini | vllm | gemini | the vLLM server plus RAG models |
| All-local (`main`) | vllm | vllm | vllm | ~28.7 GiB, see the VRAM budget above |

**Setup:**
1. Create an API key at [aistudio.google.com](https://aistudio.google.com) → *Get API key*. Current keys start with `AQ.`.
2. In each agent's `.env` that should use Gemini (`src/orchestrator/.env`, `src/tools/ragTool/.env`, `src/tools/creditLookupTool/.env`, `src/tools/loanCalcTool/.env`), add:
   ```
   LLM_PROVIDER=gemini
   GEMINI_API_KEY=AQ...
   # optional, defaults shown in each .env.example:
   # LLM_GEMINI_MODEL=gemini-3.5-flash-lite
   # LLM_REASONING_EFFORT=minimal
   ```
3. Check the key and model: `python evals/check_gemini.py` (from the repo root). It makes 4 small requests: one chat, three routing decisions.
4. Start the agents and `main.py` as in [Running the project](#running-the-project), skipping `python -m llm.serve` if no agent uses `vllm`.

**Models** (tested 2026-10-17; use exact ids, not `-preview`/`-latest`):
- `gemini-3.5-flash-lite` (default): needs `LLM_REASONING_EFFORT=minimal` (it rejects `none`).
- `gemini-3.1-flash-lite`, `gemini-3.5-flash`: accept `none`. The RAG `.env.example` suggests `gemini-3.5-flash` for its answers.
- Compare candidates with `python evals/run_routing_eval.py --label <model> --delay 5`.

**Things to know:**
- **Cost:** free tier within AI Studio's per-model limits. On the paid tier, a REPL turn (3–4 calls) costs roughly US$0.002–0.01. Thinking tokens are billed as output, which is why `LLM_REASONING_EFFORT` defaults low. Set a budget alert in Google Cloud Billing before enabling billing.
- **Errors:** 429 means your quota or rate limit is used up. 503 means the model is overloaded on Google's side. Both are retried automatically, then reported with a clear message.
- **Privacy:** prompts, chat history and retrieved document text are sent to Google. On the free tier Google may use them to improve its products. Use test or synthetic documents only.
- **Settings and branches:** the Gemini settings use their own variable names, so a `.env` set up for Gemini is ignored on `main`, which keeps using the local server.

## Choosing the model (evals)

Pick the default model by measurement, not by spec sheet. With the LLM server running a given profile:

```bash
python evals/run_routing_eval.py --label qwen3-14b-fp8    # from the repo root
```

It reports three things:
- routing accuracy on the Experiment 2 question set, translated to Traditional Chinese, overall and per category;
- schema-valid rate;
- **Simplified leakage**: how much the OpenCC safety net had to fix for that model's replies.

Restart the server with each profile (`python -m llm.serve --profile ...`) and rerun. The agents don't need restarting.

`evals/run_rag_qa.py` sends the 20 questions in `evals/rag_qa_zh.jsonl` to the running regulation agent and writes a CSV, with each reference answer and source article, to score against the rubric (Faithfulness 0–2 + Relevance 0–2). It includes one superseded-policy check and one question the documents can't answer. Results go to `evals/results/`, which is git-ignored.

## Testing

```bash
pytest
```

Tests run without a GPU, an LLM server, or real network access, using fakes (`tests/fake_dependencies.py`) and in-process ASGI transports for the A2A servers.

Two standalone scripts (not part of the pytest suite — run directly) render each agent's compiled LangGraph to a PNG for inspection:

```bash
python tests/graph_visualization/orchestrator_graph_viz.py
python tests/graph_visualization/rag_graph_viz.py
```
