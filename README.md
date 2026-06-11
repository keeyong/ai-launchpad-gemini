# AI Launchpad

A hands-on collection of tutorials, code templates, and runnable examples for building **AI agents** — from raw LLM calls all the way up to multi-agent systems with a web UI.

Every example is powered by **Google Gemini / Gemma** models and progresses from first principles (calling an LLM directly) to production-shaped patterns (LangGraph workflows, MCP tool servers, a LangGraph Server + Streamlit frontend).

---

## What you'll learn

- **LLM fundamentals** — basic calls, system prompts, structured outputs, streaming
- **Tool calling & retrieval** — function calling, web search (Tavily), vector search (ChromaDB)
- **Memory** — short-term (conversation) and long-term (persistent) memory
- **Agents** — autonomous plan → act → observe loops
- **MCP (Model Context Protocol)** — exposing tools as standalone servers and consuming them
- **Effective workflow patterns** — prompt chaining, routing, parallelization, orchestrator-workers, evaluator-optimizer (based on Anthropic's *Building Effective Agents*)
- **Multi-agent systems** — a supervisor coordinating researcher and copywriter sub-agents
- **Frontends** — serving graphs via LangGraph Server and a Streamlit chat UI

---

## Tech stack

| Area | Tooling |
|---|---|
| Language | Python `>=3.13,<3.14` |
| Package manager | [uv](https://docs.astral.sh/uv/) |
| LLM | Google Gemini / Gemma (`langchain-google-genai`, `google-genai`) |
| Agent framework | [LangGraph](https://langchain-ai.github.io/langgraph/) |
| Tool servers | [FastMCP](https://gofastmcp.com/) |
| Vector store | [ChromaDB](https://www.trychroma.com/) |
| Web search | [Tavily](https://tavily.com/) |
| UI | [Streamlit](https://streamlit.io/) + LangGraph Server |
| Observability | [LangSmith](https://smith.langchain.com/) (optional) |

---

## Getting started

### 1. Install uv

`uv` replaces `pip`, `poetry`, and `pyenv` with a single fast tool.

**macOS / Linux:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows:**
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 2. Clone and install dependencies

```bash
git clone https://github.com/keeyong/ai-launchpad-gemini.git
cd ai-launchpad-gemini
uv sync
```

`uv sync` creates the `.venv/` virtual environment and installs every dependency from `pyproject.toml`.

### 3. Configure API keys

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=...       # Required — all LLM calls and embeddings
TAVILY_API_KEY=...       # Required — web search (any example that searches the web)
LANGSMITH_API_KEY=...    # Optional — tracing / observability
LANGSMITH_TRACING=false  # Optional — set to true to enable tracing
```

| Key | Get it from | Used for |
|---|---|---|
| `GOOGLE_API_KEY` | [Google AI Studio](https://aistudio.google.com/) | Every LLM call and embedding |
| `TAVILY_API_KEY` | [Tavily](https://tavily.com/) | Web search tool (free tier, no card) |
| `LANGSMITH_API_KEY` | [LangSmith](https://smith.langchain.com/) | Agent tracing (optional) |

> **Note:** Keep all keys in the root `.env`. Examples that use web search (tool calling, the researcher agent, orchestrator-workers, the supervisor, the frontend) need **both** `GOOGLE_API_KEY` and `TAVILY_API_KEY`.

### 4. Run your first example

```bash
uv run python ai_launchpad/agents_module/agent_from_scratch/1_llms.py
```

---

## Project structure

```
ai-launchpad/
├── pyproject.toml
├── .env                          # your API keys (not committed)
└── ai_launchpad/
    ├── agents_module/            # Agents from first principles
    │   ├── agent_from_scratch/   # 1_llms → ... → 6_agent
    │   └── agent_with_mcp/       # the same agent, tools split into MCP servers
    └── langgraph_module/         # LangGraph-based agents
        ├── effective_agents/     # building blocks + workflow patterns + full agent
        │   ├── building_blocks/  # 1_llm, 2_augmented_llm
        │   ├── workflows/        # 3_prompt_chaining → 7_evaluator-optimizer
        │   └── agents/           # 8_agent (autonomous LinkedIn writer)
        ├── multi_agent/          # supervisor coordinating sub-agents
        │   └── supervisor/       # supervisor + researcher + copywriter
        ├── frontends/            # Streamlit UI + the agents it serves
        │   ├── agents/           # researcher.py, planner.py
        │   └── streamlit_ui/     # app.py (UI), api.py (LangGraph SDK client)
        └── langgraph_server/     # langgraph.json — graph deployment config
```

---

## Modules

### 1. `agents_module/agent_from_scratch`

A numbered tutorial series. Run them in order — each builds on the previous concept. Files **5** and **6** are interactive REPLs (they loop on input).

| File | Concept |
|---|---|
| `1_llms.py` | Basic calls, system prompts, structured outputs, streaming |
| `2_tool_calling.py` | Function calling + Tavily web search |
| `3_retrieval.py` | Vector search over a product catalog (ChromaDB + Gemini embeddings) |
| `4_long_term_memory.py` | Persistent memory the agent can read/write |
| `5_short_term_memory.py` | Conversation memory across turns *(interactive)* |
| `6_agent.py` | A complete agent: plan → use tools → answer *(interactive)* |

```bash
uv run python ai_launchpad/agents_module/agent_from_scratch/1_llms.py
# ...through...
uv run python ai_launchpad/agents_module/agent_from_scratch/6_agent.py
```

### 2. `agents_module/agent_with_mcp`

The same agent as `6_agent.py`, but its tools are extracted into standalone **MCP servers** (`tools/memory_mcp.py`, `tools/retrieval_mcp.py`). Server connections are declared in `mcp_config.json`; the agent auto-discovers their tools.

- **memory** server → stdio transport (launched automatically by the client)
- **retrieval** server → HTTP transport on `http://127.0.0.1:8001/mcp` (must be started first)

Run from inside the module directory (the config and demo use relative paths):

```bash
cd ai_launchpad/agents_module/agent_with_mcp

# Terminal 1 — start the retrieval MCP server
uv run python tools/retrieval_mcp.py

# Terminal 2 — explore the MCP servers (tools / resources / prompts)
uv run python 1_mcp_client_demo.py

# Terminal 2 — run the interactive agent
uv run python main.py
```

### 3. `langgraph_module/effective_agents`

Patterns from Anthropic's [*Building Effective Agents*](https://www.anthropic.com/research/building-effective-agents), implemented in LangGraph. All scripts here are non-interactive — they run a demo input and print the result.

| File | Pattern |
|---|---|
| `building_blocks/1_llm.py` | Plain LLM call inside a graph |
| `building_blocks/2_augmented_llm.py` | LLM augmented with tools + structured output |
| `workflows/3_prompt_chaining.py` | Sequential steps: outline → draft → SEO |
| `workflows/4_routing.py` | Classify input, route to a specialized handler |
| `workflows/5_parallelization.py` | Run independent sub-tasks concurrently (post + image + hashtags) |
| `workflows/6_orchestrator-workers.py` | Orchestrator plans tasks, workers execute in parallel, synthesizer merges |
| `workflows/7_evaluator-optimizer.py` | Generate → evaluate → refine loop |
| `agents/8_agent.py` | Fully autonomous LinkedIn content agent *(interactive)* |

```bash
uv run python ai_launchpad/langgraph_module/effective_agents/workflows/3_prompt_chaining.py
```

### 4. `langgraph_module/multi_agent/supervisor`

A **supervisor** agent that plans a job and delegates to sub-agents: a **researcher** (web search → research report) and a **copywriter** (report → content). Output streams to color-coded panels via Rich. *(interactive)*

```bash
uv run python -m ai_launchpad.langgraph_module.multi_agent.supervisor.main
```

Example prompt: *"Write a LinkedIn post about how AI agents are changing the way we work."*

### 5. `langgraph_module/frontends` + `langgraph_server`

A web stack. `langgraph_server/langgraph.json` deploys three graphs — **Researcher**, **Planner**, and **LinkedInWriter** (from `effective_agents/agents/8_agent.py`). The Streamlit app talks to the running server through the LangGraph SDK (`streamlit_ui/api.py`).

```bash
# Terminal 1 — start the LangGraph Server (API on http://localhost:2024)
cd ai_launchpad/langgraph_module/langgraph_server
uv run langgraph dev

# Terminal 2 — start the Streamlit UI (http://localhost:8501)
cd ai_launchpad/langgraph_module/frontends/streamlit_ui
uv run streamlit run app.py
```

---

## Models used

| Use case | Model |
|---|---|
| LLM (all modules) | `gemma-4-31b-it` |
| Structured output / routing | `gemma-4-31b-it` (and `gemini-2.5-flash` variants where noted) |
| Embeddings (vector search) | `models/gemini-embedding-001` |
| Image generation (`5_parallelization.py`) | `imagen-4.0-generate-001` |

To use a different model, change the `model=` argument where the client / `ChatGoogleGenerativeAI` is constructed (top of each file).

---

## Notes & gotchas

- **Interactive scripts** (`5_short_term_memory.py`, `6_agent.py`, `agent_with_mcp/main.py`, `8_agent.py`, the supervisor) loop on `input()`. Type `exit` or `quit` to stop. To script them, pipe input: `printf "your question\nexit\n" | uv run python <script>`.
- **Image generation requires a paid Google plan.** `5_parallelization.py` generates an image with Imagen; on a free-tier key the call returns a `400 (paid plan required)` and the script **gracefully falls back** to a text-only HTML preview (`post_preview.html`). Everything else still completes.
- **MCP server order matters.** Start `retrieval_mcp.py` (HTTP on :8001) before running the MCP client/agent, and run them from the `agent_with_mcp/` directory so relative paths resolve.
- **Gemini "thinking" content is a list of blocks**, not a plain string. When you read a response in your own code, use `response.text` (LangChain) — not `response.content` — to get the text.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `KeyError: 'GOOGLE_API_KEY'` / auth errors | Add the key to the root `.env` |
| Web-search examples fail | Add `TAVILY_API_KEY` to `.env` |
| `Connection refused` on :8001 | Start `tools/retrieval_mcp.py` first |
| Image generation 400 error | Expected on free tier — output falls back to text only |
| LangGraph Server can't load a graph | Run `langgraph dev` from `langgraph_server/`; ensure keys are available in the environment |

---

## References

- [Google AI Studio](https://aistudio.google.com/) — get an API key
- [Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) — the patterns in `effective_agents`
- [LangGraph documentation](https://langchain-ai.github.io/langgraph/)
- [LangGraph Server](https://docs.langchain.com/langgraph-platform/langgraph-server)
- [FastMCP documentation](https://gofastmcp.com/)
- [uv documentation](https://docs.astral.sh/uv/)

---

## Credits

This project is based on the original [ai-launchpad](https://github.com/kenneth-liao/ai-launchpad) by [Kenneth Liao](https://github.com/kenneth-liao). This fork migrates the examples from OpenAI to Google Gemini/Gemma and translates the documentation and comments to English.
