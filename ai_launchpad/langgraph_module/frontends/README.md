# Frontends — LangGraph agent web UI

A Streamlit web UI for chatting with agents through the LangGraph Server API.

## Overall structure

```
Browser (Streamlit UI)
    ↓ REST API
LangGraph Server (localhost:2024)
    ↓ load agents
frontends/agents/
    ├─ researcher.py   → Researcher agent (web search)  ── gemma-4-31b-it
    └─ planner.py      → Planner agent (task management) ── gemma-4-31b-it
```

## Role of each file

| File | Role |
|---|---|
| `agents/researcher.py` | Web search agent — loaded into the LangGraph Server |
| `agents/planner.py` | Task management agent — loaded into the LangGraph Server |
| `streamlit_ui/app.py` | Streamlit chat UI — agent selection, conversation management, streaming display |
| `streamlit_ui/api.py` | LangGraph Server API client — SDK wrapper |

## How to run

### Step 1: Run the LangGraph Server

```bash
cd ai_launchpad/langgraph_module/langgraph_server
langgraph dev
```

→ Server starts at `http://localhost:2024`
→ API docs available at `http://localhost:2024/docs`

### Step 2: Run the Streamlit UI

```bash
cd ai_launchpad/langgraph_module/frontends/streamlit_ui
streamlit run app.py
```

→ Access the web UI at `http://localhost:8501`

## Required API keys

```
GOOGLE_API_KEY=...    # Gemma model (Google AI)
TAVILY_API_KEY=...    # Web search (Researcher agent)
```

## Features by agent

### Researcher (web search agent)
- `search_web`: Web search via Tavily, returns title/URL/summary
- `extract_content_from_webpage`: Extract the full body from a URL
- Example: "Search for the latest trends in AI agents"

### Planner (task management agent)
- `generate_task_list`: Create or replace a task list
- `view_task_list`: View the current task list
- Example: "Make a to-do list for this week"

## Core concepts

### LangGraph Server & SDK
```python
from langgraph_sdk import get_sync_client

client = get_sync_client(url="http://localhost:2024")

# Look up the agent list
assistants = client.assistants.search()

# Streaming execution
for chunk in client.runs.stream(thread_id=..., assistant_id=..., input=...):
    if chunk.event == "messages":
        yield chunk.data[0]["content"]
```

### Thread (conversation session)
- Each conversation is managed as an independent Thread
- The `user_id` metadata distinguishes conversations per user
- The LangGraph Server automatically persists the per-Thread state (message history)

### How to add a new agent
1. Create an agent file in the `agents/` folder (must export a `graph` variable)
2. Register it in `langgraph_server/langgraph.json`:
   ```json
   {
     "graphs": {
       "MyAgent": "../agents/my_agent.py:graph"
     }
   }
   ```
3. Restart `langgraph dev`

## References

- [LangGraph Server docs](https://docs.langchain.com/langgraph-platform/langgraph-server)
- [LangGraph SDK (Python)](https://langchain-ai.github.io/langgraph/cloud/reference/sdk/python_sdk_ref/)
- [Streamlit docs](https://docs.streamlit.io/)
