# Multi-Agent Supervisor

A multi-agent system implemented with the Supervisor pattern.
The Supervisor orchestrates the Researcher and Copywriter sub-agents to generate LinkedIn/blog content.

## Overall structure

```
User
  ↓
Supervisor (orchestrator) ── gemma-4-31b-it
  │
  ├─→ call_researcher → Researcher subgraph ── gemma-4-31b-it
  │     ├─ search_web              (Tavily web search)
  │     ├─ extract_content_from_webpage  (extract webpage content)
  │     └─ generate_research_report     (generate report → save to research_reports)
  │
  ├─→ call_researcher (repeat as needed — multiple times per topic)
  │
  └─→ call_copywriter → Copywriter subgraph ── gemma-4-31b-it
        ├─ review_research_reports  (look up reports)
        ├─ generate_linkedin_post   (LinkedIn post → save to ai_files/)
        └─ generate_blog_post       (blog post → save to ai_files/)
```

## Role of each file

| File | Role |
|---|---|
| `main.py` | Entry point — streaming output via a Rich terminal UI |
| `supervisor.py` | Parent graph — talks with the user, delegates tasks to sub-agents |
| `researcher.py` | Subgraph 1 — web search + research report generation |
| `copywriter.py` | Subgraph 2 — content writing (LinkedIn/blog) based on reports |
| `prompts/` | System prompts for each agent |
| `example_content/` | Examples of strong content for the copywriter to reference |
| `ai_files/` | Folder where generated content is saved (created automatically) |

## How to run

Run from the project root (`ai-launchpad/`):

```bash
uv run python -m ai_launchpad.langgraph_module.multi_agent.supervisor.main
```

Or directly from the supervisor folder:

```bash
cd ai_launchpad/langgraph_module/multi_agent/supervisor
uv run python main.py
```

## Required API keys

```
GOOGLE_API_KEY=...    # Gemma model (Google AI)
TAVILY_API_KEY=...    # web search (Researcher agent)
```

## Example requests

```
Write a LinkedIn post about how AI agents are changing the way we work

Write a blog post about the top AI tools for entrepreneurs with real-world
examples and case studies. Include actual numbers and results.

Write a LinkedIn post on how MCP (Model Context Protocol) is unlocking
new possibilities for AI agents. Include practical examples.
```

## Core concepts

### Subgraph
Each agent (researcher, copywriter) is implemented as an independent LangGraph graph.
Subgraphs are compiled **without a checkpointer** and inherit the parent (supervisor) checkpointer.

```python
# Subgraph — compiled without a checkpointer
graph = builder.compile()

# Parent graph — checkpointer set (inherited by subgraphs)
graph = builder.compile(checkpointer=MemorySaver())
```

### Shared State
The `research_reports` field is shared across supervisor ↔ researcher ↔ copywriter.
The field name and reducer (`operator.add`) must match so LangGraph automatically merges subgraph results into the parent state.

```python
# All three State classes declare the same field
research_reports: Annotated[list, operator.add] = []
```

### Command primitive
Within a tool, it handles **state update + specifying the next node** at the same time.
A regular ToolNode always returns to the node that called it, but with Command you can jump directly to the node you want.

```python
# Inside the handoff_to_subagent tool
return Command(
    goto="call_researcher",   # the node to move to next
    update={"task_description": task_description, ...}
)
```

### Separation of agent roles
The Supervisor passes only the task description to the sub-agents (not the full conversation history).
Because each agent focuses only on its own role, the context stays uncontaminated.

```python
# supervisor → researcher: pass only the task description
research_response = await research_agent.ainvoke(
    input={"messages": [HumanMessage(content=state.task_description)]},
)
```

## Notes

### Rate Limit (429 error)
Because a multi-agent system has the Supervisor + Researcher + Copywriter call the API in succession,
it reaches the free-tier limit much faster than a single agent.

- `gemma-4-31b-it` free tier: 30 requests per minute
- If you hit a 429 error, just wait a minute and retry

### Location of generated files
Content is saved as markdown files in the `ai_files/` directory (created automatically).

## References

- [LangGraph subgraph docs](https://langchain-ai.github.io/langgraph/concepts/subgraphs/)
- [LangGraph Command primitive](https://langchain-ai.github.io/langgraph/concepts/low_level/#command)
- [langgraph-supervisor-py](https://github.com/langchain-ai/langgraph-supervisor-py) — high-level Supervisor library
