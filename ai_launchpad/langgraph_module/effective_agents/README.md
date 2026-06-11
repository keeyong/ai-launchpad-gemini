# Building Effective Agents with LangGraph

A tutorial that implements Anthropic's [Building Effective Agents](https://www.anthropic.com/engineering/building-effective-agents) guide with LangGraph.
Understanding the core design patterns lets you solve almost any AI problem.

## Model Used

All files use **Google Gemini** (`gemini-2.5-flash`).
Set `GOOGLE_API_KEY` in your `.env` file.

## Per-File Summary

| File | Pattern | Key Content | Run Time |
|---|---|---|---|
| `building_blocks/1_llm.py` | LLM Basics | Understanding the stateless property of LLMs | ~5s |
| `building_blocks/2_augmented_llm.py` | Augmented LLM | Adding memory (MemorySaver) + tools (ToolNode) | ~15s |
| `workflows/3_prompt_chaining.py` | Prompt Chaining | outline → draft → SEO (blog generation) | ~30s |
| `workflows/4_routing.py` | Routing | Classify request, then branch to LinkedIn/Instagram/Blog | ~20s |
| `workflows/5_parallelization.py` | Parallelization | Generate post + image + hashtags concurrently | ~30s |
| `workflows/6_orchestrator-workers.py` | Orchestrator-Workers | Deep research (dynamic task distribution + parallel search) | ~60s |
| `workflows/7_evaluator-optimizer.py` | Evaluator-Optimizer | Code generation + iterative quality improvement loop | ~30s |
| `agents/8_agent.py` | Full Agent | LinkedIn content creator (autonomous planning + tools) | Interactive |

## How to Run

Run from the project root (`ai-launchpad/`):

```bash
# Building Blocks
uv run python ai_launchpad/langgraph_module/effective_agents/building_blocks/1_llm.py
uv run python ai_launchpad/langgraph_module/effective_agents/building_blocks/2_augmented_llm.py

# Workflows
uv run python ai_launchpad/langgraph_module/effective_agents/workflows/3_prompt_chaining.py
uv run python ai_launchpad/langgraph_module/effective_agents/workflows/4_routing.py
uv run python ai_launchpad/langgraph_module/effective_agents/workflows/5_parallelization.py
uv run python ai_launchpad/langgraph_module/effective_agents/workflows/6_orchestrator-workers.py
uv run python ai_launchpad/langgraph_module/effective_agents/workflows/7_evaluator-optimizer.py

# Agent (interactive)
uv run python ai_launchpad/langgraph_module/effective_agents/agents/8_agent.py
```

## Key Concepts Summary

### LangGraph Basic Structure
```python
from langgraph.graph import StateGraph, END

builder = StateGraph(MyState)
builder.add_node("node_name", my_function)
builder.set_entry_point("node_name")
builder.add_edge("node_name", END)
graph = builder.compile()

graph.invoke(MyState(messages=["hello"]))
```

### Characteristics by Pattern

| Pattern | When to Use | LangGraph Core |
|---|---|---|
| Prompt Chaining | Complex tasks with clearly defined steps | `add_edge` (sequential connection) |
| Routing | When different processing is needed depending on the input | `add_conditional_edges` |
| Parallelization | When independent tasks can be processed concurrently | Multiple `add_edge(START, ...)` |
| Orchestrator-Workers | When the number of tasks cannot be known in advance | `Send` API |
| Evaluator-Optimizer | When quality improves through iteration | Conditional loop |
| Agent | Autonomous tasks where the steps cannot be known in advance | `MemorySaver` + `ToolNode` |

### Workflow vs Agent

```
Workflow: clear steps → more stable, easier to optimize
Agent:    unclear steps → more flexible, harder to predict

→ Always start with the simplest solution
```

## Required API Keys

| File | Required Key |
|---|---|
| 1-5 | `GOOGLE_API_KEY` |
| 6 | `GOOGLE_API_KEY`, `TAVILY_API_KEY` |
| 7 | `GOOGLE_API_KEY` |
| 8 | `GOOGLE_API_KEY`, `TAVILY_API_KEY` |

## References

- [Anthropic: Building Effective Agents](https://www.anthropic.com/engineering/building-effective-agents)
- [LangGraph Official Docs](https://langchain-ai.github.io/langgraph/)
- [Google Gemini API](https://ai.google.dev/)
