# Multi-Agent AI Applications

## When should you use what?

Before building an AI system, you should consider the simplest solution first.

```
Workflow (3~7)  →  Single agent (8)  →  Multi-agent (this folder)
     ↑ simplest                                ↑ most complex
```

### Selection criteria

| Pattern | When to use | Characteristics |
|---|---|---|
| **AI workflow** | Problems with clearly defined steps | Fast, easy to debug, stable |
| **Single agent** | Open-ended problems where steps can't be known in advance | Flexible but hard to predict |
| **Multi-agent** | Problems complex enough that a single agent becomes a performance bottleneck | Powerful but complex and costly |

> ⚠️  Gartner: "Over 40% of agentic AI projects will be canceled by 2027 due to cost and unclear business value"  
> ⚠️  Anthropic: "Multi-agent systems use roughly 15x more tokens than a simple chat"

**Bottom line: always start with the simplest solution.**

---

## Advantages of multi-agent

Why multi-agent shines on complex problems:

### 1. Improved efficiency through parallelization
Multiple agents work from different angles simultaneously → shorter total processing time

### 2. Context separation
Each agent focuses only on its own role → higher quality without context contamination

### 3. Token scaling = performance scaling
Number of agents × context window = more total information that can be processed

### 4. Modularity and reuse
Each agent can be optimized independently and reused across multiple apps

---

## Implementation in this folder

### supervisor/
Supervisor pattern implementation — the most common multi-agent pattern

```
Supervisor (orchestrator)
├─→ Researcher (web search + report generation)
└─→ Copywriter (content writing based on reports)
```

**How to run**:
```bash
# from the project root
uv run python -m ai_launchpad.langgraph_module.multi_agent.supervisor.main
```

**Required API keys**: `GOOGLE_API_KEY`, `TAVILY_API_KEY`

---

## The 4 multi-agent patterns

| Pattern | Description | This folder |
|---|---|---|
| **Supervisor** | A top-level agent orchestrates the lower-level agents | ✅ supervisor/ |
| **Network** | Agents interact peer-to-peer | - |
| **Hierarchical** | Agents layered in a tree structure | - |
| **Custom** | A fully custom connection structure | - |

---

## References

- [Anthropic Multi-Agent Research System](https://www.anthropic.com/engineering/multi-agent-research-system) ← must-read
- [LangGraph Multi-Agent patterns](https://langchain-ai.github.io/langgraph/concepts/multi_agent/)
- [State of AI Agents (LangChain)](https://www.langchain.com/stateofaiagents)
- [langgraph-supervisor-py](https://github.com/langchain-ai/langgraph-supervisor-py) — high-level Supervisor library
