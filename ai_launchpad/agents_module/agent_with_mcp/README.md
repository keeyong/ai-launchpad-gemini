# Agent With MCP

A version of `agent_from_scratch`'s customer service agent restructured using the MCP (Model Context Protocol) approach.

## Key differences from agent_from_scratch

| | agent_from_scratch/6_agent.py | agent_with_mcp/main.py |
|---|---|---|
| **Tool location** | Defined directly in the agent code | Separated into MCP servers |
| **Adding tools** | Requires modifying the agent code | Just add the server to mcp_config.json |
| **Reusability** | Usable only by that agent | Can be shared by other agents/apps |
| **Deployment** | Single process | Each server can be deployed independently |

## Folder structure

```
agent_with_mcp/
├── main.py                  # Main agent loop
├── mcp_config.json          # MCP server connection config
├── 1_mcp_client_demo.py     # MCP client feature demo
├── crm_db/
│   └── crm.json             # Customer and purchase history data
└── tools/
    ├── memory_mcp.py        # Memory management MCP server (STDIO)
    ├── retrieval_mcp.py     # Search and customer analysis MCP server (HTTP)
    └── tools.py             # Local tools (search_web)
```

## MCP server configuration

### memory_mcp.py (STDIO mode)
- **Launched automatically as a child process** when main.py runs. No separate launch needed.
- **Tools**: `manage_memories`, `get_memories`

### retrieval_mcp.py (HTTP mode)
- **Must be started in a separate terminal before running main.py**
- **Tools**: `search_products`, `search_faq`
- **Resources**: `status://last_updated`, `user://profile/{user_id}`
- **Prompts**: `analyze_customer` (customer purchase history analysis)

## How to run

**Terminal 1** — run the retrieval MCP server:
```bash
cd ai_launchpad/agents_module/agent_with_mcp
uv run python tools/retrieval_mcp.py
```

**Terminal 2** — run the agent:
```bash
cd ai_launchpad/agents_module/agent_with_mcp
uv run python main.py
```

## The three capabilities of MCP

| Capability | Description | Example |
|---|---|---|
| **Tool** | Function call (has side effects) | search_products, manage_memories |
| **Resource** | Read-only data | user://profile/1, status://last_updated |
| **Prompt** | Prompt template generation | analyze_customer |

## Remote deployment

Since retrieval_mcp.py uses HTTP mode, once deployed to a server you can connect from anywhere just by changing the URL:

```json
// mcp_config.json
{
    "mcpServers": {
        "retrieval": {
            "url": "https://my-retrieval-server.com/mcp"  // change to the deployed server URL
        }
    }
}
```

## References

- [MCP official docs](https://modelcontextprotocol.io/docs/getting-started/intro)
- [FastMCP docs](https://gofastmcp.com/getting-started/welcome)
- [FastMCP client configuration](https://gofastmcp.com/clients/client)
