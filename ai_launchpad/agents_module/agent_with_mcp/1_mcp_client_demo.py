"""
FastMCP client demo

Shows how an MCP client connects to servers and uses tools/resources/prompts.

Preparation before running:
    1. First run the retrieval MCP server in a separate terminal:
       uv run python tools/retrieval_mcp.py

    2. Run this file:
       uv run python 1_mcp_client_demo.py

The three capabilities MCP provides:
    - Tools     : function calls (have side effects, e.g. search/save)
    - Resources : read-only data lookups (no side effects)
    - Prompts   : prompt template generation
"""
import json
import asyncio
from fastmcp import Client

# Load server connection info from mcp_config.json
# memory server: STDIO (auto-launched), retrieval server: HTTP (must be running beforehand)
with open("mcp_config.json", "r") as f:
    mcp_config = json.load(f)

mcp_client = Client(mcp_config)


async def main():
    # context manager: connect to the MCP servers on entering the block, auto-disconnect on exit
    async with mcp_client:

        # List the tools from all connected MCP servers
        print("=" * 50)
        print("[Tool list] Available tools from the connected MCP servers:")
        tools = await mcp_client.list_tools()
        for tool in tools:
            print(f"  - {tool.name}: {tool.description}")

        # List the resources from all connected MCP servers
        print("\n[Resource list] Read-only data sources:")
        resources = await mcp_client.list_resources()
        for resource in resources:
            print(f"  - {resource.name}: {resource.uri}")

        # List the prompts from all connected MCP servers
        print("\n[Prompt list] Available prompt templates:")
        prompts = await mcp_client.list_prompts()
        for prompt in prompts:
            print(f"  - {prompt.name}")

        # Resource lookup: the retrieval server's last updated date
        print("\n[Resource lookup] status://retrieval/last_updated")
        resource_result = await mcp_client.read_resource("status://retrieval/last_updated")
        print(f"  Result: {resource_result}")

        # Tool call: create a new memory on the memory server
        print("\n[Tool call] memory_manage_memories - create memory")
        tool_result = await mcp_client.call_tool(
            "memory_manage_memories",
            {"action": "create", "id": 1, "content": "The user's name is Kenny."}
        )
        print(f"  Result: {tool_result}")

        # Tool call: retrieve all memories from the memory server
        print("\n[Tool call] memory_get_memories - retrieve memories")
        tool_result = await mcp_client.call_tool("memory_get_memories", {})
        print(f"  Result: {tool_result}")

        # Prompt call: generate the retrieval server's customer analysis prompt
        print("\n[Prompt call] retrieval_analyze_customer - generate customer analysis prompt")
        prompt_result = await mcp_client.get_prompt("retrieval_analyze_customer", {"user_id": 1})
        print(f"  Prompt object: {prompt_result}")

        # Extract just the actual prompt text
        print("\n[Prompt text]")
        print(prompt_result.messages[0].content.text)


def is_interactive():
    """Checks whether this is an interactive environment like Jupyter/IPython."""
    try:
        from IPython import get_ipython
        return get_ipython() is not None
    except ImportError:
        return False


if __name__ == "__main__":
    if is_interactive():
        # In Jupyter an event loop is already running, so nest_asyncio is needed
        import nest_asyncio
        nest_asyncio.apply()

    asyncio.run(main())
