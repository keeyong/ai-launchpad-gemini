"""
Memory management MCP server (STDIO mode)

This file uses FastMCP to define an MCP server that manages long-term memory.
It is launched automatically as a child process when main.py runs, and communicates over STDIO (standard input/output).
There is no need to run it beforehand in a separate terminal.

MCP tools provided:
- manage_memories: create/update/delete memories
- get_memories: retrieve all stored memories

In a production environment you should use a persistent store such as Postgres or Redis instead of a dict.
"""
from fastmcp import FastMCP
from typing import Literal, Dict

# Create the MCP server. name is used as a prefix when the client distinguishes tools
# e.g.: manage_memories → memory_manage_memories
mcp = FastMCP(name="memory")

# Dictionary for storing memories (lost when the process exits)
memories = {}


@mcp.tool()
def manage_memories(
    action: Literal["create", "update", "delete"],
    id: int,
    content: str | None = None
) -> Dict[int, str]:
    """Manage memories.

    Args:
        action (str): The memory action to perform. Can be one of "create", "update", or "delete".
        id (int): The id of the memory. Must be unique.
        content (str): The content of the memory. Only required when action is "create" or "update".

    Returns:
        The updated memories.
    """
    global memories
    if action == "create":
        if id in memories:
            raise ValueError(f"Memory with id {id} already exists.")
        if content is None:
            raise ValueError(f"Content cannot be None when creating memory with id {id}.")
        memories[id] = content

    elif action == "update":
        if id not in memories:
            raise ValueError(f"Memory with id {id} does not exist.")
        if content is None:
            raise ValueError(f"Content cannot be None when updating memory with id {id}.")
        memories[id] = content

    elif action == "delete":
        if id not in memories:
            raise ValueError(f"Memory with id {id} does not exist.")
        del memories[id]

    return memories


@mcp.tool()
def get_memories() -> Dict[int, str]:
    """Get all memories.

    Returns:
        The memories.
    """
    return memories


if __name__ == "__main__":
    # If transport is not specified, it runs with the default STDIO
    # STDIO: main.py runs this process as a child and communicates over stdin/stdout
    mcp.run()
