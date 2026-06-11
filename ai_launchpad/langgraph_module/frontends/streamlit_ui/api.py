"""
LangGraph Server API client

A collection of functions for the Streamlit UI to communicate with the LangGraph Server (localhost:2024).
Wraps the REST API using langgraph_sdk.

## Key concepts
- Assistant: an agent loaded into the LangGraph Server (defined in langgraph.json)
- Thread: a single conversation session (a user can have multiple)
- Run: a unit of executing an agent within a Thread

## Prerequisites
The LangGraph Server must be running:
    cd ai_launchpad/langgraph_module/langgraph_server
    langgraph dev
→ API docs available at http://localhost:2024
"""
from langgraph_sdk import get_sync_client
from dotenv import load_dotenv
from typing import Any

load_dotenv()

# LangGraph Server address (local development environment)
# For production deployment, change this URL to the deployed server address
LANGGRAPH_API_URL = "http://localhost:2024"

# Initialize the langgraph_sdk client — all API requests go through this client
client = get_sync_client(url=LANGGRAPH_API_URL)


#################################
# Assistant API
#################################

def get_assistants():
    """Return the list of all agents (Assistants) loaded into the LangGraph Server.
    This includes Researcher, Planner, LinkedInWriter, etc. as defined in langgraph.json.
    """
    return client.assistants.search()


#################################
# Thread (conversation session) API
#################################

def create_thread(user_id: str):
    """Create a new conversation thread.
    Stores user_id as metadata to distinguish conversations per user.
    """
    return client.threads.create(metadata={"user_id": user_id})


def search_threads(user_id: str):
    """Look up all conversation threads for a given user."""
    return client.threads.search(metadata={"user_id": user_id})


def delete_thread(thread_id: str):
    """Delete a given thread."""
    return client.threads.delete(thread_id)


def delete_all_threads(user_id: str):
    """Delete all threads for a given user. (cleanup tool for development/testing)"""
    threads = search_threads(user_id)
    for thread in threads:
        delete_thread(thread["thread_id"])


def get_thread_state(thread_id: str):
    """Return the thread's current state (including message history).
    Used by the Streamlit UI to restore a previous conversation.
    """
    return client.threads.get_state(thread_id)


#################################
# Run (agent execution) API
#################################

def run_thread_stream(assistant_id: str, thread_id: str, input: dict[str, Any]):
    """Run the agent and yield the response as a stream.

    Receives message chunks in real time via stream_mode="messages-tuple"
    and passes them to Streamlit's st.write_stream().

    Args:
        assistant_id: ID of the agent to run
        thread_id: conversation thread ID
        input: input to pass to the agent (e.g., {"messages": ["Hello"]})

    Yields:
        str: streaming response text or tool call info
    """
    for chunk in client.runs.stream(
        thread_id=thread_id,
        assistant_id=assistant_id,
        input=input,
        stream_mode="messages-tuple",
    ):
        # Only handle "messages" events (ignore metadata, error, etc.)
        if chunk.event == "messages":
            if chunk.data[0]["type"] == "AIMessageChunk":
                if chunk.data[0]["tool_call_chunks"]:
                    # On tool call: stream the tool name and arguments
                    tool_chunk = chunk.data[0]["tool_call_chunks"][0]
                    if tool_chunk["name"]:
                        yield tool_chunk["name"]
                    else:
                        yield tool_chunk["args"]
                else:
                    # Regular text response: stream the content
                    yield chunk.data[0]["content"]


#################################
# Development tools (for cleanup)
#################################

async def main():
    """Delete all threads for a given user.
    Used to reset the LangGraph Server environment during development/testing.

    Run:
        uv run python -m ai_launchpad.langgraph_module.frontends.streamlit_ui.api
    """
    user_id = "kenny"
    print(f"[cleanup] Deleting all threads for '{user_id}'...")
    delete_all_threads(user_id)
    print("[cleanup] Done")


if __name__ == "__main__":
    import asyncio
    import nest_asyncio
    nest_asyncio.apply()
    asyncio.run(main())
