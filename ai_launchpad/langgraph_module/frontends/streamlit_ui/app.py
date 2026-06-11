"""
Streamlit chat UI for LangGraph agents

A web UI for chatting with agents through the LangGraph Server API.
- Sidebar: select an agent, manage the conversation list (create/delete)
- Main: chat interface (streaming responses, tool call result display)

## Prerequisites
1. The LangGraph Server must be running:
       cd ai_launchpad/langgraph_module/langgraph_server
       langgraph dev

2. Run Streamlit:
       cd ai_launchpad/langgraph_module/frontends/streamlit_ui
       streamlit run app.py
"""
import streamlit as st
from ai_launchpad.langgraph_module.frontends.streamlit_ui.api import (
    get_assistants,
    create_thread,
    search_threads,
    get_thread_state,
    run_thread_stream,
    delete_thread,
)
import json


#################################
# Session state management
#################################

def initialize_session_state(user_id: str):
    """Initialize the session state when the app starts.

    st.session_state is Streamlit's server-side state store.
    Values persist across page re-renders.

    Args:
        user_id: User identifier — used for tagging and searching threads
    """
    if "user_id" not in st.session_state:
        st.session_state.user_id = user_id

    if "assistants" not in st.session_state:
        # Fetch the agent list from the LangGraph Server → store as a {name: ID} dict
        assistants_list = get_assistants()
        st.session_state.assistants = {
            assistant["name"]: assistant["assistant_id"]
            for assistant in assistants_list
        }

    if "active_assistant_id" not in st.session_state:
        # Default: the first agent
        st.session_state.active_assistant_id = list(st.session_state.assistants.values())[0]

    if "thread_ids" not in st.session_state:
        # Restore the user's existing conversation thread list
        st.session_state.thread_ids = []
        threads = search_threads(st.session_state.user_id)
        for thread in threads:
            st.session_state.thread_ids.append(thread["thread_id"])

    if "selected_thread_id" not in st.session_state:
        # Default: the most recent thread (None if there are none)
        if st.session_state.thread_ids:
            st.session_state.selected_thread_id = st.session_state.thread_ids[-1]
        else:
            st.session_state.selected_thread_id = None

    if "thread_state" not in st.session_state:
        st.session_state.thread_state = {}


def create_new_thread(user_id: str):
    """Create a new conversation thread and update the selection state."""
    thread = create_thread(user_id)
    st.session_state.thread_ids.append(thread["thread_id"])
    st.session_state.thread_state = get_thread_state(thread["thread_id"])
    st.session_state.selected_thread_id = thread["thread_id"]
    st.rerun()  # Re-render the UI


def delete_thread_and_update_state(thread_id: str):
    """Delete the thread and update the session state."""
    delete_thread(thread_id)
    st.session_state.thread_ids.remove(thread_id)
    st.session_state.thread_state = {}
    st.rerun()


# Initialize the session on app start (replace user_id with login info in a real service)
initialize_session_state(user_id="kenny")


#################################
# Sidebar UI
#################################

with st.sidebar:
    st.write("User ID: " + st.session_state.user_id)

    # Agent selection dropdown (Researcher, Planner, LinkedInWriter, etc.)
    assistant = st.selectbox("Select Assistant", list(st.session_state.assistants.keys()))
    st.session_state.active_assistant_id = st.session_state.assistants[assistant]

    st.title("Conversations")

    if st.button("Create New Conversation"):
        create_new_thread(user_id=st.session_state.user_id)

    if st.session_state.thread_ids:
        def _on_select_thread():
            """Load the message history of the selected thread when a different conversation is chosen"""
            st.session_state.thread_state = get_thread_state(st.session_state.selected_thread_id)

        # If the selected thread is not in the list, reset to the latest thread
        if (
            "selected_thread_id" not in st.session_state
            or st.session_state.selected_thread_id not in st.session_state.thread_ids
        ):
            st.session_state.selected_thread_id = st.session_state.thread_ids[-1]

        # Conversation list radio buttons (show only the first 8 chars of thread_id)
        st.radio(
            "Select Conversation",
            options=st.session_state.thread_ids,
            format_func=lambda tid: tid[:8],
            key="selected_thread_id",
            on_change=_on_select_thread,
        )

    if st.button("Delete Conversation", type="primary"):
        if st.session_state.selected_thread_id:
            delete_thread_and_update_state(st.session_state.selected_thread_id)


#################################
# Main chat UI
#################################

st.title(f"Chatting with {assistant}")

# Load the message history of the selected thread from the LangGraph Server
if (
    st.session_state.selected_thread_id
    and st.session_state.selected_thread_id in st.session_state.thread_ids
):
    st.session_state.thread_state = get_thread_state(st.session_state.selected_thread_id)

# Display the thread state's message list in order
if st.session_state.thread_state:
    for message in st.session_state.thread_state["values"].get("messages", []):
        if message["type"] == "tool":
            # Tool execution result → show in a collapsible expander
            with st.expander(f"🛠️ {message['name']} < RESULTS >"):
                try:
                    st.json(json.loads(message["content"]))
                except Exception:
                    st.write(message["content"])
        elif message["type"] == "ai" and message["tool_calls"]:
            # Message where the AI calls a tool → show the tool name and arguments
            with st.chat_message("ai"):
                st.markdown(f"🛠️ {message['tool_calls'][0]['name']} < CALL >")
                st.json(message["tool_calls"][0]["args"])
        else:
            # Regular user/AI message
            with st.chat_message(message["type"]):
                st.markdown(message["content"])

    # User input box
    if prompt := st.chat_input("Send a message..."):
        # Show the user message immediately (display before the next render)
        with st.chat_message("user"):
            st.markdown(prompt)

        # Stream and display the agent response
        with st.chat_message("assistant"):
            stream = run_thread_stream(
                st.session_state.active_assistant_id,
                st.session_state.selected_thread_id,
                {"messages": [prompt]},
            )
            st.write_stream(stream)

        # Re-render the whole UI after the response completes (reload messages from thread_state)
        st.rerun()

else:
    st.write("Create a new conversation to start chatting...")


# Debug panel — inspect the entire session state as JSON
with st.expander("<DEBUG> Session State"):
    st.write(st.session_state)
