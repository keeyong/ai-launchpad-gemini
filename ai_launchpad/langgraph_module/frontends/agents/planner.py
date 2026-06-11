"""
Planner Agent — for LangGraph Server

A personal assistant agent that manages the user's tasks.
Loaded into the LangGraph Server (langgraph dev) and invoked via the Streamlit UI or the REST API.

## Tools
- generate_task_list: Create a task list or replace the entire list
- view_task_list: View the current task list

## How to run
This file is not run standalone; it is loaded into the LangGraph Server.
  1. Run from the langgraph_server/ directory:
       langgraph dev
  2. Run the Streamlit UI:
       cd frontends/streamlit_ui
       streamlit run app.py
"""
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field
from typing import Annotated, Literal, List  # noqa: F401
from langchain_core.messages import SystemMessage
from langgraph.graph import StateGraph, add_messages, END
from langgraph.prebuilt import ToolNode
from langchain_core.tools import tool
from datetime import datetime

load_dotenv()

# Use the Gemma 4 31B model (Google AI)
llm = ChatGoogleGenerativeAI(
    model="gemma-4-31b-it",
    temperature=0.1,
)


#################################
# State & Data Models
#################################

# In-memory task store (replace with Postgres, Redis, etc. in production)
store = {}


class Task(BaseModel):
    """Task data model — type validation with Pydantic"""
    task: str = Field(..., description="The task to be completed")
    status: Literal["todo", "in_progress", "done"] = Field(..., description="The status of the task")
    priority: int = Field(..., description="The priority of the task, 1 is the highest priority, 5 is the lowest")
    due_date: str | None = Field(None, description="The due date of the task, in the format of YYYY-MM-DD")


class TaskList(BaseModel):
    """Task list data model"""
    tasks: List[Task] = Field(..., description="The list of tasks to be completed")


class AgentState(BaseModel):
    """Planner agent state — accumulates the conversation history"""
    messages: Annotated[list, add_messages] = []


#################################
# Tool definitions
#################################

@tool
def generate_task_list(task_list: TaskList) -> str:
    """Generate a new task list or update the existing task list by replacing it.

    Args:
        task_list: The task list to generate or update.
    """
    print(f"  📋 [generate_task_list] Saved {len(task_list.tasks)} tasks")
    for t in task_list.tasks:
        print(f"     - [priority {t.priority}] {t.task} ({t.status})")
    store["tasks"] = task_list
    return store["tasks"].model_dump_json()


@tool
def view_task_list() -> str:
    """View the current task list."""
    if "tasks" not in store:
        print("  ⚠️  [view_task_list] No saved tasks")
        return "No task list found."
    tasks = store["tasks"]
    print(f"  📖 [view_task_list] Viewing {len(tasks.tasks)} tasks")
    return tasks.model_dump_json()


#################################
# Graph construction
#################################

tools = [generate_task_list, view_task_list]
llm_with_tools = llm.bind_tools(tools)


def agent(state: AgentState):
    """Planner agent node — creates and manages tasks"""
    system_prompt = SystemMessage(content=f"""You are a personal assistant. Your job is to help the user manage their tasks. You have a couple of tools at your disposal to help you manage tasks.

    <Tools>
    generate_task_list: Use this tool to both create new task lists and/or make updates to the existing task list by replacing it.
    view_task_list: Use this tool to view the current task list.
    </Tools>

    <Tasks>
    Tasks include a task description, status, priority, and due date.
    </Tasks>

    Today's date is {datetime.now().date()}.
    """)
    response = llm_with_tools.invoke([system_prompt] + state.messages)
    return {"messages": [response]}


def agent_router(state: AgentState) -> str:
    """Route based on whether a tool was called
    If there are tool_calls → tools, otherwise → END
    """
    if state.messages[-1].tool_calls:
        return "tools"
    return END


# agent → tools → agent → ... → END
builder = StateGraph(AgentState)
builder.add_node(agent)
builder.add_node("tools", ToolNode(tools))
builder.set_entry_point("agent")
builder.add_edge("tools", "agent")  # Always return to agent after running tools
builder.add_conditional_edges(
    "agent",
    agent_router,
    {"tools": "tools", END: END}
)

# The LangGraph Server loads this graph object and exposes it via the API
graph = builder.compile()
