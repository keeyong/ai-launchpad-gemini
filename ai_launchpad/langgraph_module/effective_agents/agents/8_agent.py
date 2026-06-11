"""
Full Agent — LinkedIn Content Creator

Combines all the concepts learned so far to build an agent that actually works.
The agent autonomously selects tools, plans on its own, and performs tasks iteratively.

The agent's 4 core capabilities:
1. Agency: deciding the next action on its own
2. Acting: acting on the environment with tools
3. Perceiving: understanding the situation by observing tool results
4. Self-refining: learning from mistakes and improving

## Tool List
- generate_task_list: create/update the task plan
- view_task_list: check the current task list
- search_web: Tavily web search
- extract_content_from_webpage: extract the body of a webpage
- view_golden_posts: view examples of excellent posts

## When to Use an Agent?
- When the number and order of task steps cannot be known in advance
- Conversely, if the steps are clear, a workflow (3-7) is better

## How to Run
    uv run python agents/8_agent.py
    (requires GOOGLE_API_KEY, TAVILY_API_KEY)
"""
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field
from typing import Annotated, Literal, List
from langchain_core.messages import SystemMessage, AIMessage, HumanMessage, AIMessageChunk
from langgraph.graph import StateGraph, add_messages, END
from langgraph.types import RunnableConfig
from langgraph.prebuilt import ToolNode
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langchain_tavily import TavilySearch, TavilyExtract
from datetime import datetime

load_dotenv()

print("=" * 50)
print("  📌 Full Agent: LinkedIn Content Creator")
print("  Autonomous planning → tool use → post generation")
print("=" * 50)

# gemma-4-31b-it: a Gemini model that handles tool calls and long context well
llm = ChatGoogleGenerativeAI(
    model="gemma-4-31b-it",
    temperature=0.1,
)


#################################
# State
#################################

# Data models for managing the task list
store = {}  # In-memory store (use a DB in production)

class Task(BaseModel):
    """An individual task"""
    task: str = Field(..., description="The task to be completed")
    status: Literal["todo", "in_progress", "done"] = Field(..., description="Task status")

class TaskList(BaseModel):
    """The task list"""
    tasks: List[Task] = Field(..., description="The list of tasks")

class AgentState(BaseModel):
    """The agent state"""
    messages: Annotated[list, add_messages] = []
    post: str | None = None  # The final generated post


#################################
# Tool Definitions
#################################

@tool
def generate_task_list(task_list: TaskList):
    """Generate a new task list or update the existing task list by replacing it."""
    store["tasks"] = task_list
    return store["tasks"].model_dump_json()

@tool
def view_task_list():
    """View the current task list."""
    if "tasks" not in store:
        return "No task list found."
    return store["tasks"].model_dump_json()

@tool
def search_web(query: str, num_results: int = 3):
    """Search the web and get back search results including title, url, and summary.

    Args:
        query: The search query.
        num_results: The number of results to return, max is 3.
    """
    tavily_search = TavilySearch(max_results=max(num_results, 3), topic="general")
    search_results = tavily_search.invoke(input={"query": query})

    processed_results = {"query": query, "results": []}
    for result in search_results.get("results", []):
        processed_results["results"].append({
            "title": result["title"],
            "url": result["url"],
            "summary": result["content"]
        })
    return processed_results

tavily_extract = TavilyExtract()

@tool
def extract_content_from_webpage(url: str):
    """Extract the full content from a webpage.

    Args:
        url: The URL of the webpage to extract content from.
    """
    result_contents = tavily_extract.invoke(input={"urls": [url]})
    return result_contents["results"][0]["raw_content"]

@tool
def view_golden_posts():
    """View examples of gold standard LinkedIn posts to use as writing reference."""
    return """
    <Examples>
        <Example_1>
        I hit 250,000 followers in 365 days.
        Not by doing more.
        By unlearning everything I was told about LinkedIn.

        Here's what actually moved the needle: 👇

        1. I stopped chasing vanity metrics
        146,000 likes? Didn't change my life.
        One DM: "You saved my career." That did.

        → Impressions = ego
        → Impact = legacy

        2. I stopped writing to impress
        I wrote what I needed to hear - back when I was 32, burnt out, and breaking down.
        250K didn't follow polish. They followed truth.

        3. I stopped copying "top creators"
        When I owned my voice, others saw themselves in it.

        The post you're scared to share is the one someone else needs.

        If this resonated, repost it.
        </Example_1>

        <Example_2>
        Talk is cheap. Your actions say everything.

        Not all feedback is created equal.

        It must come from people with the right attitude.
        Who have done what you're trying to do.

        🚫 Insecure individuals tear your ideas apart.
        ✅ Secure people support your ideas.

        🚫 Unsuccessful folks want you to fail.
        ✅ Successful people root for others.

        Who's in your circle that truly lifts you up?
        Tag them in the comments.

        ♻️ Repost to help someone upgrade their environment.
        </Example_2>
    </Examples>
    """


#################################
# Graph Construction
#################################

tools = [generate_task_list, view_task_list, search_web, extract_content_from_webpage, view_golden_posts]
llm_with_tools = llm.bind_tools(tools)

def agent(state: AgentState):
    """Agent node — decides the next action and executes it"""
    system_prompt = SystemMessage(content=f"""You are a LinkedIn content creator specializing in AI topics.

    <Post_Requirements>
    - 100-300 words
    - Conversational, professional tone
    - Strong hook (surprising statement, statistic, or question)
    - Practical insights or actionable takeaways
    - Call-to-action at the end
    - At least 1 emoji
    - No title — get right into the post
    - Short paragraphs
    </Post_Requirements>

    <Guidelines>
    - Always create a plan first using generate_task_list
    - Check task status with view_task_list before each new task
    - Search the web for latest information — don't rely on existing knowledge
    - Before writing the final post, always use view_golden_posts for reference
    - Verify all tasks are complete before providing the final post
    </Guidelines>

    <Tools>
    generate_task_list: Create or update the task list
    view_task_list: Check current tasks and their status
    search_web: Search for latest information
    extract_content_from_webpage: Get full content from a URL
    view_golden_posts: View gold standard post examples before writing
    </Tools>

    Today's date: {datetime.now().strftime('%Y-%m-%d')}
    """)
    response = llm_with_tools.invoke([system_prompt] + state.messages)
    return {"messages": [response]}

def agent_router(state: AgentState) -> str:
    """If there is a tool call, go to tools; otherwise end"""
    if state.messages[-1].tool_calls:
        return "tools"
    return END

builder = StateGraph(AgentState)
builder.add_node(agent)
builder.add_node("tools", ToolNode(tools))
builder.set_entry_point("agent")
builder.add_edge("tools", "agent")
builder.add_conditional_edges("agent", agent_router, {"tools": "tools", END: END})

# MemorySaver: maintains a conversation session by thread_id (enables multi-turn conversations)
graph = builder.compile(checkpointer=MemorySaver())

# Version without a checkpointer: since LangGraph Server (langgraph.json) provides its own
# persistence, use this graph for server deployment.
graph_no_checkpointer = builder.compile()


#################################
# Streaming Output
#################################

async def stream_graph_responses(input: AgentState, graph: StateGraph, **kwargs):
    """Streams agent responses in real time."""
    async for message_chunk, metadata in graph.astream(
        input=input,
        stream_mode="messages",
        **kwargs
    ):
        if isinstance(message_chunk, AIMessageChunk):
            if message_chunk.response_metadata:
                if message_chunk.response_metadata.get("finish_reason") == "tool_calls":
                    yield "\n\n"

            if message_chunk.tool_call_chunks:
                tool_chunk = message_chunk.tool_call_chunks[0]
                tool_name = tool_chunk.get("name", "")
                args = tool_chunk.get("args", "")
                if tool_name:
                    yield f"\n\n 🛠️  Tool: {tool_name}\n\n"
                if args:
                    yield args
            else:
                # Gemma 4 returns content as a list like [{'type': 'thinking', ...}, {'type': 'text', ...}]
                # Filter out thinking chunks and output only the text type
                content = message_chunk.content
                if isinstance(content, str):
                    yield content
                elif isinstance(content, list):
                    for block in content:
                        if isinstance(block, dict) and block.get("type") == "text":
                            yield block.get("text", "")


async def main():
    print("\nExample requests:")
    print("  - Create a post about how AI agents are changing the way we work")
    print("  - Create a post about why most AI projects fail")
    print("  - Type 'exit' or 'quit' to end\n")

    config = RunnableConfig(configurable={
        "thread_id": "linkedin-agent-1",
        "recursion_limit": 30,
    })

    while True:
        user_input = input("\n\nUser: ")
        if user_input.lower() in ["exit", "quit"]:
            print("\n\nExit command received. Exiting...\n\n")
            break

        print(f"\n\n ----- 🥷 Human ----- \n\n{user_input}\n")

        graph_input = AgentState(messages=[HumanMessage(content=user_input)])

        print(f" ---- 🤖 Agent ---- \n")
        async for response in stream_graph_responses(graph_input, graph, config=config):
            print(response, end="", flush=True)
        print("\n")  # Add a newline at the end of the agent response


if __name__ == "__main__":
    import asyncio
    import nest_asyncio
    nest_asyncio.apply()
    asyncio.run(main())
