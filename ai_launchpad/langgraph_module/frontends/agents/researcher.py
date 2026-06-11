"""
Researcher Agent — for LangGraph Server

A research agent that answers the user's questions via web search.
Loaded into the LangGraph Server (langgraph dev) and invoked via the Streamlit UI or the REST API.

## Tools
- search_web: Tavily web search (returns title, URL, summary)
- extract_content_from_webpage: Extract the full body content of a given URL's webpage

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
from pydantic import BaseModel
from typing import Annotated
from langchain_core.messages import SystemMessage
from langgraph.graph import StateGraph, add_messages, END
from langgraph.prebuilt import ToolNode
from langchain_core.tools import tool
from langchain_tavily import TavilySearch, TavilyExtract
from datetime import datetime

load_dotenv()

# Use the Gemma 4 31B model (Google AI)
llm = ChatGoogleGenerativeAI(
    model="gemma-4-31b-it",
    temperature=0.1,
)


#################################
# State
#################################

class AgentState(BaseModel):
    """Researcher agent state — accumulates the conversation history"""
    messages: Annotated[list, add_messages] = []


#################################
# Tool definitions
#################################

@tool
def search_web(query: str, num_results: int = 3):
    """Search the web and return results with title, url, and summary.

    Args:
        query: The search query.
        num_results: The number of results to return, max is 3.
    """
    print(f"  🔍 [search_web] Query: '{query}'")
    tavily_search = TavilySearch(max_results=min(num_results, 3), topic="general")
    search_results = tavily_search.invoke(input={"query": query})

    processed_results = {"query": query, "results": []}
    for result in search_results["results"]:
        processed_results["results"].append({
            "title": result["title"],
            "url": result["url"],
            "summary": result["content"]
        })

    print(f"  ✅ [search_web] Received {len(processed_results['results'])} results")
    return processed_results


@tool
def extract_content_from_webpage(url: str):
    """Extract the full content from a webpage given a URL.

    Args:
        url: The URL of the webpage to extract content from.
    """
    # TavilyExtract is initialized inside the function (no API key needed at module load time)
    print(f"  🌐 [extract_content] Extracting URL: {url}")
    result_contents = TavilyExtract().invoke(input={"urls": [url]})
    raw_content = result_contents["results"][0]["raw_content"]
    print(f"  ✅ [extract_content] Extraction complete ({len(raw_content)} chars)")
    return raw_content


#################################
# Graph construction
#################################

tools = [search_web, extract_content_from_webpage]
llm_with_tools = llm.bind_tools(tools)


def agent(state: AgentState):
    """Researcher agent node — answers questions via web search"""
    system_prompt = SystemMessage(content=f"""You are a research assistant. Your job is to help the user answer questions by performing research. You have a couple of tools at your disposal to help you perform research.

    <Tools>
    search_web: Use this tool to search the web. Returned results include the page title, url, and a short summary of each webpage.
    extract_content_from_webpage: Use this tool to extract the complete contents from a webpage given the url.
    </Tools>

    The current date and time is {datetime.now()}.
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
