"""
Researcher Sub-agent

Receives a research task from the supervisor, searches the web and extracts content, then generates a report.
Runs as a subgraph of the supervisor graph.

## Tools
- search_web: Tavily web search
- extract_content_from_webpage: extract the main content of a webpage
- generate_research_report: generate a research report and save it to state

## Important
- Because this is a subgraph, it does not use a checkpointer directly.
  It inherits the checkpointer from the parent (supervisor) graph.
- The research_reports field is shared only if its name matches the field in the supervisor state.
"""
import operator
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel
from typing import Annotated, List
from langchain_core.messages import SystemMessage, ToolMessage
from langgraph.graph import StateGraph, add_messages, END
from langgraph.prebuilt import ToolNode
from langchain_core.tools import tool, InjectedToolCallId
from langchain_tavily import TavilySearch, TavilyExtract
from datetime import datetime
from langgraph.types import Command

load_dotenv()

# Load the prompt using an absolute path based on the file location (works regardless of where it is run)
_DIR = os.path.dirname(os.path.abspath(__file__))
researcher_prompt = open(os.path.join(_DIR, "prompts/researcher.md"), "r").read()


#################################
# Tool definitions
#################################

@tool
async def search_web(query: str, num_results: int = 3):
    """Search the web and get back results including title, url, and content preview.

    Args:
        query: The search query.
        num_results: The number of results to return, max is 3.
    """
    print(f"    🔍 [search_web] Query: '{query}' (up to {min(num_results, 3)})")
    web_search = TavilySearch(max_results=min(num_results, 3), topic="general")
    search_results = web_search.invoke(input={"query": query})

    processed_results = {"query": query, "results": []}
    for result in search_results.get("results", []):
        processed_results["results"].append({
            "title": result["title"],
            "url": result["url"],
            "content_preview": result["content"]
        })

    print(f"    ✅ [search_web] Received {len(processed_results['results'])} results")
    return processed_results


@tool
async def extract_content_from_webpage(urls: List[str]):
    """Extract the full content from one or more webpages.

    Args:
        urls: List of URLs to extract content from.
    """
    print(f"    🌐 [extract_content] Extracting content from {len(urls)} URLs...")
    for url in urls:
        print(f"       - {url}")

    web_extract = TavilyExtract()
    results = web_extract.invoke(input={"urls": urls})["results"]

    print(f"    ✅ [extract_content] Extraction complete ({len(results)})")
    return results


class ResearchReport(BaseModel):
    """Research report data model"""
    topic: str
    report: str


@tool
async def generate_research_report(
    topic: str,
    report: str,
    tool_call_id: Annotated[str, InjectedToolCallId],
):
    """Generate and save a research report on a specific topic.
    MUST be called at the end of every research task.

    Args:
        topic: The topic researched.
        report: The research report in markdown format with citations.
    """
    print(f"    📝 [generate_report] Generating report: '{topic}'")
    research_report = ResearchReport(topic=topic, report=report)
    print(f"    ✅ [generate_report] Report complete ({len(report)} chars)")

    # Command: add the report to the research_reports state (accumulated via operator.add)
    # This report is passed along from supervisor → copywriter
    return Command(update={
        "research_reports": [research_report],
        "messages": [ToolMessage(
            name="generate_research_report",
            content=research_report.model_dump_json(),
            tool_call_id=tool_call_id,
        )],
    })


#################################
# State
#################################

class ResearcherState(BaseModel):
    """Researcher agent state.
    research_reports is automatically shared only if its name matches the field in the supervisor state.
    """
    messages: Annotated[list, add_messages] = []
    research_reports: Annotated[list, operator.add] = []  # shared with supervisor


#################################
# Graph construction
#################################

tools = [search_web, extract_content_from_webpage, generate_research_report]

# Use Gemma 4 31B model (same as agent_from_scratch)
llm = ChatGoogleGenerativeAI(
    model="gemma-4-31b-it",
    temperature=0.1,
)
llm_with_tools = llm.bind_tools(tools)


async def researcher(state: ResearcherState):
    """Researcher agent node — search the web and generate a research report"""
    response = llm_with_tools.invoke([
        SystemMessage(content=researcher_prompt.format(current_datetime=datetime.now()))
    ] + state.messages)
    return {"messages": [response]}


async def researcher_router(state: ResearcherState) -> str:
    """Route based on whether a tool was called.
    If there are tool_calls → tools node, otherwise → end (return to supervisor)
    """
    if state.messages[-1].tool_calls:
        return "tools"
    return END


# Subgraph construction
# researcher → tools → researcher → ... → END
builder = StateGraph(ResearcherState)
builder.add_node(researcher)
builder.add_node("tools", ToolNode(tools))
builder.set_entry_point("researcher")
builder.add_edge("tools", "researcher")  # after running a tool, always return to researcher
builder.add_conditional_edges(
    "researcher",
    researcher_router,
    {"tools": "tools", END: END}
)

# Subgraph: compile without a checkpointer (inherits the parent supervisor graph's checkpointer)
graph = builder.compile()
