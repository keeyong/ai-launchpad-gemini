"""
Augmented LLM — The Core Building Block of an Agent

When you add memory and tools to a basic LLM, it becomes an 'augmented LLM'.
The augmented LLM is the core component of an agent, but it still lacks 'agency',
so it cannot yet be called a true agent.

## Key Concepts
1. Memory: accumulate and pass conversation history → the LLM can maintain context
2. Tools: the @tool decorator converts a Python function into a tool the LLM can use
3. LangGraph State: a state object shared across the entire graph
4. MemorySaver: distinguishes conversations by thread_id and persists state permanently

## How to Run
    uv run python building_blocks/2_augmented_llm.py
"""
from dotenv import load_dotenv
import json
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage
from pydantic import BaseModel, Field
from typing import Annotated
from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph, add_messages, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver


def extract_text(content) -> str:
    """Gemma 4 returns thinking + text blocks as a list. Extract only the text part."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [c["text"] for c in content if isinstance(c, dict) and c.get("type") == "text"]
        return "\n".join(parts)
    return str(content)

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemma-4-31b-it",
    temperature=0.1,
)

print("=" * 50)
print("  📌 Augmented LLM: Adding Memory + Tools")
print("=" * 50)


#################################
# 1. Adding Memory — Conversation History
#################################

print("\n[Step 1] Conversing without memory (Stateless)")
print("-" * 40)

messages = []
user_input = "Hello! I'm Keeyong."
messages.append(HumanMessage(content=user_input))

response = llm.invoke(messages)
print(f"Me: {user_input}")
print(f"LLM: {extract_text(response.content)}")
messages.append(response)  # Append the AIMessage object as-is (safe even if content is a list)

user_input = "What's my name?"
messages.append(HumanMessage(content=user_input))
response = llm.invoke(messages)
print(f"\nMe: {user_input}")
print(f"LLM: {extract_text(response.content)}")
print("✅ Now that we pass the full conversation history, it remembers the name!")


#################################
# 2. LangGraph State
#################################

print("\n[Step 2] LangGraph State — The Graph's Shared State")
print("-" * 40)

# State: a data store shared by all nodes in the graph
# add_messages: a reducer that accumulates messages instead of overwriting them
class AgentState(BaseModel):
    """The agent's state — stores the conversation history"""
    messages: Annotated[list, add_messages] = []

def agent_node(state: AgentState):
    """A node that passes the state's messages to the LLM and returns the response"""
    response = llm.invoke(state.messages)
    return {"messages": [response]}

builder = StateGraph(AgentState)
builder.add_node(agent_node)
builder.set_entry_point("agent_node")
graph = builder.compile()

# Graph call 1: self-introduction
user_input = "Hello! I'm Keeyong."
response = graph.invoke(input=AgentState(messages=[HumanMessage(content=user_input)]))
print(f"Me: {user_input}")
for msg in response["messages"]:
    if msg.content:
        print(f"LLM: {extract_text(msg.content)}")

# Graph call 2: name question — each graph.invoke() is independent, so it doesn't remember yet
user_input = "What's my name?"
response = graph.invoke(input=AgentState(messages=[HumanMessage(content=user_input)]))
print(f"\nMe: {user_input}")
for msg in response["messages"]:
    if msg.content:
        print(f"LLM: {extract_text(msg.content)}")
print("⚠️  Each graph.invoke() is independent — without MemorySaver it cannot remember")


#################################
# 3. MemorySaver — Persistent State Storage
#################################

print("\n[Step 3] MemorySaver + thread_id — Maintaining a Conversation Session")
print("-" * 40)

# Using MemorySaver as the checkpointer stores state per thread_id
graph = builder.compile(checkpointer=MemorySaver())
config = RunnableConfig(configurable={"thread_id": "session-1"})

user_input = "Hello! I'm Keeyong."
response = graph.invoke(input=AgentState(messages=[HumanMessage(content=user_input)]), config=config)
print(f"Me: {user_input}")
for msg in response["messages"]:
    if msg.content:
        print(f"LLM: {extract_text(msg.content)}")

user_input = "What's my name?"
response = graph.invoke(input=AgentState(messages=[HumanMessage(content=user_input)]), config=config)
print(f"\nMe: {user_input}")
for msg in response["messages"]:
    if msg.content:
        print(f"LLM: {extract_text(msg.content)}")
print("✅ Calling with the same thread_id remembers the previous conversation!")


#################################
# 4. Adding Tools
#################################

print("\n[Step 4] Adding Tools — Letting the LLM Call Functions")
print("-" * 40)

# The LLM alone cannot access real data
response = llm.invoke([HumanMessage(content="Can you pull the customer data for John Doe?")])
print(f"Without tools: {extract_text(response.content)}")
print("⚠️  The LLM cannot access a real DB, so it cannot fetch the data\n")

# @tool decorator: converts a Python function into a tool the LLM can use
@tool
def get_customer_data(customer_name: str) -> str:
    """Get customer data from the database"""
    return f"Customer Data for {customer_name}\nEmail: example@gmail.com"

# bind_tools(): attaches the list of tools to the LLM
llm_with_tools = llm.bind_tools([get_customer_data])

messages = []
user_input = "Can you pull the customer data for John Doe?"
messages.append(HumanMessage(content=user_input))
response = llm_with_tools.invoke(messages)

# If there are tool_calls, the LLM requested a tool call instead of answering directly
print(f"Tool call request: {response.tool_calls}")

# Run the tool directly
if response.tool_calls:
    tool_call = response.tool_calls[0]
    tool_response = get_customer_data.invoke(tool_call["args"]["customer_name"])
    print(f"Tool execution result: {tool_response}")

    messages.append(response)
    messages.append(tool_response)
    final_response = llm_with_tools.invoke(messages)
    print(f"Final answer: {extract_text(final_response.content)}")


#################################
# 5. Adding Tools in LangGraph
#################################

print("\n[Step 5] LangGraph + ToolNode — Automatic Tool Execution")
print("-" * 40)

tools = [get_customer_data]
llm_with_tools = llm.bind_tools(tools)

def agent_node(state: AgentState):
    response = llm_with_tools.invoke(state.messages)
    return {"messages": [response]}

def agent_router(state: AgentState) -> str:
    """If there are tool_calls, go to the tools node; otherwise end"""
    if state.messages[-1].tool_calls:
        return "tools"
    return END

builder = StateGraph(AgentState)
builder.add_node(agent_node)
# ToolNode: automatically handles parsing tool calls, executing them, and returning results
builder.add_node("tools", ToolNode(tools))
builder.set_entry_point("agent_node")
builder.add_conditional_edges("agent_node", agent_router, {"tools": "tools", END: END})
builder.add_edge("tools", "agent_node")  # After tool execution, go back to the agent

graph = builder.compile()

response = graph.invoke(AgentState(messages=[HumanMessage(content="Can you pull the customer data for John Doe?")]))
print("Full conversation flow:")
for msg in response["messages"]:
    if msg.content:
        role = "LLM" if hasattr(msg, 'tool_calls') else "Tool"
        print(f"  {role}: {extract_text(msg.content)}")
