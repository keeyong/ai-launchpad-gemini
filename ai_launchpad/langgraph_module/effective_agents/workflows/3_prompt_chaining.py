"""
Prompt Chaining — Breaking Down a Complex Task into Steps

A pattern that splits a complex task into multiple steps, connecting each step's output to the next step's input.

Example: Blog post generation workflow
    outline → draft → seo_optimization (SEO optimization)

## Key Concepts
1. Task decomposition: splitting a complex task into clear steps lets you optimize each step independently.
2. Separation of concerns: since each node handles only one task, it reduces model confusion and hallucination.
3. Controllability: storing each step's output in State makes debugging/inspection easy.

## How to Run
    uv run python workflows/3_prompt_chaining.py
"""
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from pydantic import BaseModel
from typing import Annotated
from langchain_core.messages import SystemMessage, AIMessage
from langgraph.graph import StateGraph, add_messages, END
from langgraph.prebuilt import ToolNode

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemma-4-31b-it",
    temperature=0.1,
)

print("=" * 50)
print("  📌 Prompt Chaining: Blog Writing Workflow")
print("  outline → draft → SEO optimization")
print("=" * 50)


#################################
# State
#################################

# Store each step's result in a separate field → easy debugging and inspection of intermediate results
class WorkflowState(BaseModel):
    """Blog writing workflow state"""
    messages: Annotated[list, add_messages] = []
    topic: str = ""        # User-provided topic
    outline: str = ""      # Step 1: outline
    draft: str = ""        # Step 2: draft
    final: str = ""        # Step 3: SEO-optimized final version


#################################
# Step 1: Generate Outline
#################################

def generate_outline(state: WorkflowState):
    """Takes a topic and generates a blog outline."""
    print("\n[Step 1] Generating outline...")
    system_prompt = SystemMessage(content="""
    You are a blog outline creator. Create a clear, structured outline for a blog post.

    Requirements:
    - Include an introduction, 3 main sections, and a conclusion
    - Each section should have 2-3 bullet points
    - Keep it concise and focused

    Respond with only the outline.
    """)
    response = llm.invoke([system_prompt] + state.messages)
    print(f"✅ Outline generation complete ({len(response.text)} chars)")
    return {"outline": response.text, "messages": [response]}


#################################
# Step 2: Write Draft
#################################

def generate_draft(state: WorkflowState):
    """Writes a blog draft based on the outline."""
    print("\n[Step 2] Writing draft...")
    system_prompt = SystemMessage(content=f"""
    You are a blog writer. Write a complete blog post draft based on this outline:

    <Outline>
    {state.outline}
    </Outline>

    Requirements:
    - 600-800 words
    - Engaging and informative tone
    - Practical examples where relevant

    Respond with only the draft.
    """)
    response = llm.invoke([system_prompt] + state.messages)
    print(f"✅ Draft writing complete ({len(response.text)} chars)")
    return {"draft": response.text, "messages": [response]}


#################################
# Step 3: SEO Optimization
#################################

def seo_optimization(state: WorkflowState):
    """Refines the draft into an SEO-optimized final version."""
    print("\n[Step 3] Optimizing for SEO...")
    system_prompt = SystemMessage(content=f"""
    You are an SEO expert. Optimize this blog post draft for search engines.

    <Draft>
    {state.draft}
    </Draft>

    Requirements:
    - Add a compelling meta description (150-160 chars)
    - Add 5 relevant SEO keywords at the top
    - Optimize headings with keywords
    - Keep the original content intact

    Respond with the optimized post.
    """)
    response = llm.invoke([system_prompt] + state.messages)
    print(f"✅ SEO optimization complete ({len(response.text)} chars)")
    return {"final": response.text, "messages": [response]}


#################################
# Graph Construction
#################################

# Connect the nodes in order: outline → draft → seo → END
builder = StateGraph(WorkflowState)

builder.add_node(generate_outline)
builder.add_node(generate_draft)
builder.add_node(seo_optimization)

builder.set_entry_point("generate_outline")
builder.add_edge("generate_outline", "generate_draft")
builder.add_edge("generate_draft", "seo_optimization")
builder.add_edge("seo_optimization", END)

graph = builder.compile()

# Run
topic = "Why MCP (Model Context Protocol) is changing how AI agents work"
print(f"\nTopic: {topic}")

response = graph.invoke(WorkflowState(
    messages=[topic],
    topic=topic,
))

print("\n" + "=" * 50)
print("  📄 Final Result")
print("=" * 50)
print(f"\n[Outline]\n{response['outline']}")
print(f"\n[Final Version (SEO Optimized)]\n{response['final']}")
