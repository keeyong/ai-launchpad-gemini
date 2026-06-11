"""
Routing — Branching to Different Workflows Based on Conditions

A pattern that classifies a user request and connects it to the corresponding specialized workflow.

Example: Content generation workflow
    user request → classification (linkedin/instagram/blog) → a specialized generator per platform

The LinkedIn flow additionally includes a review → rewrite loop.

## Key Concepts
1. Separation of concerns: since each platform has different requirements, each has its own independent workflow.
2. Modularity: adding a new platform just requires adding nodes and edges.
3. conditional_edges: dynamically decides the next node based on state or conditions.
4. with_structured_output: forces the LLM output into a Pydantic model to improve reliability.

## How to Run
    uv run python workflows/4_routing.py
"""
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field
from typing import Annotated, Literal
from langchain_core.messages import SystemMessage
from langgraph.graph import StateGraph, add_messages, END, START

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemma-4-31b-it",
    temperature=0.1,
)

print("=" * 50)
print("  📌 Routing: Per-Platform Content Generation")
print("  LinkedIn / Instagram / Blog")
print("=" * 50)


#################################
# State
#################################

class WorkflowState(BaseModel):
    """Content generation workflow state"""
    messages: Annotated[list, add_messages] = []
    content: str | None = None   # Generated content
    rewrite: bool = False         # Whether a LinkedIn rewrite is needed


#################################
# Router — Request Classification
#################################

class ContentChoice(BaseModel):
    """Content type classification result"""
    content_type: Literal["linkedin", "instagram", "blog"] = Field(
        description="The type of content to generate", default="linkedin"
    )

# with_structured_output: forces the LLM to respond only in the ContentChoice format
llm_with_content_choice = llm.with_structured_output(schema=ContentChoice)

def generate_content_router(state: WorkflowState) -> str:
    """A conditional edge that analyzes the user request and routes to the appropriate platform"""
    system_prompt = SystemMessage(content="""
    Classify the customer's request into one of:
    1. linkedin - LinkedIn post
    2. instagram - Instagram post
    3. blog - Blog post
    Default to 'linkedin' if not specified.
    """)
    response = llm_with_content_choice.invoke([system_prompt] + state.messages)
    content_type = response["content_type"] if isinstance(response, dict) else response.content_type
    print(f"\n🔀 Router decision: branching to the '{content_type}' workflow")
    return content_type


#################################
# LinkedIn Flow (Generate → Review → Rewrite Loop)
#################################

def generate_linkedin(state: WorkflowState):
    """Generate a LinkedIn post"""
    print("\n[LinkedIn] Generating post...")
    system_prompt = SystemMessage(content="""
    You are a LinkedIn content creator specializing in AI topics.

    Requirements:
    - 150-300 words
    - 3-5 relevant hashtags
    - Conversational, professional tone
    - Start with a hook or thought-provoking question
    - End with a call-to-action
    - No title, get right into the post

    If given feedback, refine the draft based on it.
    """)
    response = llm.invoke([system_prompt] + state.messages)
    print(f"✅ LinkedIn post generation complete ({len(response.content)} chars)")
    return {"content": response.content, "messages": [response], "rewrite": False}

class LinkedReview(BaseModel):
    """LinkedIn post review result"""
    is_valid: bool = Field(..., description="Whether the post meets requirements")
    feedback: str | None = Field(None, description="Feedback if not valid")

llm_with_linkedin_format = llm.with_structured_output(schema=LinkedReview)

def review_linkedin(state: WorkflowState):
    """Review LinkedIn post quality — request a rewrite if it falls short of the criteria"""
    print("\n[LinkedIn] Reviewing quality...")
    system_prompt = SystemMessage(content=f"""
    Evaluate this LinkedIn post against these criteria:
    1. Includes 3-5 relevant hashtags
    2. Professional, conversational tone
    3. Starts with a hook
    4. Includes actionable takeaways
    5. Ends with a call-to-action

    Post: {state.content}

    Respond with is_valid and feedback if needed.
    """)
    response = llm_with_linkedin_format.invoke([system_prompt] + state.messages)
    is_valid = response["is_valid"] if isinstance(response, dict) else response.is_valid
    feedback = response.get("feedback") if isinstance(response, dict) else response.feedback

    if is_valid:
        print("✅ Quality review passed!")
        return {"rewrite": False}
    else:
        print(f"⚠️  Rewrite needed: {feedback}")
        return {"rewrite": True, "messages": feedback}

def linkedin_router(state: WorkflowState) -> str:
    """Route based on whether a rewrite is needed"""
    if state.rewrite:
        return "generate_linkedin"
    return END


#################################
# Instagram Flow
#################################

def generate_instagram(state: WorkflowState):
    """Generate an Instagram post"""
    print("\n[Instagram] Generating post...")
    system_prompt = SystemMessage(content="""
    You are an Instagram content creator specializing in AI topics.

    Requirements:
    - 150-250 words
    - At least 1 emoji
    - Strong hook (no title)
    - End with a question to encourage engagement
    """)
    response = llm.invoke([system_prompt] + state.messages)
    print(f"✅ Instagram post generation complete ({len(response.content)} chars)")
    return {"content": response.content, "messages": [response]}


#################################
# Blog Flow
#################################

def generate_blog(state: WorkflowState):
    """Generate a blog post"""
    print("\n[Blog] Generating post...")
    system_prompt = SystemMessage(content="""
    You are a blog writer specializing in AI topics.

    Requirements:
    - Introduction section
    - 3 body sections max
    - Conclusion with CTA
    - At least 3 emojis
    - SEO optimized
    """)
    response = llm.invoke([system_prompt] + state.messages)
    print(f"✅ Blog post generation complete ({len(response.content)} chars)")
    return {"content": response.content, "messages": [response]}


#################################
# Graph Construction
#################################

builder = StateGraph(WorkflowState)

builder.add_node(generate_linkedin)
builder.add_node(review_linkedin)
builder.add_node(generate_instagram)
builder.add_node(generate_blog)

# Branch from START to the router
builder.add_conditional_edges(
    START,
    generate_content_router,
    {
        "linkedin": "generate_linkedin",
        "instagram": "generate_instagram",
        "blog": "generate_blog",
    }
)

# LinkedIn: generate → review → (rewrite or end) loop
builder.add_edge("generate_linkedin", "review_linkedin")
builder.add_conditional_edges(
    "review_linkedin",
    linkedin_router,
    {"generate_linkedin": "generate_linkedin", END: END}
)

# Instagram, Blog: end right after generation
builder.add_edge("generate_instagram", END)
builder.add_edge("generate_blog", END)

graph = builder.compile()

# Run — specifying a platform routes to the corresponding workflow
query = "How MCPs just unlocked $100B in value for Google - for instagram"
print(f"\nInput: {query}")

response = graph.invoke(WorkflowState(messages=[query]))

print("\n" + "=" * 50)
print("  📄 Generated Content")
print("=" * 50)
print(response["content"])
