"""
Evaluator-Optimizer — Iterative Quality Improvement

A pattern that repeats a loop of generating output, evaluating it, and improving it when it falls short of the criteria.

Example: Python code generator
    generate_code → evaluate_code → (if it falls short, generate_code again)
                                    (if it passes, END)

## Key Concepts
1. Evaluation criteria: both hard-coded (whether it compiles) and LLM-as-a-judge (code quality) approaches are possible.
2. Feedback loop: the evaluator's feedback is passed to the generator for iterative improvement.
3. When to use: suitable for tasks where the evaluation criteria are clear and quality improves with iteration.
4. When not to use: when the evaluation criteria are vague or a single generation is sufficient.

## How to Run
    uv run python workflows/7_evaluator-optimizer.py
"""
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field
from typing import Annotated, Literal
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, add_messages, END, START
from langgraph.types import RunnableConfig

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemma-4-31b-it",
    temperature=0.1,
)

print("=" * 50)
print("  📌 Evaluator-Optimizer: Code Generation + Iterative Improvement")
print("  generate → evaluate → (improve or done)")
print("=" * 50)


#################################
# State
#################################

class CodeReview(BaseModel):
    """Code review result"""
    is_valid: bool = Field(..., description="Whether the code meets all requirements")
    feedback: str | None = Field(None, description="Specific feedback if improvements needed")

class WorkflowState(BaseModel):
    """Code generation workflow state"""
    messages: Annotated[list, add_messages] = []
    code: str | None = None               # Generated code
    code_review: CodeReview | None = None  # Review result
    iteration: int = 0                    # Tracks the iteration count


#################################
# Generator — Generate/Improve Code
#################################

def generate_code(state: WorkflowState):
    """Generates/improves code based on requirements or feedback."""
    iteration = state.iteration + 1
    print(f"\n[Generation round {iteration}] Generating code...")

    system_prompt = SystemMessage(content="""
    You are a code generator. Write clean, functional Python code.

    Instructions:
    - Solve the given problem correctly
    - Include error handling where appropriate
    - Use clear variable names and brief comments
    - Focus on correctness first, then readability

    Output only the code (no explanation).
    """)

    # If there is previous code and feedback, use improvement mode
    if state.code and state.code_review and not state.code_review.is_valid:
        feedback_msg = HumanMessage(content=f"Previous code:\n{state.code}\n\nFeedback:\n{state.code_review.feedback}")
        response = llm.invoke([system_prompt] + state.messages + [feedback_msg])
        print(f"   ↻ Improving based on feedback...")
    else:
        response = llm.invoke([system_prompt] + state.messages)

    print(f"✅ Code generation complete ({len(response.text)} chars)")
    return {"code": response.text, "iteration": iteration}


#################################
# Evaluator — Review Code Quality
#################################

code_review_llm = llm.with_structured_output(schema=CodeReview)

def evaluate_code(state: WorkflowState):
    """Evaluates the generated code against the following criteria:
    - Correctness: does it correctly solve the requirements?
    - Security: are there any vulnerabilities?
    - Performance: are there any inefficient parts?
    - Code quality: readability and maintainability
    - Error handling: handling of edge cases
    """
    print(f"\n[Evaluation] Reviewing code...")
    system_prompt = f"""
    You are a code evaluator. Review this Python code:

    <CODE>
    {state.code}
    </CODE>

    Criteria:
    - Correctness: Does it solve the problem?
    - Security: Any vulnerabilities?
    - Performance: Any obvious inefficiencies?
    - Code quality: Readable and maintainable?
    - Error handling: Edge cases handled?

    If all criteria pass: is_valid=true
    If improvements needed: is_valid=false with specific actionable feedback as bullet points.
    """
    response = code_review_llm.invoke(system_prompt)
    is_valid = response["is_valid"] if isinstance(response, dict) else response.is_valid
    feedback = response.get("feedback") if isinstance(response, dict) else response.feedback

    if is_valid:
        print("✅ Review passed! It meets all criteria.")
    else:
        print(f"⚠️  Improvement needed:\n{feedback}")

    return {"code_review": CodeReview(is_valid=is_valid, feedback=feedback)}

def evaluator_router(state: WorkflowState) -> str:
    """If the code is valid, end; otherwise generate again"""
    if state.code_review and state.code_review.is_valid:
        return END
    return "generate_code"


#################################
# Graph Construction
#################################

builder = StateGraph(WorkflowState)

builder.add_node(generate_code)
builder.add_node(evaluate_code)

builder.set_entry_point("generate_code")
builder.add_edge("generate_code", "evaluate_code")
builder.add_conditional_edges(
    "evaluate_code",
    evaluator_router,
    {"generate_code": "generate_code", END: END}
)

graph = builder.compile()

# Run
query = "Write a Python script that reads a CSV into a pandas DataFrame, plots a histogram of the first numeric column, and saves it to a PNG file."
print(f"\nRequest: {query}")

response = graph.invoke(
    input=WorkflowState(messages=[query]),
    config=RunnableConfig(recursion_limit=15)  # Prevent infinite loops
)

print("\n" + "=" * 50)
print(f"  📄 Final Code (total of {response['iteration']} iterations)")
print("=" * 50)
print(response["code"])
