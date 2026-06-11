"""
LLM Basics — The Starting Point of LangGraph

An LLM is the brain of an agent. But a basic LLM alone cannot be an agent.
The goal of this file is to understand the most important property of an LLM: being 'stateless'.

## Key Concepts
1. LLMs are stateless — every API call is independent and does not remember previous conversations.
2. To evolve from an LLM into an agent, three things are needed:
   - Memory: maintaining conversation history
   - Tools: the ability to act on the environment
   - Agency: the ability to decide the next action on its own

## How to Run
    uv run python building_blocks/1_llm.py
"""
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# LangChain's Google Gemini integration — since it uses the same interface as ChatOpenAI,
# you can swap just the model with almost no changes to the LangGraph code
llm = ChatGoogleGenerativeAI(
    model="gemma-4-31b-it",
    temperature=0.1,
)

print("=" * 50)
print("  📌 LLM Basics: Understanding the Stateless Property")
print("=" * 50)


#################################
# LLMs are Stateless
#################################

print("\n[Step 1] Introduce yourself, then ask for your name")
print("-" * 40)

# First conversation: tell it your name
response = llm.invoke("Hello! I'm Keeyong.")
print(f"LLM response: {response.content}")

# Second conversation: check whether it remembers the name
# → Since the LLM is stateless, it cannot remember the previous conversation
response = llm.invoke("What's my name?")
print(f"\nLLM response (name question): {response.content}")
print("\n⚠️  The LLM does not know the name — because each call is an independent API request.")
print("   Unless you pass the previous conversation, the LLM remembers nothing.")
