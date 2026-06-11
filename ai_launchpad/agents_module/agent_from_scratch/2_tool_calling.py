"""
Tools allow agents to take actions on the environment, retrieve additional context, and get feedback from the environment.

## Tool Calling with APIs
https://ai.google.dev/gemini-api/docs/function-calling

- Tool calling requires 5 total steps:
    1. Define the tool as a python function and send the function definition to the LLM model.
    2. The LLM calls the tool by returning a function_call response which includes the name of the tool and the arguments to pass to the tool.
    3. Parse the tool call arguments and execute the function.
    4. Send the tool output back to the LLM.
    5. The LLM returns a final response.

    See the guide above for a great illustration of this process.

- Some LLM providers like Google are introducing built-in tools which they implement and manage for you. We'll cover both here.

## Overall flow of this file

This file covers two ways an LLM can use tools.

### Part 1. Built-in Tools
Tools that the LLM provider implements and manages directly.
We only need to enable the tool; execution is handled automatically on the provider's servers.

    User question → [Gemini + Google Search enabled] → automatic search, then answer returned

### Part 2. Custom Tools (Function Calling)
An approach where we define the function and handle its execution ourselves.
The LLM only decides "which function to call with which arguments,"
while the actual function execution and result passing are handled by our code.

    [Step 1] Define the search_web() function (performs the actual Tavily search)
    [Step 2] Define the tool schema to pass to the model (function name/description/parameters)
    [Step 3] Pass the user question + tool list to the model
             → Instead of an answer, the model returns a request to "call search_web('...')"
    [Step 4] Parse the model's request and execute search_web() directly
             → Add the execution result to the conversation history
    [Step 5] Pass the conversation history including the search results back to the model
             → The model generates a final answer based on the search results

Key points:
- The LLM cannot execute functions directly. It only requests "call this function with these arguments."
- The actual execution is always handled by our Python code.
- Accumulate every step in the conversation history (contents) so the model can maintain context.
"""
from google import genai
from google.genai import types
from dotenv import load_dotenv
from langchain_tavily import TavilySearch
from datetime import date
import json
import os

load_dotenv()

client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
MODEL = "gemma-4-31b-it"
TODAY = date.today().isoformat()  # e.g.: "2026-06-01"

##########################################
# Built-in Tools
##########################################
# Tools that Google implements and manages directly.
# We don't need to define or execute functions; the model searches and incorporates results on its own.
# Note: the built-in Google Search tool is only supported on Gemini models, not on Gemma.

response = client.models.generate_content(
    model="gemini-2.5-flash-lite",
    contents="What was one positive news story from today?",
    config=types.GenerateContentConfig(
        tools=[types.Tool(google_search=types.GoogleSearch())],  # Enable the built-in Google Search tool
    ),
)
print("\n[Built-in Tool] Today's positive news:")
print(response.text)

# grounding_metadata: source info about which web pages the model referenced
# Only provided when built-in search is used
if response.candidates[0].grounding_metadata:
    print("\n[Source Info]")
    print(response.candidates[0].grounding_metadata.grounding_chunks)


##########################################
# Function (Custom Tool) Calling
##########################################
# Unlike built-in tools, this approach has us define the function and handle its execution.
# The LLM only decides "which function to call with which arguments,"
# while the actual execution is handled by our code (Python).
#
# Overall flow:
#   User question → [model] → function call request → [our code] execute function
#   → pass result to model → [model] → final answer

# Tavily: a web search API for AI agents. It cleans up search results into a form that's easy for an LLM to read.
# https://github.com/tavily-ai/langchain-tavily


# Step 1. Define the Python function to actually execute
# ----------------------------------------
# This function is the actual tool that will later run in response to the model's request.
def search_web(query: str):
    """Search the web and get back a list of search results including the page title, url, and the cleaned content of each webpage.

    Args:
        query: The search query.

    Returns:
        A dictionary of the search results.
    """
    tavily_search = TavilySearch(max_results=3, topic="general")
    response = tavily_search.invoke(input={"query": query})

    return response


# Test directly that the function works correctly
print("\n[Tavily Test] 'how to make a grilled cheese' search results:")
print(search_web("how to make a grilled cheese"))


# Step 2. Define the tool schema (documentation) to inform the model
# ----------------------------------------
# Since the model cannot see the Python code directly,
# we must separately describe the tool's name, description, and parameters as a JSON schema.
# The model reads this description to decide when and how to use the tool.
tools = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="search_web",
            description="Search the web and get back a list of search results including the page title, url, and the cleaned content of each webpage.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "query": types.Schema(
                        type=types.Type.STRING,
                        description="The search query.",
                    ),
                },
                required=["query"],
            ),
        )
    ]
)


# Step 3. Call the model along with the tool schema
# ----------------------------------------
# Send the user question to the model along with the list of available tools.
# If the model reads the question and decides "a search is needed," instead of answering directly
# it returns a response specifying which arguments to call the search_web function with.
contents = [
    types.Content(role="user", parts=[types.Part(text="What is the latest news about AI?")]),
]

config = types.GenerateContentConfig(
    system_instruction=f"Your name is Aura. You are a researcher. Today's date is {TODAY}. You have access to a tool called `search_web` that allows you to search the web. Do not rely on your own knowledge, always use the `search_web` tool to answer the user's questions.",
    tools=[tools],
)
response = client.models.generate_content(
    model=MODEL,
    contents=contents,
    config=config,
)
# The response at this point is not the final answer.
# It contains a function call request from the model, like "search_web('latest AI news')".
print("\n[Step 3] Model's function call request:")
print(response.candidates[0].content)

# Add the model's function call request to the conversation history (passed as context on the next call)
contents.append(response.candidates[0].content)


# Step 4. Parse the function call request and actually execute it
# ----------------------------------------
# Extract the function name and arguments the model requested, then execute the function ourselves.
# Add the execution result back to the conversation history so the model can see it.
function_call = None

for part in response.candidates[0].content.parts:
    if part.function_call:
        function_call = part.function_call  # The function call info the model requested

# Execute the actual function with the arguments the model requested
result = {"search_results": search_web(**dict(function_call.args))}

# Add the function execution result to the conversation history
# function_call.name lets the model identify which function the result is from
contents.append(
    types.Content(
        parts=[
            types.Part(
                function_response=types.FunctionResponse(
                    name=function_call.name,
                    response=result,
                )
            )
        ]
    )
)

print("\n[Step 4] Conversation history so far (user question → function call request → function execution result):")
for content in contents:
    print(content)
    print("\n-----\n")


# Step 5. Call the model again including the search results → generate the final answer
# ----------------------------------------
# Now the model can see the search results through the conversation history.
# It generates a final answer to the user's question based on the search results.
response = client.models.generate_content(
    model=MODEL,
    contents=contents,
    config=config,
)
print("\n[Step 5] Final answer:")
print(response.text)

# Add the final answer to the conversation history as well
contents.append(response.candidates[0].content)

print("\n[Full Conversation Flow] user question → function call → search results → final answer:")
for content in contents:
    print(content)
    print("\n-----\n")
