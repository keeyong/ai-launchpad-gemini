"""
Short-term memory can be thought of as the working memory of an agent within a single conversation. Typically this just means the conversation history.

## Agent Loops
- This is a simplified example just to show you the mechanics of cycling through a back-and-forth conversation. It's more of a chatbot and it can only respond so it doesn't really have agency yet.
- A complete agent loop will include tool calling: the agent will be able to take actions in its environment, perceive the results, and then decide what to do next. In other words, it will have agency.

See the `Agents` section for more information.
https://www.anthropic.com/engineering/building-effective-agents

## Overall flow of this file

Short-term memory is memory within the current conversation.
Because an LLM is stateless, to remember previous messages you must pass the full conversation history on every call.

    while True:
        1. Receive user input
        2. Append to contents (conversation history)
        3. Pass the full history to the model → generate a response
        4. Append the response to the history
        5. Repeat (exit on 'exit'/'quit' input)

Key points:
- The contents list is the short-term memory. The longer the conversation, the bigger the list grows.
- When the program ends, contents disappears too — see 4_long_term_memory.py if you need long-term memory.
- There's no tool calling yet, so this isn't a true agent. That will be added in the next step.
"""
from google import genai
from google.genai import types
from dotenv import load_dotenv
import os

load_dotenv()

client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
MODEL = "gemini-2.5-flash"

config = types.GenerateContentConfig(
    system_instruction="Your name is Aura. You are a great friend and love banter. Always keep the conversation going and light-hearted.",
)

# Conversation history — messages accumulating here is the short-term memory
contents = []

# Loop where the user and agent take turns conversing
while True:
    user_input = input("\n\nUser: ")
    if user_input.lower() in ["exit", "quit"]:
        print("\n\nExit command received. Exiting...\n\n")
        break

    # Add the user message to the history
    contents.append(
        types.Content(role="user", parts=[types.Part(text=user_input)])
    )
    print(f"\n ----- 🥷 Human ----- \n\n{user_input}\n")

    # Pass the full conversation history to the model → generate a response while maintaining context
    response = client.models.generate_content(
        model=MODEL,
        contents=contents,
        config=config,
    )

    # Add the model response to the history (used as context on the next call)
    contents.append(response.candidates[0].content)
    print(f"\n ----- 🤖 Assistant ----- \n\n{response.text}\n")
