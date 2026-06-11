"""
Long-term memory allows agents to remember important context across different conversations and sessions.

## Memory Management
- In this simplified example, we will use a simple in-memory store (dictionary) to manage memories.
- In production, you would use a database like Postgres, MongoDB, or Redis for persistence.
- We're also giving the agent control over managing its own memories. This is a design choice. Sometimes it's better to manage memories externally to improve reliability, or use a combination of both.

## Overall flow of this file

By default, an LLM forgets everything once a conversation ends (stateless).
Long-term memory is a mechanism to solve this problem by storing important information in an external
store so it can be loaded again in new conversations.

    [Part 1] Define and test memory management functions
             - manage_memories(): create/update/delete memories
             - get_memories(): retrieve all stored memories

    [Part 2] First conversation - remembering new information
             - The user provides their name/relationship info
             - The model requests a manage_memories tool call
             - (See 2_tool_calling.py for the actual tool calling loop)

    [Part 3] Second conversation - recalling memories
             - Memories persist even when a new conversation starts
             - The model first calls get_memories to check past info, then answers

Key points:
- Memories are stored in a dictionary (dict), so they disappear when the program ends (in-memory).
- In a real service, you must store them in a DB (Postgres, Redis, etc.) for permanent persistence.
- An approach where the agent manages its own memories — the LLM decides when to save/delete.
"""
from google import genai
from google.genai import types
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Literal
import os

load_dotenv()

client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
MODEL = "gemma-4-31b-it"


##########################################
# Part 1. Define and test memory management functions
##########################################

# A dictionary to store memories (replace with a DB in a real service)
memories = {}


class Memory(BaseModel):
    id: int = Field(..., description="The id of the memory")
    content: str = Field(..., description="The content of the memory")


def manage_memories(
    action: Literal["create", "update", "delete"],
    id: int,
    content: str | None = None
):
    """Manage memories.

    Args:
        action (str): The action to perform. Can be one of "create", "update", or "delete".
        id (int): The id of the memory.
        content (str): The content of the memory. Only required when action is "create" or "update".

    Returns:
        The updated memories.
    """
    global memories
    if action == "create":
        memories[id] = content
    elif action == "update":
        if id not in memories:
            raise ValueError(f"Memory with id {id} does not exist.")
        if content is None:
            raise ValueError(
                f"Content cannot be None when updating memory with id {id}."
            )
        memories[id] = content
    elif action == "delete":
        if id not in memories:
            raise ValueError(f"Memory with id {id} does not exist.")
        del memories[id]
    return memories


def get_memories():
    """Get all memories.

    Returns:
        The memories.
    """
    return memories


# Test the memory functions
manage_memories(action="create", id=1, content="The user's name is Kenny.")
print("\n[Test] Memory created:", memories)

manage_memories(action="update", id=1, content="The user's name is Bob.")
print("[Test] Memory updated:", memories)

manage_memories(action="delete", id=1)
print("[Test] Memory deleted:", memories)


##########################################
# Part 2. First conversation - remembering new information
##########################################
# When the user provides new information, the model requests a manage_memories tool call.
# At this point you would follow the tool calling loop to actually execute the function
# and pass the result back to the model, but here we only check the request.

# Define the tool schema
tools = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="manage_memories",
            description="Create, update, or delete memories.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "action": types.Schema(
                        type=types.Type.STRING,
                        description="The action to perform. Can be one of 'create', 'update', or 'delete'.",
                    ),
                    "id": types.Schema(
                        type=types.Type.INTEGER,
                        description="The id of the memory.",
                    ),
                    "content": types.Schema(
                        type=types.Type.STRING,
                        description="The content of the memory. Only required when action is 'create' or 'update'.",
                    ),
                },
                required=["action", "id"],
            ),
        ),
        types.FunctionDeclaration(
            name="get_memories",
            description="Get all memories.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={},
            ),
        ),
    ]
)

SYSTEM_INSTRUCTION = (
    "Your name is Aura. You are a personal assistant and your job is to help the user with general tasks, "
    "questions, and requests. In order to perform your job well, you need to keep track of important information "
    "about the user. You have access to a tool called `manage_memories` that allows you to create, update, or "
    "delete memories. Use this tool to keep track of important personal information about the user. Examples of "
    "important information includes, but is not limited to, personal details, work-related details, personal "
    "preferences, relationships, and goals. Every time you learn new information about the user, you should "
    "create a new memory. You also have access to a tool called `get_memories` that allows you to retrieve all "
    "memories. You should always use this tool to retrieve all memories which may have important context, "
    "before responding to the user."
)

contents = [
    types.Content(
        role="user",
        parts=[types.Part(text="Remember that my name is Kenny and my wife's name is Nancy.")],
    ),
]

config = types.GenerateContentConfig(
    system_instruction=SYSTEM_INSTRUCTION,
    tools=[tools],
)

response = client.models.generate_content(
    model=MODEL,
    contents=contents,
    config=config,
)

# Confirm that the model requested a manage_memories tool call
# See 2_tool_calling.py for the actual tool calling loop (execute function → pass result → final answer)
print("\n[Part 2] First conversation - model's tool call request:")
print(response.candidates[0].content)


##########################################
# Part 3. Second conversation - recalling memories
##########################################
# A new conversation has started, but the information remains in the memory store (memories dict).
# You can see the model first call get_memories to check past info before answering.

# Assume the agent stored memories in a previous conversation
manage_memories(action="create", id=1, content="The user's name is Kenny.")
manage_memories(action="create", id=2, content="Kenny's wife's name is Nancy.")
print("\n[Part 3] Stored memories:", memories)

# Start a new conversation - the previous conversation contents are gone, but memories persist
contents = [
    types.Content(
        role="user",
        parts=[types.Part(text="Do you remember my wife's name?")],
    ),
]

# A 500 error may be a transient server error, so retry up to 3 times
import time
for attempt in range(3):
    try:
        response = client.models.generate_content(
            model=MODEL,
            contents=contents,
            config=config,
        )
        break
    except Exception as e:
        print(f"[Retry {attempt+1}/3] Error: {e}")
        if attempt < 2:
            time.sleep(3)

# Instead of answering directly, the model first calls get_memories to check the stored memories
print("\n[Part 3] Second conversation - model's tool call request:")
print(response.candidates[0].content)
