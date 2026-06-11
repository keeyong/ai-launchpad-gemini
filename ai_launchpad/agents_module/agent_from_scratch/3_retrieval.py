"""
Retrieval is the process of retrieving context to incorporate into an LLM or AI agent conversation.

There are many ways to implement retrieval. In this tutorial, we will cover the most common method which involves using a vector database. This example shows how we can give an agent access to a product database.

## Retrieval with Vector Databases
- Vector databases are a type of database that stores data as vectors.
- Vectors are a numerical representation of data. In the context of AI, vectors are typically used to represent text or images.
- Vector databases are used for similarity search. This means finding the most similar vectors to a given query vector.
- Chroma is a popular open-source vector database.

## Overall flow of this file

This file covers how an LLM can search for products using a vector database as a tool.

### Overall structure

    [Part 1] Build the Knowledge Base
             - Convert product description text into embeddings (numeric vectors)
             - Store them in ChromaDB
             - Test similarity search

    [Part 2] Connect the LLM + search tool (Retrieval)
             - Define the search_products() function as a tool
             - User question → model requests a search_products call
             (See 2_tool_calling.py for the actual tool calling loop)

Key points:
- Embedding: the process of converting text into numeric vectors. Texts with similar meaning are located close together in vector space.
- Similarity search: convert the user question into a vector, then find the closest vectors (= most relevant documents) in the DB.
- ChromaDB's default embedding function declares onnxruntime as a dependency, but on Intel Mac + Python 3.13
  there is no compatible wheel, so it can't be installed. Here we use the Google Embedding API instead to bypass onnxruntime.
"""
from google import genai
from google.genai import types
from dotenv import load_dotenv
import chromadb
from chromadb import EmbeddingFunction, Documents, Embeddings
import os

load_dotenv()

client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
MODEL = "gemma-4-31b-it"


##########################################
# Part 1. Build the Knowledge Base
##########################################

# ChromaDB declares onnxruntime as a dependency of its default embedding function, but
# on Intel Mac + Python 3.13 there is no compatible wheel, so it can't be installed.
# Even if onnxruntime is never actually used, the chromadb package declares it as a dependency,
# so we skip its installation on Intel Mac via override-dependencies in pyproject.toml,
# and replace the embedding function with our own implementation using the Google Embedding API.
class GoogleEmbeddingFunction(EmbeddingFunction):
    def __init__(self):
        pass

    def __call__(self, input: Documents) -> Embeddings:
        result = client.models.embed_content(
            model="models/gemini-embedding-001",
            contents=input,
        )
        # Format required by chromadb: List[List[float]]
        return [e.values for e in result.embeddings]


chroma_client = chromadb.Client()

# Create a collection to store product data (retrieves it if it already exists)
collection = chroma_client.get_or_create_collection(
    name="products",
    embedding_function=GoogleEmbeddingFunction(),  # Use the Google Embedding API
)

# Store product description text in the DB
# upsert: update if the same id already exists, otherwise insert
collection.upsert(
    documents=[
        "SwiftStride Running Shorts: Engineered for peak performance, these lightweight running shorts feature a moisture-wicking fabric to keep you dry and comfortable. The built-in liner provides extra support, while a secure zippered back pocket is perfect for your keys or a small music device.",
        "AuraFlow Yoga Mat: Elevate your practice with the AuraFlow Yoga Mat. Its dual-sided non-slip surface offers superior grip and stability, allowing you to hold even the most challenging poses. Made from eco-friendly, high-density TPE material, it provides optimal cushioning for your joints.",
        "CoreFlex Training Hoodie: Stay warm without sacrificing mobility. The CoreFlex Training Hoodie is designed with a soft, breathable fleece that provides insulation while allowing for a full range of motion. Its athletic fit, thumbholes, and a three-panel hood offer comfort and a sleek look for your gym sessions or outdoor runs."
    ],
    ids=["1", "2", "3"]
)

# Similarity search test: return the 1 product most relevant to the question
results = collection.query(
    query_texts=["I just started running and I'm looking for some shorts."],
    n_results=1
)

print("\n[Similarity Search Test] 'I just started running and I'm looking for some shorts.'")
print(results)


##########################################
# Part 2. Connect the LLM + search tool (Retrieval)
##########################################
# Register search_products() as a tool the LLM can use.
# When a user question comes in, guide the LLM to call this tool instead of answering directly.

def search_products(query: str, num_results: int = 3):
    """Search the product database and get back a list of products.

    Args:
        query: The search query.
        num_results: The number of results to return, max is 3.

    Returns:
        A dictionary of the search results.
    """
    results = collection.query(
        query_texts=[query],
        n_results=min(num_results, 3)
    )
    return results


# Define the tool schema to pass to the model
tools = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="search_products",
            description="Search the product database and get back a list of products.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "query": types.Schema(
                        type=types.Type.STRING,
                        description="The search query.",
                    ),
                    "num_results": types.Schema(
                        type=types.Type.INTEGER,
                        description="The number of results to return, max is 3.",
                    ),
                },
                required=["query"],
            ),
        )
    ]
)

# Pass the user question and the tool list to the model together
contents = [
    types.Content(role="user", parts=[types.Part(text="I just started running and I'm looking for some shorts.")]),
]

config = types.GenerateContentConfig(
    system_instruction="Your name is Aura. You are a sales agent. You have access to a tool called `search_products` that allows you to search a product database. Do not rely on your own knowledge, always use the `search_products` tool to answer the user's questions.",
    tools=[tools],
)

response = client.models.generate_content(
    model=MODEL,
    contents=contents,
    config=config,
)

# You can see that the model requests a search_products call instead of answering directly.
# See 2_tool_calling.py for the actual tool calling loop (execute function → pass result → final answer).
print("\n[Model's Tool Call Request]")
print(response.candidates[0].content)
