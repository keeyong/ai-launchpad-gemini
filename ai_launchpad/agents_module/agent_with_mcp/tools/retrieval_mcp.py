"""
Search and customer analysis MCP server (HTTP mode)

This file uses FastMCP to define an MCP server that provides product/FAQ search and customer analysis.
Since it runs in HTTP mode, it must be started in a separate terminal before running main.py.

How to run:
    uv run python tools/retrieval_mcp.py
    → starts the server at http://127.0.0.1:8001/mcp

MCP tools provided:
    - search_products: search the product DB
    - search_faq: search the FAQ DB

MCP resources provided (read-only data):
    - status://last_updated: the knowledge base's last updated date
    - user://profile/{user_id}: customer profile and purchase history

MCP prompts provided (prompt templates):
    - analyze_customer: generate an analysis prompt based on the customer's purchase history

For deployment: change the url in mcp_config.json to the deployed server address
to connect to this server from anywhere.
"""
from dotenv import load_dotenv
import json
import chromadb
from chromadb import EmbeddingFunction, Documents, Embeddings
from typing import Literal, Dict, List, Any
import os
from fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import PlainTextResponse
from google import genai

load_dotenv()

# ChromaDB declares onnxruntime as a dependency of its default embedding function,
# but on Intel Mac + Python 3.13 there is no compatible wheel, so it can't be installed.
# Replaced with a direct implementation using the Google Embedding API.
_genai_client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])

class GoogleEmbeddingFunction(EmbeddingFunction):
    def __init__(self):
        pass

    def __call__(self, input: Documents) -> Embeddings:
        result = _genai_client.models.embed_content(
            model="models/gemini-embedding-001",
            contents=input,
        )
        return [e.values for e in result.embeddings]

embedding_fn = GoogleEmbeddingFunction()

# Create the MCP server. name is used as a prefix when the client distinguishes tools
# e.g.: search_products → retrieval_search_products
mcp = FastMCP(name="retrieval")


# Health check endpoint for verifying server status (a custom HTTP route outside the MCP protocol)
# You can check the server status with curl http://127.0.0.1:8001/health
@mcp.custom_route("/health", methods=["GET"])
async def health_check(request: Request) -> PlainTextResponse:
    return PlainTextResponse("OK")


##########################################
# Build the knowledge base (ChromaDB)
##########################################
# Read JSON files from agent_from_scratch's knowledgebase/ folder and load them into ChromaDB

chroma_client = chromadb.Client()

# Compute the absolute path relative to this file (works regardless of where it's run from)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
knowledgebase_path = os.path.join(BASE_DIR, "../../agent_from_scratch/knowledgebase")

for collection in os.listdir(knowledgebase_path):
    collection_name = collection.split(".")[0]
    try:
        collection = chroma_client.get_or_create_collection(name=collection_name, embedding_function=embedding_fn)
        collection_data = json.load(open(f"{knowledgebase_path}/{collection_name}.json"))
        for item in collection_data:
            collection.upsert(
                documents=[json.dumps(item)],
                ids=[str(item["id"])],
                metadatas=[item["metadata"]],
            )
        print(f"[Knowledge base] Finished loading collection '{collection_name}' ({len(collection_data)} items)")
    except Exception as e:
        print(f"[Knowledge base] Failed to load '{collection_name}': {e}")


##########################################
# MCP tool definitions
##########################################

@mcp.tool()
def search_products(
        query: str,
        gender: Literal["men", "women"] | None = None,
        category: Literal["running", "gym", "yoga"] | None = None,
        num_results: int = 3) -> List[Dict[str, Any]]:
    """Search the product database and get back a list of products.

    Args:
        query: The search query.
        gender: The gender of the product. Can be one of "men" or "women".
        category: The category of the product. Can be one of "running", "gym", or "yoga".
        num_results: The number of results to return, max is 3.

    Returns:
        A dictionary of the search results.
    """
    where = {}
    if gender and category:
        where["$and"] = [{"gender": gender}, {"category": category}]
    elif category:
        where["category"] = category
    elif gender:
        where["gender"] = gender

    col = chroma_client.get_or_create_collection(name="products", embedding_function=embedding_fn)
    results = col.query(
        query_texts=[query],
        n_results=min(num_results, 3),
        where=where if where else None,
    )
    if not results["ids"][0]:
        return "No matching products found."
    return [json.loads(doc) for doc in results["documents"][0]]


@mcp.tool()
def search_faq(
        query: str,
        category: Literal["returns", "shipping", "discounts", "products"] | None = None,
        num_results: int = 3) -> List[Dict[str, Any]]:
    """Search the FAQ database and get back a list of answers.

    Args:
        query: The search query.
        category: The category of the question. Can be one of "returns", "shipping", "discounts", or "products".
        num_results: The number of results to return, max is 3.

    Returns:
        A dictionary of the search results.
    """
    where = {}
    if category:
        where["category"] = category

    col = chroma_client.get_or_create_collection(name="faq", embedding_function=embedding_fn)
    results = col.query(
        query_texts=[query],
        n_results=min(num_results, 3),
        where=where if where else None,
    )
    if not results["ids"][0]:
        return "No matching answers found."
    return [json.loads(doc) for doc in results["documents"][0]]


##########################################
# MCP resource definitions (read-only data)
##########################################
# Resources expose read-only data, like a GET request
# Unlike tools, they are for looking up data without side effects

@mcp.resource("status://last_updated")
def get_last_updated():
    """Returns the knowledge base's last updated date."""
    return "Last Updated: 2025-09-02"


##########################################
# Customer profiling and analysis
##########################################
# Read customer data from the CRM DB (JSON file) to build a profile
# In a real service this would integrate with an actual CRM such as Postgres or Salesforce

def _get_user_profile_data(user_id: int) -> Dict[str, Any]:
    """Internal function that looks up a customer's profile and purchase history from the CRM DB."""
    try:
        crm_path = os.path.join(BASE_DIR, "../crm_db/crm.json")
        with open(crm_path, "r") as f:
            crm_data = json.load(f)

        users = crm_data["users"]
        transactions = crm_data["transactions"]

        user = next((user for user in users if user["id"] == user_id), None)
        if user is None:
            raise ValueError(f"User with id {user_id} does not exist.")

        past_purchases = [p for p in transactions if p["user_id"] == user_id][:5]

        return {
            "id": user_id,
            "name": user["name"],
            "age": user["age"],
            "gender": user["gender"],
            "location": user["location"],
            "total_purchases": len(past_purchases),
            "total_amount_spent": sum([p["price"] for p in past_purchases]),
            "average_purchase_amount": sum([p["price"] for p in past_purchases]) / len(past_purchases),
            "past_purchases": [
                {"id": p["id"], "name": p["name"], "price": p["price"], "category": p["category"]}
                for p in past_purchases
            ]
        }
    except Exception:
        raise ValueError(f"User with id {user_id} does not exist.")


@mcp.resource("user://profile/{user_id}")
def get_user_profile(user_id: int) -> Dict[str, Any]:
    """Customer profile and purchase history resource. Looked up by user_id."""
    return _get_user_profile_data(user_id)


@mcp.prompt()
def analyze_customer(user_id: int) -> str:
    """
    Generates a customer analysis prompt.

    Reads the customer profile from the CRM DB and returns a prompt template the LLM can analyze.
    main.py passes this prompt to the LLM to generate customer insights.
    """
    try:
        profile = _get_user_profile_data(user_id)
    except ValueError:
        raise ValueError(f"User with id {user_id} does not exist.")

    return f"""
    You are a sales agent for an athletic apparel company called FitFlex. You are analyzing a customer's profile to provide insights to the sales team.

    Here is the customer's profile:
    {json.dumps(profile)}

    Your goal is to provide insights about the customer that can help you provide a highly personalized experience for the customer.

    Insights should include but are not limited to:
    1. Most common purchased categories.
    2. Most common purchased products.
    3. Most likely preferred colors.
    4. Most likely purchase amount range (low, high).
    5. Categories of products the customer might be interested in but has not purchased yet.
    6. Any other insights you can provide.

    Provide insights about the customer.
    """


if __name__ == "__main__":
    # Run the server in HTTP mode
    # This server must be started before running main.py
    # For deployment: change host to 0.0.0.0 and use the desired port
    print("[retrieval MCP server] Starting at http://127.0.0.1:8001/mcp ...")
    mcp.run(transport="http", host="127.0.0.1", port=8001)
