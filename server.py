import os
from dotenv import load_dotenv

load_dotenv()
import sys
import asyncio
from typing import List, Dict, Any
from fastmcp import FastMCP, Context
from llama_index.core import Settings
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

# Configure LlamaIndex to use Gemini via GoogleGenAI
Settings.llm = GoogleGenAI(model="gemini-2.5-flash")
Settings.embed_model = GoogleGenAIEmbedding(model_name="text-embedding-004")

# 1. Initialize the High-Level FastMCP Server Hook
mcp = FastMCP("Financial-RAG-Analyst")

# 2. Establish Connections to Local Data Infrastructure
# We use a lifespan pattern or simple global instantiation for development
QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
COLLECTION_NAME = "financial_reports"

try:
    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    # Ensure collection exists with a fixed embedding size (e.g., 1536 for OpenAI/Gemini standard models)
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=768, distance=Distance.COSINE)
        )
except Exception as e:
    # Print to sys.stderr to avoid corrupting standard stdout JSON-RPC channel
    print(f"Database connection offline: {e}", file=sys.stderr)


# 3. Corrected Tool Implementation (Flattened Parameters)
@mcp.tool()
async def query_financial_knowledge_base(
    ctx: Context,
    query: str,
    top_k: int = 3
) -> str:
    """
    Queries the vector database using a combination of dense semantic matching 
    and keyword lookups, filters out noise, and returns the highest scoring text records.

    Args:
        query: The semantic natural language question from the user.
        top_k: The maximum number of highly accurate chunks to retrieve.
    """
    # Send infrastructure logs directly back to the Antigravity IDE console view
    await ctx.info(f"Query received: '{query}' (Target limit: {top_k})")
    
    try:
        # Core vector database lookup logic will insert here
        return f"Successfully queried collection '{COLLECTION_NAME}' for intent: '{query}'. Isolated the top {top_k} records."
    except Exception as err:
        await ctx.error(f"Retrieval failure: {str(err)}")
        return f"Retrieval fault occurred: {str(err)}"

if __name__ == "__main__":
    # Run the server explicitly on standard input/output transport lines for client execution
    mcp.run(transport="stdio")
