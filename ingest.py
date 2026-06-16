import os
from dotenv import load_dotenv

load_dotenv()
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext, Settings
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

# Configure LlamaIndex to use Gemini via GoogleGenAI
Settings.llm = GoogleGenAI(model="gemini-2.5-flash")
Settings.embed_model = GoogleGenAIEmbedding(model_name="text-embedding-004")

# Ensure your host environment variable is set
# NOTE: The google-genai SDK reads GOOGLE_API_KEY, not GEMINI_API_KEY
if not os.environ.get("GOOGLE_API_KEY"):
    print("Warning: GOOGLE_API_KEY not detected. Set it with: export GOOGLE_API_KEY=your-key-here")

def run_ingestion():
    print("Initializing document ingestion pipeline...")
    
    # 1. Load documents natively using LlamaIndex reader
    if not os.path.exists("./data"):
        os.makedirs("./data")
        print("Created empty './data' directory. Place your 'quarterly_report.txt' here.")
        return

    documents = SimpleDirectoryReader("./data").load_data()
    print(f"Loaded {len(documents)} document containers from disk.")
    
    # 2. Establish connection directly to local Docker storage layer
    client = QdrantClient(host="localhost", port=6333)
    
    # 3. Build a structured Qdrant store wrapper WITH matching Sparse Configs
    vector_store = QdrantVectorStore(
        collection_name="financial_reports",
        client=client,
        enable_hybrid=True,               # Critical: Activates the missing structural sparse index
        fastembed_sparse_model="Qdrant/bm25" # Computes exact keyword frequencies locally
    )
    
    # 4. Map the storage configuration matrix
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    
    # EXPLICIT FIX: Instantiate the model directly 
    embed_model = GoogleGenAIEmbedding(model_name="text-embedding-004")
    
    # 5. Build index, split chunks, generate semantic vectors, and persist data
    print("Chunking documents, generating semantic vectors, and populating indices...")
    index = VectorStoreIndex.from_documents(
        documents, 
        storage_context=storage_context,
        embed_model=embed_model  # Pass it directly to override default routing
    )
    print("Ingestion complete! Data safely aligned for hybrid RAG search execution.")

if __name__ == "__main__":
    run_ingestion()
