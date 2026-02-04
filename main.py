from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import requests
import numpy as np
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Initialize FastAPI app
app = FastAPI(title="AI Personal Assistant", description="RAG-based chatbot with Ollama LLM")

# Initialize sentence transformer model for embeddings
model = SentenceTransformer('all-MiniLM-L6-v2')

# Initialize Pinecone
pinecone_api_key = os.getenv("PINECONE_API_KEY")
if not pinecone_api_key:
    raise ValueError("PINECONE_API_KEY environment variable not set. Please create a .env file with your Pinecone API key.")

pc = Pinecone(api_key=pinecone_api_key)

# Pinecone index configuration
INDEX_NAME = "ai-assistant-kb"
DIMENSION = 384  # all-MiniLM-L6-v2 embedding dimension

# Create Pinecone index if it doesn't exist
if INDEX_NAME not in pc.list_indexes().names():
    print(f"Creating Pinecone index: {INDEX_NAME}")
    pc.create_index(
        name=INDEX_NAME,
        dimension=DIMENSION,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

# Connect to the index
index = pc.Index(INDEX_NAME)

# Sample knowledge base (company-related documents)
knowledge_base = [
    "Our company was founded in 2010 and specializes in AI solutions.",
    "We have offices in New York, London, and Tokyo with over 500 employees.",
    "Our main products include AI chatbots, data analytics platforms, and automation tools.",
    "Customer support is available 24/7 via email, phone, and live chat.",
    "We follow agile development methodology with two-week sprints."
]

# Initialize Pinecone with knowledge base
def initialize_pinecone_data():
    """Initialize Pinecone with the knowledge base embeddings"""
    print("Generating embeddings for knowledge base...")
    doc_embeddings = model.encode(knowledge_base)
    
    # Clear existing data in index
    index.delete(delete_all=True)
    
    # Prepare vectors for upsert
    vectors = []
    for i, (doc, embedding) in enumerate(zip(knowledge_base, doc_embeddings)):
        vectors.append({
            "id": f"doc_{i}",
            "values": embedding.tolist(),
            "metadata": {"text": doc}
        })
    
    # Upsert vectors to Pinecone
    print("Upserting vectors to Pinecone...")
    index.upsert(vectors=vectors)
    print(f"Successfully upserted {len(vectors)} documents to Pinecone")

# Initialize the data on startup
initialize_pinecone_data()

# Request model for chat endpoint
class ChatRequest(BaseModel):
    query: str

# Response model for chat endpoint
class ChatResponse(BaseModel):
    answer: str
    context: str

def retrieve_relevant_document(query: str) -> str:
    """Retrieve the most relevant document from Pinecone"""
    query_embedding = model.encode([query]).tolist()
    
    # Search for the most similar document in Pinecone
    results = index.query(
        vector=query_embedding,
        top_k=1,
        include_metadata=True
    )
    
    if results['matches'] and results['matches'][0]['metadata']:
        most_relevant_doc = results['matches'][0]['metadata']['text']
        return most_relevant_doc
    else:
        return "No relevant information found in the knowledge base."

def call_ollama_llm(prompt: str) -> str:
    """Call Ollama API to generate response"""
    try:
        url = "http://localhost:11434/api/generate"
        payload = {
            "model": "llama3",
            "prompt": prompt,
            "stream": False
        }
        
        response = requests.post(url, json=payload, timeout=30)
        response.raise_for_status()
        
        result = response.json()
        return result.get("response", "Sorry, I couldn't generate a response.")
    
    except requests.exceptions.RequestException as e:
        print(f"Error calling Ollama: {e}")
        return "Error: Unable to connect to Ollama. Please make sure Ollama is running on localhost:11434."

@app.get("/")
async def read_root():
    """Serve the frontend HTML page"""
    return FileResponse("index.html")

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Main chat endpoint that implements RAG pipeline"""
    try:
        user_query = request.query
        
        # Step 1: Retrieve relevant context using RAG
        relevant_context = retrieve_relevant_document(user_query)
        
        # Step 2: Create prompt with context and query
        prompt = f"Context: {relevant_context} \n Question: {user_query} \n Answer:"
        
        # Step 3: Generate answer using Ollama LLM
        llm_response = call_ollama_llm(prompt)
        
        return ChatResponse(
            answer=llm_response,
            context=relevant_context
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred: {str(e)}")

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "model": "llama3", "knowledge_docs": len(knowledge_base)}

if __name__ == "__main__":
    import uvicorn
    print("Starting AI Personal Assistant with Pinecone...")
    print("Make sure:")
    print("1. Ollama is running with: ollama serve")
    print("2. llama3 model is installed with: ollama pull llama3")
    print("3. PINECONE_API_KEY is set in .env file")
    print("4. You have a Pinecone account with serverless index capability")
    uvicorn.run(app, host="0.0.0.0", port=8000)