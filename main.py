from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import requests
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import os

# Initialize FastAPI app
app = FastAPI(title="AI Personal Assistant", description="RAG-based chatbot with Ollama LLM")

# Initialize sentence transformer model for embeddings
model = SentenceTransformer('all-MiniLM-L6-v2')

# Sample knowledge base (company-related documents)
knowledge_base = [
    "Our company was founded in 2010 and specializes in AI solutions.",
    "We have offices in New York, London, and Tokyo with over 500 employees.",
    "Our main products include AI chatbots, data analytics platforms, and automation tools.",
    "Customer support is available 24/7 via email, phone, and live chat.",
    "We follow agile development methodology with two-week sprints."
]

# Create embeddings for the knowledge base
print("Generating embeddings for knowledge base...")
doc_embeddings = model.encode(knowledge_base)

# Create FAISS index for similarity search
embedding_dim = doc_embeddings.shape[1]
index = faiss.IndexFlatL2(embedding_dim)
index.add(doc_embeddings.astype('float32'))

# Request model for chat endpoint
class ChatRequest(BaseModel):
    query: str

# Response model for chat endpoint
class ChatResponse(BaseModel):
    answer: str
    context: str

def retrieve_relevant_document(query: str) -> str:
    """Retrieve the most relevant document from the knowledge base"""
    query_embedding = model.encode([query])
    query_embedding = query_embedding.astype('float32')
    
    # Search for the most similar document
    distances, indices = index.search(query_embedding, k=1)
    most_relevant_doc = knowledge_base[indices[0][0]]
    
    return most_relevant_doc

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
    print("Starting AI Personal Assistant...")
    print("Make sure Ollama is running with: ollama serve")
    print("And llama3 model is installed with: ollama pull llama3")
    uvicorn.run(app, host="0.0.0.0", port=8000)