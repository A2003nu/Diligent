# AI Personal Assistant - RAG Chatbot

A mini AI personal assistant web application using self-hosted LLM and RAG architecture.

## Features

- **Backend**: FastAPI with Python
- **LLM**: Self-hosted Ollama with Llama3 model
- **Vector Database**: FAISS with sentence-transformers
- **RAG Pipeline**: Retrieval-Augmented Generation
- **Frontend**: Simple HTML/JavaScript chat interface

## Prerequisites

1. **Install Ollama**: https://ollama.ai/
2. **Start Ollama server**: `ollama serve`
3. **Pull Llama3 model**: `ollama pull llama3`

## Setup Instructions

1. **Install Python dependencies**:
```bash
pip install -r requirements.txt
```

2. **Run the application**:
```bash
python main.py
```

3. **Open your browser**: Go to http://localhost:8000

## Project Structure

- `main.py` - FastAPI backend with RAG pipeline
- `index.html` - Frontend chat interface
- `requirements.txt` - Python dependencies

## How It Works

1. User sends a query through the web interface
2. Query is embedded using sentence-transformers
3. Most relevant document is retrieved from FAISS vector database
4. Context + query is sent to Ollama Llama3 model
5. Generated response is returned to the user

## API Endpoints

- `GET /` - Frontend interface
- `POST /chat` - Chat endpoint with RAG pipeline
- `GET /health` - Health check endpoint

## Sample Knowledge Base

The app comes with 5 sample company-related documents:
- Company founding and specialization
- Office locations and employee count
- Main products and services
- Customer support availability
- Development methodology

## Testing the Application

Try these sample questions:
- "When was the company founded?"
- "What products do you offer?"
- "Where are your offices located?"
- "How can I contact customer support?"
- "What development methodology do you use?"