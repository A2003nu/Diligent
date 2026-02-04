# AI Personal Assistant - RAG Chatbot with Pinecone

A mini AI personal assistant web application using self-hosted LLM and RAG architecture with Pinecone vector database.

## Features

- **Backend**: FastAPI with Python
- **LLM**: Self-hosted Ollama with Llama3 model
- **Vector Database**: Pinecone cloud vector database
- **RAG Pipeline**: Retrieval-Augmented Generation
- **Frontend**: Simple HTML/JavaScript chat interface

## Prerequisites

1. **Install Ollama**: https://ollama.ai/
2. **Start Ollama server**: `ollama serve`
3. **Pull Llama3 model**: `ollama pull llama3`
4. **Create Pinecone account**: https://app.pinecone.io/
5. **Get Pinecone API key**: From your Pinecone dashboard

## Setup Instructions

1. **Install Python dependencies**:
```bash
pip install -r requirements.txt
```

2. **Configure Pinecone**:
```bash
# Copy the example environment file
cp .env.example .env

# Edit .env and add your Pinecone API key
# PINECONE_API_KEY=your_actual_api_key_here
```

3. **Run the application**:
```bash
python main.py
```

4. **Open your browser**: Go to http://localhost:8000

## Project Structure

- `main.py` - FastAPI backend with RAG pipeline and Pinecone integration
- `index.html` - Frontend chat interface
- `requirements.txt` - Python dependencies
- `.env.example` - Environment variable template

## How It Works

1. User sends a query through the web interface
2. Query is embedded using sentence-transformers (all-MiniLM-L6-v2)
3. Most relevant document is retrieved from Pinecone vector database
4. Context + query is sent to Ollama Llama3 model
5. Generated response is returned to the user

## API Endpoints

- `GET /` - Frontend interface
- `POST /chat` - Chat endpoint with RAG pipeline
- `GET /health` - Health check endpoint

## Pinecone Configuration

- **Index Name**: `ai-assistant-kb`
- **Dimension**: 384 (all-MiniLM-L6-v2 embedding dimension)
- **Metric**: Cosine similarity
- **Cloud**: AWS (serverless)
- **Region**: us-east-1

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

## Environment Variables

Create a `.env` file with the following:
```
PINECONE_API_KEY=your_pinecone_api_key_here
```

## Troubleshooting

- **Pinecone Connection Error**: Make sure your API key is correct and you have serverless index capability
- **Ollama Connection Error**: Ensure Ollama is running with `ollama serve`
- **Missing Model**: Install llama3 with `ollama pull llama3`