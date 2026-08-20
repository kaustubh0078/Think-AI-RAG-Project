# Advanced Programming RAG Assistant

A RAG-based AI assistant built to help users learn Python programming and general software engineering concepts. The assistant uses the official Python 3.14 documentation and a custom programming textbook as its knowledge base, providing highly accurate, hallucination-free explanations.

## Features
- **Accurate Explanations**: Uses Google Gemini 3.1 Flash Lite to generate clear, intelligent answers.
- **Strict Groundedness**: Refuses to answer out-of-domain questions or hallucinate answers not present in the knowledge base.
- **Custom Knowledge Base**: Ingests Python 3.14 tutorial texts and a custom textbook (covering Recursion, Design Patterns, Git, APIs, etc.), chunked with LangChain.
- **Semantic Vector Search**: Pinecone Vector Database with local HuggingFace embeddings (`all-MiniLM-L6-v2`) for cost-effective retrieval.
- **Premium UI**: A responsive, React-based chat interface featuring a ChatGPT-style dark mode, multi-chat sidebar history, and full Markdown rendering for code blocks and lists.

## Tech Stack
- **Backend**: Python, FastAPI, LangChain
- **Frontend**: React, Vite, react-markdown, Vanilla CSS
- **Vector DB**: Pinecone
- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2`
- **LLM**: Google Gemini (`gemini-3.1-flash-lite`)

## Setup Instructions

### Prerequisites
- Python 3.10+
- Node.js 18+
- Pinecone Account (Free Tier)
- Google Gemini API Key

### 1. Environment Setup
Create a `.env` file in the root directory and add your keys:
```env
GEMINI_API_KEY=your_gemini_api_key
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_INDEX_NAME=python-rag-index
```

### 2. Backend Setup
1. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run data ingestion (This chunks the local `data/` folder texts and uploads to Pinecone):
   ```bash
   python backend/ingest.py
   ```
4. Start the FastAPI server:
   ```bash
   uvicorn backend.main:app --reload
   ```

### 3. Frontend Setup
1. Open a new terminal and navigate to the `frontend` directory:
   ```bash
   cd frontend
   ```
2. Install dependencies:
   ```bash
   npm install
   ```
3. Start the Vite dev server:
   ```bash
   npm run dev
   ```

### 4. Running Evaluation
To reproduce the evaluation results:
```bash
python evaluation/evaluate.py
```
This uses LLM-as-a-judge to evaluate retrieval quality and groundedness.
