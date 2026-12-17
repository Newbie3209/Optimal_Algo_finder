# Algorithm Predictor (RAG)

Describe a programming problem and get a suggested method, its time complexity and a short reason. The app retrieves similar LeetCode problems and passes them to an LLM as context. It suggests an approach; it does not solve the problem.

## How it works

```
React UI -> POST /predict (FastAPI)
              |
              +-- semantic cache (cosine similarity >= 0.92) -> cached answer
              |
              +-- hybrid search in Pinecone (dense + BM25), top 20
              +-- cross-encoder rerank, top 5
              +-- LLM via OpenRouter, with fallback models
              +-- parse reply into method / complexity / explanation
```

| Part | Used |
|---|---|
| Frontend | React, Vite, Axios |
| Backend | FastAPI |
| Dense embeddings | `all-MiniLM-L6-v2` (384 dimensions) |
| Sparse embeddings | BM25 (`pinecone-text`) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Vector database | Pinecone serverless, index `leetcode-rag-hybrid` |
| LLMs, in fallback order | `deepseek/deepseek-v4-flash`, `qwen/qwen3.6-27b`, `openai/gpt-5-mini` |

## Project structure

```
app.py              API, prompt, LLM call, response parsing
index_data.py       One-time indexing of the dataset into Pinecone
src/embed.py        Data parsing, embeddings, BM25, reranker
src/query.py        Retrieval
src/pinecone_db.py  Pinecone index setup
src/cache.py        In-memory semantic cache
src/aggregator.py   Topic selection and context building
data/               problems.json and fitted BM25 parameters
frontend/           React app
embeddings.py       Standalone embedding helper (the API uses src/embed.py)
models.py           Script that lists OpenRouter model IDs
```

## Setup

You need Python, Node.js, a Pinecone API key and an OpenRouter API key.

### 1. Backend

```bash
git clone https://github.com/Newbie3209/RAG_Project_main_1.git
cd RAG_Project_main_1
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt requests
```

Create a `.env` file in the project root:

```
API_KEY=your_pinecone_api_key
OPENROUTER_API_KEY=your_openrouter_api_key
```

Keep this file out of version control.

### 2. Build the index (once)

```bash
python index_data.py
```

This fits BM25 on the dataset and uploads the vectors to Pinecone, creating the index if needed.

### 3. Run the API

```bash
uvicorn app:app --reload
```

### 4. Run the frontend

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

The frontend expects the API at `http://localhost:8000`.

## API

`POST /predict?problem_description=<text>`

```bash
curl -X POST -G "http://localhost:8000/predict" \
  --data-urlencode "problem_description=Find two numbers in an array that add up to a target"
```

Response shape:

```json
{
  "structured_data": { "topics": ["..."] },
  "prediction": { "method": "...", "complexity": "...", "explanation": "..." },
  "raw_llm_answer": "..."
}
```
