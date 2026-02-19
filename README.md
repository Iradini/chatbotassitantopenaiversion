# CHATBOT ASSISTANT

Minimal scaffold for a RAG chatbot with LangChain + LangServer

### Requirements

- Python 3.11

#### Create environment (venv)

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version

#### Create environment (conda)

conda create -n protmiorchatbot python=3.11
conda activate promtiorchatbot
python --version

## Install dependencies

python -m pip install -r requirements.txt

## Configuration

copy .env.example .env

## Health check

http://127.0.0.1:8000/health

## Deploy on Railway (3 services)

This project deploys as two services in **one Railway project:**

- **ui** (Streamlit, public)
- **backend** (LangServe/FastAPI, private)

### Service names (important for internal DNS)

- UI: `ui`
- Backend: `backend`

Railway internal DNS is:

- `http://backend.railway.internal:<PORT>`

### Environment variables

**UI service**

- `LANGSERVE_BASE_URL` = `http://backend.railway.internal:8000`
- `PORT` = provided by Railway

**Backend Service**

- `PORT` = `8000` (set explicitly for stable internal calls)
- `OPENAI_API_KEY` = `<your_key>`
- `OPENAI_MODEL` = `gpt-4o`
- `OPENAI_EMBED_MODEL` = `text-embedding-3-small`
- `VECTORSTORE_DIR` = `/data/storage`

### Live Demo

Open the **UI public URL** and chat.

### Volumes (important)

- **Backend**: mount a volume to `/data` so vectorstore persists.

### Notes

- Backend stay private. Only UI is public.
- If you need to rebuild the vectorestore, run the ingestion script in the backend service or during build (no recommended for large sites).
