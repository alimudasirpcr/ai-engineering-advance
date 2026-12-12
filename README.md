# AI Engineering Course, Part 2: code

This is the code typed on screen in **AI Engineering Course Part 2** on the YouTube channel **The Explainer**.

Part 1 built a RAG chatbot that answers questions from a symptoms PDF. Part 2 tests that same app properly and makes it production-grade. It is one project, improved in eight steps.

## Folders

Each folder is the complete code as it stands at the end of that chapter, so you can start from any chapter.

| Folder | Chapter | What is added |
|---|---|---|
| `00-part1-base` | Start | Where Part 1 ended |
| `01-golden-test-set` | 1 | 20 test questions (`golden.json`), hit rate and MRR (`eval_retrieval.py`) |
| `02-llm-judge-pytest` | 2 | An LLM judge for correctness and groundedness (`eval_answers.py`), pytest tests (`test_rag.py`), a rate limiter |
| `03-hybrid-search` | 3 | Keyword search (BM25) fused with vector search |
| `04-reranking` | 4 | A cross-encoder reranker |
| `05-memory-postgres` | 5 | Memory across chats: LangGraph store and checkpointer in Postgres (`app_agent.py`) |
| `06-fastapi-service` | 6 | A FastAPI service with tokens, cost and latency logged per answer (`main.py`) |
| `07-docker` | 7 | `Dockerfile`, `.dockerignore`, `requirements.txt` |
| `08-local-model-ollama` | 8 | A local model (Ollama, qwen3) as a fallback when Groq fails. **This is the final code.** |

The `steps` folders inside chapters 2, 5 and 6 hold the in-between versions shown in the video, including the ones that fail on purpose.

## What you need

- Python 3.13 or newer
- A free [Groq](https://console.groq.com) API key
- Docker Desktop, from chapter 5 on (Postgres) and for chapter 7
- [Ollama](https://ollama.com), only for chapter 8

## Run it

Work inside one chapter folder. These commands are for PowerShell on Windows.

```powershell
cd 08-local-model-ollama
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install pytest
```

`requirements.txt` exists from chapter 7 on. For an earlier chapter, install from `08-local-model-ollama\requirements.txt`; it covers every chapter.

Copy `.env.example` from the top of this repository into the chapter folder, rename it to `.env`, and put in your own Groq key. Never commit your `.env` file.

```powershell
python ingest.py            # read symptoms.pdf into the Chroma vector store
python eval_retrieval.py    # hit rate and MRR on the 20 questions
pytest test_rag.py          # the full test run with the LLM judge (takes a few minutes)
```

From chapter 5 on, start Postgres first (choose your own password and use the same one in `DATABASE_URL`):

```powershell
docker run -d --name aicourse2-postgres -e POSTGRES_PASSWORD=your-password -e POSTGRES_DB=aicourse -p 5442:5432 -v aicourse2-pgdata:/var/lib/postgresql/data postgres:17
python app_agent.py
```

From chapter 6 on, run the service and send it a question:

```powershell
fastapi dev main.py
curl.exe -X POST http://localhost:8000/chat -H "Content-Type: application/json" -d '{"user_id": "u1", "thread_id": "t1", "message": "What are the symptoms of gout?"}'
```

Chapter 7, in Docker:

```powershell
docker build -t aicourse2-api .
docker run -d --name aicourse2-api --env-file .env -e DATABASE_URL=postgresql://postgres:your-password@host.docker.internal:5442/aicourse -p 8010:8000 aicourse2-api
```

Chapter 8, the local model:

```powershell
ollama pull qwen3:4b
```

## Notes

- Your numbers will differ a little from the video. Model answers and judge scores change from run to run.
- `symptoms.pdf` is the 25-page sample document used in this course. It is test data for a coding project, **not medical advice**.
- The free Groq tier has rate limits. Chapter 2 shows how to stay under them.
