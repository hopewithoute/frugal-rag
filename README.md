# Frugal-RAG Engine

Multi-hop context retrieval via sparse graph walking. Frugal-RAG Engine is a cost-effective, high-performance RAG service that constructs a bipartite graph of chunks and entities, running bounded Personalized PageRank (PPR) over sparse matrices to find relevant multi-step contexts.

## Architecture

```
Vector Search + BM25
        +
Entity Inverted Index
        +
Bipartite Sparse Graph Walking
        +
Bounded Personalized PageRank
```

## Setup & Installation

1. **Install dependencies**:
   ```bash
   pip install -e .
   python -m spacy download en_core_web_sm
   ```

2. **Setup database**:
   ```bash
   psql -f scripts/schema.sql <database_url>
   ```

3. **Copy and configure env**:
   ```bash
   cp .env.example .env
   # Edit .env with your database URL and API keys
   ```

4. **Run server**:
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8002 --reload
   ```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| GET | `/metadata` | Service metadata and config |
| POST | `/ingest/document` | Ingest a document |
| POST | `/retrieve` | Retrieve contexts for a query |
| POST | `/graph/compile` | Compile COO edges to CSR/CSC snapshot |
| GET | `/graph/snapshot/active` | Get active snapshot info |
| DELETE | `/documents/{id}` | Soft delete a document |

## Running with Docker

Build and run the Docker image:
```bash
docker build -t frugal-rag .
docker run -p 8002:8002 --env-file .env frugal-rag
```
