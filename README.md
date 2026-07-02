# AI Chatbot with RAG — Retrieval Augmented Generation

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![FastAPI](https://img.shields.io/badge/API-FastAPI-green)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)
![RAG](https://img.shields.io/badge/GenAI-RAG-purple)
![Vector Search](https://img.shields.io/badge/Vector%20DB-FAISS%20%7C%20Chroma-orange)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

A production-style **Retrieval Augmented Generation chatbot** that answers questions from a custom document knowledge base using document parsing, chunking, embeddings, vector search, and an LLM response layer.

The project is designed as a recruiter-facing **GenAI engineering portfolio project**. It includes a Streamlit chat interface, FastAPI backend, local offline demo mode, optional OpenAI/Claude integration, source citations, confidence scores, tests, Docker support, and professional documentation.

---
<img width="1361" height="632" alt="Screenshot 2026-07-02 225558" src="https://github.com/user-attachments/assets/ed698337-194c-48b9-aafe-aa5886237b17" />


## Executive Summary

Modern teams store critical knowledge inside PDFs, notes, policy documents, FAQs, course material, and internal manuals. Traditional keyword search often returns long documents without direct answers, while a plain LLM may hallucinate because it does not know the private document content.

This project solves that gap using **RAG**:

1. Documents are loaded and split into smaller searchable chunks.
2. Each chunk is converted into an embedding vector.
3. A user question is converted into a vector.
4. Similar document chunks are retrieved from the vector store.
5. The LLM generates an answer using only the retrieved context.
6. The final response includes citations and confidence signals.

---

## Business Problem

Manual document search is slow, repetitive, and error-prone. Students, employees, support teams, HR teams, and knowledge workers often waste time reading large documents to locate a small answer.

This chatbot acts as an intelligent document assistant that can:

- answer questions from uploaded documents;
- reduce manual search time;
- cite the source used for every response;
- provide a reusable GenAI pattern for enterprise knowledge systems;
- work with local fallback logic when an LLM API key is not available.

---

## Key Features

| Capability | Description |
|---|---|
| Document ingestion | Supports TXT, Markdown, PDF, and DOCX files |
| Chunking | Splits large documents into overlapping context windows |
| Embeddings | Supports local deterministic hashing embeddings and OpenAI embeddings |
| Vector search | Includes a simple vector store and optional FAISS/Chroma-ready architecture |
| RAG answer generation | Retrieves top-k chunks and generates grounded answers |
| Citations | Shows source file, chunk ID, score, and preview text |
| Streamlit UI | Interactive chatbot for non-technical users |
| FastAPI backend | REST API for `/ingest`, `/ask`, `/upload`, and `/health` |
| Offline demo mode | Runs without paid API keys using local extractive generation |
| API mode | Supports OpenAI and Anthropic/Claude providers through environment variables |
| Testing | Unit tests for chunking, embeddings, retrieval, and evaluation utilities |
| Docker support | Containerized API deployment path |

---

## Tech Stack

| Layer | Tools |
|---|---|
| Programming language | Python |
| API framework | FastAPI |
| UI framework | Streamlit |
| RAG orchestration | LangChain-ready architecture |
| Vector database | FAISS / Chroma / simple local vector store |
| Embeddings | Local hashing embeddings, OpenAI embeddings |
| LLM providers | Local extractive fallback, OpenAI, Anthropic Claude |
| Document parsing | pypdf, python-docx |
| Testing | Pytest |
| Deployment | Docker, Uvicorn, Streamlit Community Cloud-ready |

---

## System Architecture

![Architecture](assets/architecture.svg)

### Mermaid Architecture

```mermaid
flowchart LR
    U[User Question] --> UI[Streamlit UI / FastAPI]
    UI --> E[Question Embedding]
    E --> V[(Vector Store)]
    D[PDF / TXT / MD / DOCX Documents] --> L[Document Loader]
    L --> C[Text Chunker]
    C --> DE[Document Embeddings]
    DE --> V
    V --> R[Top-K Retrieved Chunks]
    R --> P[Grounded Prompt Builder]
    P --> LLM[LLM Provider: OpenAI / Claude / Local]
    LLM --> A[Answer with Citations]
    A --> UI
```

---

## How RAG Works

A normal chatbot answers mostly from the model's internal training knowledge. A RAG chatbot first searches a trusted knowledge base, then asks the LLM to answer using that retrieved context.

### Algorithm Flow

![Animated RAG Algorithm](assets/animated_rag_algorithm.svg)

### Step-by-Step Explanation

| Step | What happens | Why it matters |
|---|---|---|
| 1. Load documents | Read PDF, TXT, MD, or DOCX files | Brings private knowledge into the system |
| 2. Clean text | Remove noisy whitespace and normalize content | Improves chunk quality |
| 3. Chunk documents | Split long files into smaller overlapping sections | LLMs work better with focused context |
| 4. Generate embeddings | Convert text chunks into vectors | Vectors capture searchable meaning |
| 5. Store vectors | Save chunks and embeddings in a vector store | Enables fast similarity search |
| 6. Embed question | Convert the user question into a vector | Makes the question searchable |
| 7. Retrieve top-k chunks | Find the most similar document sections | Selects grounded context |
| 8. Build prompt | Combine question + retrieved chunks | Gives the LLM the right evidence |
| 9. Generate answer | LLM produces a response from context | Creates natural language output |
| 10. Show citations | Return source file, chunk ID, and confidence | Builds trust and traceability |

### Mermaid Algorithm View

```mermaid
sequenceDiagram
    participant User
    participant App
    participant Embedder
    participant VectorDB
    participant LLM

    User->>App: Ask question
    App->>Embedder: Convert question to vector
    Embedder-->>App: Query embedding
    App->>VectorDB: Similarity search
    VectorDB-->>App: Top-K chunks + scores
    App->>LLM: Prompt = question + retrieved chunks
    LLM-->>App: Grounded answer
    App-->>User: Answer + citations
```

---

## Folder Structure

```text
rag-chatbot-document-assistant/
│
├── api/
│   └── main.py                    # FastAPI service
│
├── app/
│   └── streamlit_app.py            # Streamlit chatbot UI
│
├── assets/
│   ├── architecture.svg            # Image-style architecture diagram
│   ├── animated_rag_algorithm.svg  # Animated algorithm graphic
│   ├── architecture.mmd            # Mermaid architecture source
│   └── rag_algorithm.mmd           # Mermaid algorithm source
│
├── data/
│   ├── documents/                  # Knowledge base documents
│   └── vector_store/               # Generated vector store files
│
├── notebooks/
│   └── 01_rag_experiment.ipynb     # Experiment notebook
│
├── src/
│   ├── chunking.py                 # Text splitting logic
│   ├── config.py                   # Configuration and paths
│   ├── document_loader.py          # PDF/TXT/MD/DOCX loaders
│   ├── embeddings.py               # Embedding providers
│   ├── evaluation.py               # RAG quality evaluation helpers
│   ├── ingest.py                   # CLI ingestion script
│   ├── llm_clients.py              # OpenAI/Claude/local LLM clients
│   ├── rag_pipeline.py             # End-to-end RAG workflow
│   └── vector_store.py             # Vector search backends
│
├── tests/                          # Unit tests
├── .env.example                    # API key and runtime settings template
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── pyproject.toml
└── README.md
```

---

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/rag-chatbot-document-assistant.git
cd rag-chatbot-document-assistant
```

### 2. Create a Virtual Environment

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

Mac/Linux:

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## Environment Setup

Copy the example file:

```bash
copy .env.example .env
```

For Mac/Linux:

```bash
cp .env.example .env
```

### Offline Demo Mode

The project runs without paid API keys using local embeddings and local extractive response generation:

```env
LLM_PROVIDER=local
EMBEDDING_PROVIDER=local_hashing
```

### OpenAI Mode

```env
LLM_PROVIDER=openai
EMBEDDING_PROVIDER=openai
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-4.1-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
```

### Claude Mode

```env
LLM_PROVIDER=anthropic
EMBEDDING_PROVIDER=local_hashing
ANTHROPIC_API_KEY=your_anthropic_api_key_here
ANTHROPIC_MODEL=claude-3-5-sonnet-latest
```

> Do not commit `.env` to GitHub. Keep API keys private.

---

## How to Run

### Option 1: Streamlit Chat UI

```bash
streamlit run app/streamlit_app.py
```

Open the app:

```text
http://localhost:8501
```

### Option 2: FastAPI Backend

```bash
uvicorn api.main:app --reload
```

Open API docs:

```text
http://127.0.0.1:8000/docs
```

### Option 3: Build Vector Index from CLI

```bash
python -m src.ingest --documents-dir data/documents
```

---

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Service health check |
| POST | `/ingest` | Build vector index from `data/documents` |
| POST | `/upload` | Upload documents and rebuild index |
| POST | `/ask` | Ask a question from indexed documents |

### Example `/ask` Request

```bash
curl -X POST "http://127.0.0.1:8000/ask" \
  -H "Content-Type: application/json" \
  -d '{"question":"Why are citations important in RAG?", "top_k":4}'
```

### Example Response

```json
{
  "question": "Why are citations important in RAG?",
  "answer": "Citations help users verify the answer, build trust, and reduce blind dependence on generated text.",
  "confidence": 0.41,
  "sources": [
    {
      "source": "company_faq.md",
      "chunk_id": "doc000_chunk000",
      "score": 0.41,
      "preview": "Citations help users verify the answer..."
    }
  ]
}
```

---

## Model and Retrieval Design

### Baseline Design

The project includes a fully offline baseline:

- `HashingEmbeddingModel` for deterministic local embeddings;
- `SimpleVectorStore` for local cosine-similarity search;
- `LocalExtractiveLLM` for answer generation without an API key.

This makes the project easy to run on any laptop and easy to test in CI.

### Production Upgrade Path

For production, use:

- OpenAI embeddings or another embedding model;
- FAISS or Chroma as the vector database;
- OpenAI or Claude as the generation provider;
- authentication and user-specific document permissions;
- prompt evaluation and feedback tracking.

---

## Testing

Run all tests:

```bash
pytest
```

Expected result:

```text
7 passed
```

The test suite validates:

- text chunking logic;
- metadata preservation;
- deterministic embeddings;
- vector similarity;
- RAG answer generation;
- empty question handling;
- keyword-based evaluation.

---

## Docker Deployment

Build and run the FastAPI service:

```bash
docker build -t rag-chatbot-document-assistant .
docker run -p 8000:8000 --env-file .env rag-chatbot-document-assistant
```

Using Docker Compose:

```bash
docker compose up --build
```

---

## Business Impact

This project demonstrates how GenAI can be converted into a practical enterprise workflow.

| Business Need | Project Solution |
|---|---|
| Faster knowledge lookup | Chat interface over private documents |
| Trustworthy answers | Source citations and retrieval scores |
| Lower hallucination risk | Prompting restricted to retrieved context |
| Flexible deployment | Streamlit, FastAPI, Docker |
| Cost-aware development | Offline local mode for demos and testing |
| Enterprise extensibility | API-first design and provider abstraction |

---

## Beginner-to-Advanced Learning Path

| Level | Implementation |
|---|---|
| Beginner | Load documents and ask simple questions |
| Intermediate | Add chunking, embeddings, similarity search, citations |
| Advanced | Add OpenAI/Claude providers, API backend, Docker, evaluation, deployment path |

---

## Future Enhancements

- Add user login and document-level permissions.
- Add persistent Chroma collections with metadata filtering.
- Add streaming answers in FastAPI and Streamlit.
- Add reranking using cross-encoder models.
- Add hallucination detection and answer-groundedness scoring.
- Add feedback buttons: helpful / not helpful.
- Add analytics dashboard for common questions and unresolved queries.
- Add deployment templates for Render, Railway, AWS, or Azure.

---

## Resume Bullet Points

- Built a RAG-based chatbot using document parsing, embeddings, vector search, and LLM generation to answer domain-specific questions with grounded citations.
- Developed a FastAPI backend and Streamlit chatbot UI supporting document upload, vector indexing, top-k retrieval, confidence scores, and source previews.
- Implemented provider abstraction for local offline inference, OpenAI, and Anthropic Claude, enabling cost-aware development and production-ready deployment.
- Designed modular GenAI architecture with testing, Docker support, API documentation, and a scalable vector database upgrade path.

---

## LinkedIn Project Post

I built an AI Chatbot with Retrieval Augmented Generation that answers questions from custom documents using embeddings, vector search, and an LLM response layer.

The project includes document ingestion, chunking, source citations, confidence scores, a Streamlit chat interface, FastAPI endpoints, Docker support, and an offline fallback mode for demos without API keys.

This helped me understand how GenAI applications move beyond simple chatbots into grounded, enterprise-ready knowledge assistants.

Tech stack: Python, FastAPI, Streamlit, LangChain-ready architecture, FAISS/Chroma-ready vector search, OpenAI/Claude integration.

---

## Disclaimer

This project is created for educational and portfolio purposes. It is not a replacement for legal, medical, financial, or compliance advice. In production environments, document access control, logging, security review, prompt evaluation, and privacy safeguards should be implemented carefully.

---

## Author

**Darshan Paapani**  
AIML Engineer Portfolio Project  
Focus areas: Generative AI, Retrieval Augmented Generation, Machine Learning Engineering, NLP, and production-ready AI applications.
