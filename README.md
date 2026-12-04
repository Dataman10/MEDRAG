# MedRAG – Medical Retrieval-Augmented Generation

**Project Owner:** Hitesh Moota  
**GitHub:** [@Dataman10](https://github.com/Dataman10)  
**LLM Provider:** Groq API  
**Vector Database:** Qdrant

## Overview

MedRAG is an evidence-grounded clinical guideline question-answering application built using Retrieval-Augmented Generation (RAG).

The application processes approved medical guideline PDFs and configured PubMed research results, converts their content into searchable document chunks, generates embeddings, and stores them in Qdrant.

When a user asks a medical question, MedRAG retrieves relevant information from the indexed documents and uses a Large Language Model (LLM) through the Groq API to generate a structured, evidence-grounded response.

The goal is to provide relevant medical research information with supporting evidence, source metadata, confidence information, and an educational-use disclaimer.

**LLM API choice:** This project uses the Groq API instead of the OpenAI API. Groq provides access to supported open-source and other available models through its API, including a free-tier option subject to usage limits.

MedRAG is an educational evidence assistant. It does not diagnose, prescribe, replace a clinician, or guarantee that indexed guidance is complete or current.

## Key Features

- Clinical guideline PDF ingestion using LlamaParse.
- Configurable PubMed abstract ingestion.
- Local embeddings using FastEmbed.
- Embedding model: `BAAI/bge-small-en-v1.5`.
- Qdrant-backed dense and hybrid retrieval.
- Groq API for LLM-based answer generation.
- Structured answers containing evidence, sources, and confidence.
- PDF source upload, deletion, listing, and reindexing.
- DeepEval evaluation for faithfulness, answer relevancy, and contextual relevancy.
- CLI interface for indexing and querying.
- FastAPI backend.
- Streamlit user interface.
- Docker Compose for local execution.
- AWS deployment assets for future production deployment.

## Technology Stack

| Component               | Technology             |
| ----------------------- | ---------------------- |
| Language                | Python                 |
| Backend                 | FastAPI                |
| Frontend                | Streamlit              |
| LLM Provider            | Groq API               |
| Vector Database         | Qdrant                 |
| Embeddings              | FastEmbed              |
| Embedding Model         | BAAI/bge-small-en-v1.5 |
| Document Parsing        | LlamaParse             |
| Medical Research Source | PubMed                 |
| RAG Framework           | LlamaIndex             |
| Evaluation              | DeepEval               |
| Containerization        | Docker                 |
| Dependency Management   | uv                     |
| Deployment              | AWS                    |

## Architecture

```mermaid
flowchart TB
    subgraph IF["Interfaces"]
        CLI["CLI"]
        API["FastAPI"]
        UI["Streamlit UI"]
    end

    SVC["RAGService"]

    subgraph CORE["RAG Core"]
        IDX["Indexer"]
        RET["Retriever"]
        GEN["Generator"]
    end

    subgraph MED["MedRAG"]
        CFG["Project Configuration"]
        ING["Document Ingestor"]
    end

    FE["FastEmbed"]
    QD[("Qdrant")]
    GROQ["Groq API"]

    UI --> API
    CLI --> SVC
    API --> SVC
    SVC --> CFG
    SVC --> ING
    SVC --> IDX
    SVC --> RET
    RET --> GEN
    IDX --> FE
    IDX --> QD
    RET --> QD
    GEN --> GROQ
```

The project follows a modular architecture.

- **Interfaces:** CLI, FastAPI, and Streamlit.
- **RAG Core:** Indexing, retrieval, generation, and shared services.
- **MedRAG Module:** Medical-specific configuration, prompts, metadata, and document ingestion.
- **Qdrant:** Stores document embeddings and metadata.
- **Groq:** Generates answers using retrieved medical context.

## Indexing Workflow

The indexing process converts raw medical information into searchable vector representations.

```mermaid
flowchart TD
    A["Medical Guideline PDFs"]
    B["PubMed Research"]
    C["Document Ingestion"]
    D["Document Parsing"]
    E["Metadata Enrichment"]
    F["Text Chunking"]
    G["FastEmbed"]
    H[("Qdrant Collection")]

    A --> C
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
```

### Indexing Steps

1. Load medical guideline PDFs and configured PubMed results.
2. Parse documents and extract their content.
3. Enrich documents with relevant metadata.
4. Split documents into smaller text chunks.
5. Generate embeddings using FastEmbed.
6. Store vectors and associated metadata in Qdrant.

Each document is enriched with metadata such as:

- `source_org`
- `specialty`
- `evidence_type`

## Query Workflow

When a user asks a medical question, the RAG pipeline retrieves relevant information and generates an answer using Groq.

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit
    participant API as FastAPI
    participant SVC as RAGService
    participant QD as Qdrant
    participant LLM as Groq API

    User->>UI: Ask a medical question
    UI->>API: POST /query
    API->>SVC: query(question)
    SVC->>QD: Retrieve relevant chunks
    QD-->>SVC: Evidence and metadata
    SVC->>LLM: Prompt + retrieved context
    LLM-->>SVC: Generated answer
    SVC-->>API: Answer + evidence + sources
    API-->>UI: JSON response
```

### Query Processing

1. User submits a medical question.
2. The system converts the question into a searchable representation.
3. Qdrant retrieves relevant document chunks.
4. Retrieved context is passed to the Groq-powered LLM.
5. The LLM generates a structured response.
6. The application returns the answer with supporting evidence and source information.

## Repository Structure

| Directory / File        | Purpose                                                                                          |
| ----------------------- | ------------------------------------------------------------------------------------------------ |
| `src/core/`             | Shared RAG services, indexing, retrieval, generation, schemas, evaluation, and source management |
| `src/projects/medrag/`  | Medical-specific configuration, prompts, metadata, and document ingestion                        |
| `src/api/main.py`       | FastAPI application and endpoints                                                                |
| `src/ui/app.py`         | Streamlit user interface                                                                         |
| `src/cli.py`            | CLI commands for indexing and querying                                                           |
| `eval/medrag/`          | Golden dataset and DeepEval evaluation                                                           |
| `docs/`                 | Deployment documentation                                                                         |
| `infra/cloudformation/` | AWS infrastructure templates                                                                     |
| `scripts/`              | Deployment and utility scripts                                                                   |
| `output/pdf/`           | Generated project documentation                                                                  |

## Prerequisites

Before running the project, install:

- Python 3.11 or newer.
- uv package manager.
- Docker and Docker Compose.
- Groq API key.
- LlamaCloud API key for guideline PDF parsing.

Additional API access and configuration may be required depending on the enabled features.

## Environment Configuration

Create a `.env` file in the project root.

```env
# Groq API
GROQ_API_KEY=your_groq_api_key

# Groq model
GROQ_MODEL=llama-3.3-70b-versatile

# LlamaParse
LLAMA_CLOUD_API_KEY=your_llama_cloud_api_key

# Qdrant
QDRANT_HOST=localhost
QDRANT_PORT=6333

# Project
ACTIVE_PROJECT=medrag
```

**Important:** `GROQ_MODEL` is an example model configuration. Use a model currently available to your Groq account. Ensure the application reads these environment variables and uses a Groq-compatible LLM client.

Never commit your actual API keys or populated `.env` files to GitHub.

### Why Groq API?

Groq is used as the LLM provider in this implementation instead of OpenAI.

Reasons for choosing Groq:

- Accessible free-tier API usage, subject to rate limits.
- Supports multiple available LLM models.
- API-based integration.
- Useful for learning and experimenting with LLM-powered applications.
- Helps keep initial experimentation costs low.

For production applications, API access and usage costs should be evaluated according to the selected provider, model, and deployment requirements.

## Quick Start – Docker

Clone your repository and navigate to the project directory.

```bash
git clone YOUR_REPOSITORY_URL
cd MedRAG
```

Create your environment file:

```bash
cp .env.example .env
```

Configure your Groq and LlamaCloud API keys in `.env`.

Build and start the application:

```bash
docker compose up -d --build
```

Once the services are running:

| Service               | URL                          |
| --------------------- | ---------------------------- |
| Streamlit UI          | http://localhost:8501        |
| FastAPI Documentation | http://localhost:8000/docs   |
| Health Endpoint       | http://localhost:8000/health |

Useful Docker commands:

```bash
docker compose ps

docker compose logs -f indexer api ui

docker compose down
```

## Configuration Reference

| Variable                          | Purpose                                |
| --------------------------------- | -------------------------------------- |
| `ACTIVE_PROJECT`                  | Selects the active project             |
| `GROQ_API_KEY`                    | Authentication for Groq API            |
| `GROQ_MODEL`                      | Selects the Groq model                 |
| `LLAMA_CLOUD_API_KEY`             | Authentication for LlamaParse          |
| `QDRANT_HOST`                     | Qdrant server hostname                 |
| `QDRANT_PORT`                     | Qdrant server port                     |
| `EMBEDDING_MODEL`                 | Embedding model                        |
| `EMBEDDING_OUTPUT_DIMENSIONALITY` | Embedding vector dimensions            |
| `EMBEDDING_BATCH_SIZE`            | Embedding batch size                   |
| `MAX_GUIDELINE_FILES`             | Maximum PDFs processed during indexing |
| `PUBMED_ENABLED`                  | Enables PubMed ingestion               |
| `PUBMED_QUERY_LIMIT`              | Number of PubMed queries               |
| `PUBMED_MAX_RESULTS`              | Maximum abstracts per query            |
| `CHUNK_SIZE`                      | Document chunk size                    |
| `CHUNK_OVERLAP`                   | Overlap between chunks                 |
| `VECTOR_STORE_QUERY_MODE`         | Retrieval mode                         |
| `SIMILARITY_TOP_K`                | Dense retrieval candidates             |
| `SPARSE_TOP_K`                    | Sparse retrieval candidates            |
| `HYBRID_ALPHA`                    | Dense/sparse retrieval weighting       |
| `API_BASE_URL`                    | Backend API URL                        |

The actual environment variable names and defaults should match the application's configuration classes and Docker Compose settings.

## API Reference

| Method | Endpoint               | Purpose                        |
| ------ | ---------------------- | ------------------------------ |
| GET    | `/health`              | Check application health       |
| GET    | `/sources`             | List available sources         |
| POST   | `/sources/upload`      | Upload a medical guideline PDF |
| DELETE | `/sources/{filename}`  | Delete an uploaded PDF         |
| POST   | `/sources/reindex`     | Rebuild the Qdrant collection  |
| POST   | `/query`               | Submit a medical question      |
| POST   | `/evals/medrag/run`    | Run RAG evaluation             |
| GET    | `/evals/medrag/latest` | Retrieve the latest evaluation |

## Local Development

Install dependencies:

```bash
uv sync --extra dev
```

Run code quality checks:

```bash
uv run --extra dev ruff check src/ tests/
```

Run tests:

```bash
uv run --extra dev pytest
```

Start Qdrant locally and configure the required environment variables.

Run indexing:

```bash
uv run python -m src.cli index --project medrag --skip-if-exists
```

Run a sample query:

```bash
uv run python -m src.cli query "What do guidelines say about first-line hypertension therapy?" --project medrag
```

The DeepEval integration test requires an indexed collection and model access. It may be skipped when the required dependencies are unavailable.

## Evaluation

MedRAG uses DeepEval to evaluate the quality of generated answers.

The evaluation focuses on:

- **Faithfulness:** Whether the generated answer is supported by retrieved context.
- **Answer Relevancy:** Whether the answer addresses the user's question.
- **Contextual Relevancy:** Whether the retrieved context is relevant to the question.

A golden dataset is used to evaluate the RAG pipeline consistently.

## Future Improvements

Potential improvements for the project include:

- Improving document retrieval quality.
- Adding more medical research sources.
- Improving metadata filtering.
- Implementing stronger input and output validation.
- Adding authentication and authorization.
- Improving evaluation coverage.
- Adding monitoring and logging.
- Optimizing retrieval and generation latency.
- Preparing the application for production deployment.

## Security and Medical Disclaimer

This project is developed for educational and research purposes.

- Do not expose API keys in source code.
- Do not commit `.env` files.
- Do not upload sensitive patient information.
- Add authentication and authorization before public deployment.
- Validate generated responses against their supporting sources.
- Medical information should be reviewed by qualified healthcare professionals.

MedRAG is not a substitute for professional medical advice, diagnosis, or treatment.

## Project Ownership

**Maintained by Hitesh Moota**

GitHub: [Dataman10](https://github.com/Dataman10)

This repository represents my implementation and learning journey in building an evidence-grounded medical RAG application using Python, LlamaIndex, Qdrant, FastEmbed, FastAPI, and Groq API.
