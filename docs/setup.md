
# Installation and Setup

This guide describes how to run the bundled synthetic Nordlicht
document assistant demo locally or with Docker Compose.

## Requirements

- Git and a web browser.
- Docker and Docker Compose for containerized execution.
- Python 3.12 and uv for local execution.
- An OpenAI API key or a running Ollama service.

On Windows, WSL with Docker Desktop is recommended.

Clone the repository:

```bash
git clone https://github.com/SL14-SL/rag-document-assistant.git
cd rag-document-assistant
```

All commands assume the repository root as the working directory.

## Generation providers

### OpenAI API

Configure `OPENAI_API_KEY` before starting the application.

For zsh:

```bash
read -rs "OPENAI_API_KEY?OpenAI API key: "
export OPENAI_API_KEY
printf '\n'
```

For Bash:

```bash
read -rs -p "OpenAI API key: " OPENAI_API_KEY
export OPENAI_API_KEY
printf '\n'
```

The configured model is `gpt-5.4-2026-03-05`.

Questions and retrieved passages are sent to OpenAI.
The original PDFs are not uploaded. API requests incur usage charges.

Never commit credentials or Streamlit secrets.

### Local Ollama

Start Ollama and install the tested model:

```bash
ollama pull qwen2.5:14b
```

Local generation was tested on an Intel i7-8665U laptop with
approximately 32 GB RAM and CPU-only inference. It is functional
but slow.

After the initial downloads, retrieval and Ollama generation
can operate without an external model API.

## Run with Docker Compose

Configure the desired generation provider and start the application:

```bash
docker compose up -d --build
```

Open [http://localhost:8501](http://localhost:8501) and select
OpenAI API or Local Ollama in the sidebar.

The image includes the application, Python dependencies,
embedding model, bundled documents, and prepared semantic index.
The initial build does not make paid API requests.

Ollama remains outside the container. Compose connects through
`http://host.docker.internal:11434` by default.

Override the address if necessary:

```bash
OLLAMA_BASE_URL=http://your-ollama-host:11434 docker compose up -d
```

After changing the OpenAI API key, recreate the application container:

```bash
docker compose up -d --force-recreate app
```

### Health and logs

```bash
docker compose ps
curl --fail http://localhost:8501/_stcore/health
docker compose logs --tail=50 app
```

The health endpoint verifies web server availability, not model
availability or answer quality.

Answer reports are stored in the `answer-reports` named volume
and survive container recreation. Explicit volume removal deletes
these reports.

The application runs as a non-root user.

Stop the application:

```bash
docker compose down
```

Changes to the bundled documents require updated manifest hashes,
reviewed evaluation references, and an image rebuild.

## Run locally

Install dependencies and validate the bundled dataset:

```bash
uv sync --locked --dev
uv run python scripts/validate_dataset.py
```

Extract document sections and build the semantic index:

```bash
uv run python -m rag_document_assistant.ingestion
uv run python -m rag_document_assistant.retrieval.build_index
```

The initial build may download
`sentence-transformers/all-MiniLM-L6-v2`.

After the model is cached, rebuild the index offline if required:

```bash
HF_HUB_OFFLINE=1 uv run python \
    -m rag_document_assistant.retrieval.build_index --offline
```

The active index contains 48 sections from 24 documents.
The archived policy is excluded.

Configure the desired generation provider and start Streamlit:

```bash
HF_HUB_OFFLINE=1 uv run streamlit run app.py \
    --server.address 127.0.0.1
```

Open [http://localhost:8501](http://localhost:8501).

Outside Docker, Ollama defaults to `http://127.0.0.1:11434`.
Use `OLLAMA_BASE_URL` to override the address.

`HF_HUB_OFFLINE=1` applies to the embedding model and does not
disable explicitly selected OpenAI requests.

## Deployment boundaries

The application is intended for local, trusted-user environments.
It has no built-in authentication or document-level access control
and is not intended for direct public exposure.

See the [Architecture Guide](architecture.md) for system boundaries
and [Evaluation](evaluation.md) for quality assessment.
