
# Document Assistant with Source Citations and Evaluation

[![CI](https://github.com/SL14-SL/rag-document-assistant/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/SL14-SL/rag-document-assistant/actions/workflows/ci.yml)
[![Docker Build](https://github.com/SL14-SL/rag-document-assistant/actions/workflows/docker.yml/badge.svg?branch=main)](https://github.com/SL14-SL/rag-document-assistant/actions/workflows/docker.yml)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](https://docs.docker.com/compose/)

A retrieval-augmented generation (RAG) application for querying
company documents using natural-language questions, built with
**Python, Streamlit, Sentence Transformers, OpenAI, and Ollama**.

The project demonstrates how existing PDF documents can be made
accessible through an AI assistant that presents generated answers
alongside original source passages, page references, and downloadable
documents.

It supports both a bundled fictional company corpus and separate
customer document collections, with configurable generation providers,
repeatable evaluation, and containerized deployment.

## Business Value

Company knowledge is often distributed across policy documents,
manuals, and internal guidelines, making relevant information
difficult and time-consuming to find.

This project demonstrates how document-based AI assistance can
simplify access to existing knowledge while keeping the original
source material available for review.

- **Less manual searching:** Retrieve relevant information from
  existing PDF documents through natural-language questions.
- **Traceable answers:** Review original source passages,
  page references, and downloadable documents.
- **Transparent limitations:** Surface conflicting information
  and acknowledge insufficient evidence.
- **Flexible deployment:** Choose between API-based generation
  and local language models according to operational requirements.
- **Repeatable quality assessment:** Evaluate retrieval performance
  and answer quality against predefined questions and evidence.

The solution can serve as a foundation for customer-specific
document assistants and internal knowledge management applications.

## Application Preview

### Answer with source evidence

![Answer with original source passage and PDF download](docs/images/answer-with-sources.png)

The application presents generated answers alongside the original
source passages, including document titles, versions, page references,
and downloadable PDFs.

### Conflicting documents

![Conflicting backup retention policies](docs/images/conflicting-sources.png)

The assistant is designed to identify conflicting source information
rather than silently selecting one of the available statements.

### Insufficient information

![Explicit information gap for annual leave entitlement](docs/images/insufficient-information.png)

The assistant is designed to acknowledge when the supplied documents
do not establish an answer.

### Project Case Studies

- [English Case Study (PDF)](docs/rag_document_assistant_case_study_en.pdf)
- [Deutsche Case Study (PDF)](docs/rag_document_assistant_case_study_de.pdf)

## Features

### Document Processing and Retrieval

- Structured and generic text-based PDF ingestion.
- Automatic document manifest generation and SHA-256 checksums.
- Token-aware overlapping passages with page references.
- Local semantic retrieval and persisted indexes.
- Separate document collections and evaluation baselines.

### Answer Generation and Evidence

- OpenAI generation through the Responses API.
- Optional local generation through Ollama.
- Shared retrieval and prompt construction pipeline.
- Source ID checks and original source passages.
- Downloadable PDFs and persistent answer reports.
- Prompt-based handling of conflicting and insufficient evidence.

### Reliability and Deployment

- Corpus integrity checks and stale-index detection.
- Cached embedding model and semantic index.
- Reproducible Docker Compose deployments.
- Non-root container execution.
- Read-only customer documents and indexes.
- Configurable generation provider restrictions.
- Customer document updates without rebuilding the application image.
- Automated software tests and container smoke checks.

## Architecture

```mermaid
flowchart TD
    subgraph PREP["Document Preparation"]
        A[PDF Documents] --> B[Ingestion and Chunking]
        B --> C[Local Embedding Model]
        C --> D[(Semantic Index)]
    end

    subgraph QA["Question Answering"]
        E[User Question] --> F[Corpus and Index Verification]
        D --> F
        F --> G[Semantic Retrieval]
        G --> H[Top 5 Source Passages]
        H --> I[Prompt Construction]
        I --> J{Generation Provider}

        J -->|API| K[OpenAI]
        J -->|Local| L[Ollama]

        K --> M[Source ID Checks]
        L --> M

        M --> N[Answer and Source Evidence]
        H --> N
        N --> O[(Answer Reports)]
    end

    classDef infrastructure fill:#E8F0ED,stroke:#8BA99E,color:#123B35
    classDef automation fill:#D8F3E8,stroke:#00866E,color:#123B35
    classDef success fill:#00866E,stroke:#006B58,color:#FFFFFF

    class A,D,E,K,L,O infrastructure
    class B,C,F,G,H,I,J,M automation
    class N success
```

Document preparation and question answering are separate processes.

The language model receives the user question and selected source
passages rather than directly searching the entire document collection.

Source ID checks verify whether detected references correspond to
supplied passages. They do not establish factual correctness or
answer completeness.

See [Technical Architecture](docs/architecture.md) for additional
implementation details.

## Technology Stack

| Component | Technology |
|---|---|
| Application | Python 3.12 |
| User interface | Streamlit |
| Semantic embeddings | Sentence Transformers, all-MiniLM-L6-v2 |
| Retrieval | Local semantic search, BM25 evaluation baseline |
| API generation | OpenAI Responses API |
| Local generation | Ollama |
| Environment management | uv |
| Testing and quality | pytest, Ruff |
| Deployment | Docker Compose |
| CI | GitHub Actions |

## Quick Start

The bundled Nordlicht demonstration includes a fictional company
document collection with deliberate exceptions, conflicting policies,
and information gaps.

### 1. Clone the repository

```bash
git clone https://github.com/SL14-SL/rag-document-assistant.git
cd rag-document-assistant
```

### 2. Configure a generation provider

The demonstration supports:

- **OpenAI API:** Requires an API key and available API credit.
- **Local Ollama:** Requires a running Ollama service and a suitable
  generation model.

See [Installation and Setup](docs/setup.md) for provider configuration.

### 3. Start the application

```bash
docker compose up -d --build
```

Open [http://localhost:8501](http://localhost:8501) and select the
configured generation provider in the sidebar.

The Docker image contains the bundled documents, embedding model,
and prepared semantic index.

### 4. Explore the demonstration

Example questions:

- How many days per week may I work remotely?
- Can I book a hotel in Germany for EUR 140 per night?
- How long are internal knowledge platform backups retained?
- How much annual leave am I entitled to?

Review the generated answers together with their original
source passages.

For local installation, provider configuration, health checks,
and shutdown instructions, see
[Installation and Setup](docs/setup.md).

## Customer Document Support

The application also supports separate collections of text-based
PDF documents without requiring the structure or metadata of
the bundled demonstration.

Customer configurations support:

- Independent document manifests and semantic indexes.
- Token-aware PDF processing with page-level references.
- Offline containerized document preparation.
- Read-only documents and indexes with separate answer reports.
- Configurable OpenAI or Ollama generation.
- Document updates without application image rebuilding.

Customer-specific deployments require document assessment,
configuration, and quality validation.

## Evaluation and Verification

The customer deployment was evaluated using the independent
synthetic Westbridge Manufacturing document corpus.

| Metric | Recorded result |
|---|---:|
| PDF documents | 20 |
| Total pages | 200 |
| Evaluation questions | 10 |
| Evidence recall@5 | 100% |
| OpenAI answer evaluation | 10/10 correct and complete |
| Initial Ollama answer evaluation | 9/10 correct and complete |
| Dense corpus stress test | 600 chunks |

The OpenAI evaluation used the `grounded-v1.4` generation prompt.

The initial Ollama evaluation used `grounded-v1.3` and identified
a failure in conflicting document handling. A targeted retest
with `grounded-v1.4` corrected the investigated conclusion but
did not constitute a complete independent reevaluation.

OpenAI is the default customer generation provider. Local generation
requires customer-specific model and hardware validation.

The project also includes automated software tests, linting,
Docker image builds, and container smoke checks.

Recorded functional verification on 2026-11-29 included
182 passing automated software tests.

See:

- [Evaluation and Quality Assessment](docs/evaluation.md)
- [Customer Corpus Evaluation](reports/answer-evaluation/customer-validation.md)
- [Corpus Capacity Validation](reports/customer-corpus-validation.md)

These results describe tested synthetic configurations.
They do not establish guaranteed answer quality for arbitrary
real-world documents.

## Documentation

| Guide | Content |
|---|---|
| [Installation and Setup](docs/setup.md) | Local installation, Docker, and generation providers |
| [Technical Architecture](docs/architecture.md) | Ingestion, retrieval, generation, and corpus integrity |
| [Evaluation](docs/evaluation.md) | Current and historical quality assessment |
| [Development and Verification](docs/development.md) | Repository structure, tests, and functional verification |

## Demo Scope

The bundled Nordlicht company documents and the Westbridge
evaluation corpus are synthetic.

The project demonstrates a production-oriented document assistant
architecture within a local, trusted-user deployment.

Current limitations include:

- Generated answers may omit important conditions or process steps.
- Valid source IDs do not guarantee factual support or completeness.
- Each question is independent; conversational memory is not implemented.
- OCR and encrypted PDFs are unsupported.
- Complex layouts and tables require individual review.
- User authentication and document-level access control are not implemented.

Production deployments require environment-specific security,
privacy controls, access management, monitoring, and operational
procedures.

The application is not intended for direct public exposure.

See [Technical Architecture](docs/architecture.md) and
[Evaluation](docs/evaluation.md) for additional system boundaries.

## Usage

This repository is provided for portfolio, demonstration
and evaluation purposes.

Local execution for technical evaluation is permitted.

Commercial use, redistribution and incorporation into
third-party products require prior written permission,
except where otherwise permitted by applicable law
or existing license rights.
