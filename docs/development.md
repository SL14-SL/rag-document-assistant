
# Development and Verification

## Development checks

Install the locked development dependencies:

```bash
uv sync --locked --dev
```

Validate the bundled dataset, run linting and execute the test suite:

```bash
uv run python scripts/validate_dataset.py
uv run ruff check app.py src tests scripts
uv run pytest -q
```

Tests use substitutes for model and API calls. They do not require
a running Ollama service, downloaded embedding weights, or an API key.

For application execution, see [Installation and Setup](setup.md).

## Repository structure

| Path | Purpose |
|---|---|
| `app.py` | Streamlit application |
| `src/rag_document_assistant/ingestion/` | PDF ingestion and manifest generation |
| `src/rag_document_assistant/retrieval/` | Search and index persistence |
| `src/rag_document_assistant/generation/` | Prompts and generation providers |
| `src/rag_document_assistant/evaluation/` | Evaluation components |
| `src/rag_document_assistant/ui/` | Interface and runtime configuration |
| `documents/` | Editable Markdown document sources |
| `documents_pdf/` | Bundled PDF retrieval corpus |
| `evaluation/` | Evaluation questions and evidence references |
| `reports/` | Versioned evaluation findings |
| `scripts/` | Dataset, comparison, and verification utilities |
| `tests/` | Automated software tests |
| `.streamlit/` | Application theme |
| `.github/workflows/` | CI and Docker verification |
| `compose.yaml` | Bundled demo deployment |
| `compose.customer.yaml` | Separate document collection deployment |
| `artifacts/` | Generated indexes and reports |
| `customer_data/` | Local customer corpus and artifacts |
| `docs/` | Documentation and project presentation |

## Demonstration dataset

Nordlicht Software and all included company policies are fictional.

| Property | Value |
|---|---|
| Total documents | 25 |
| Active documents | 24 |
| Archived documents | 1 |
| Active indexed sections | 48 |
| Language | English |
| Fictional document snapshot | 2026-11-06 |
| Active policy effective date | 2026-10-01 |

The corpus includes deliberate exceptions, conflicting policies,
historical information, and information gaps.

The Markdown and PDF files represent the same documents.
Do not index both representations together.

Intentional document changes require updated manifest hashes,
index regeneration, and review of affected evaluation references.

The materials are not legal, tax, or operational advice.

## Recorded functional verification

Verification date: 2026-11-29.

| Validation | Recorded result |
|---|---|
| Ruff linting | Passed |
| Automated software tests | 182 passed |
| Docker image build and container health | Passed |
| OpenAI source evidence presentation | Passed |
| OpenAI conflicting document handling | Passed |
| OpenAI insufficient information handling | Passed |
| Docker local Ollama generation | Passed |
| Source PDF download and question reset | Passed |
| Generic PDF import and real-tokenizer chunking | Passed |
| Persisted customer index retrieval | 5/5 expected top-ranked sources |
| Customer Docker preparation and retrieval | Passed |
| Customer generation with both providers | Functionally verified |
| Read-only corpus and writable reports | Passed |
| Manifest, index, and report persistence | Passed |
| Changed PDF and stale index detection | Passed |
| Document updates without image rebuild | Passed |
| Automated demo and customer Docker smoke checks | Passed |
| Customer corpus capacity | 20 PDFs, 200 pages |
| Dense corpus stress test | 600 chunks |
| Fresh customer installation | Passed |
| Default OpenAI customer configuration | Passed |
| Customer configuration through `.env.example` | Passed |

For retrieval and generated answer-quality results, see
[Evaluation and Quality Assessment](evaluation.md).

Functional verification complements automated software tests.
It does not replace independent answer-quality assessment.

## Continuous integration

| Workflow | Purpose |
|---|---|
| [CI](../.github/workflows/ci.yml) | Linting and automated software tests |
| [Docker](../.github/workflows/docker.yml) | Image builds and container smoke checks |

The workflows do not execute live answer-quality evaluations
or paid OpenAI API requests.

## Generated and confidential artifacts

The default customer data directory is excluded from Git
and the Docker build context.

Do not commit customer documents, generated indexes,
confidential reports, or API credentials.

Custom corpus directories require equivalent exclusions
and appropriate access restrictions.
