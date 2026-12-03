
# Technical Architecture

The document assistant combines PDF ingestion, local semantic
retrieval, configurable language-model generation, and source
evidence presentation.

See the [README](../README.md#architecture) for the system diagram.

## Document preparation

The application supports two ingestion modes:

- Structured sections from the bundled Nordlicht demonstration.
- Generic text-based PDF ingestion for separate document collections.

Document manifests record IDs, titles, relative PDF paths,
versions, status, and SHA-256 checksums.

Unknown versions are represented as `unknown`.
The status `active` indicates inclusion in the search corpus,
not verified document validity.

Archived documents are excluded from the active index.

Generic ingestion preserves one-based PDF page references and
uses token-aware overlapping passages.

| Chunking parameter | Value |
|---|---:|
| Normal passage token budget | 200 |
| Token overlap | 30 |

Titles and headings are included in token-budget calculations.

OCR, encrypted PDFs, unreadable pages, and nested PDF directories
are unsupported. Complex tables and layouts require individual review.

## Retrieval

Semantic retrieval uses the locally executed embedding model:

`sentence-transformers/all-MiniLM-L6-v2`

Active document passages are embedded during index preparation.
The resulting semantic index is persisted and reused.

The application retrieves the five most relevant passages
for each question.

BM25 is available as a separate evaluation baseline.
The application does not currently use hybrid ranking.

## Question-answering pipeline

1. Verify corpus and index consistency.
2. Retrieve the five most relevant source passages.
3. Construct the grounded generation prompt.
4. Send the question and passages to the selected provider.
5. Check detected source IDs against the supplied passages.
6. Display the answer and original source evidence.
7. Save an answer report.

Each question is independent. Conversational memory is not
implemented.

## Generation providers

| Provider | Configuration |
|---|---|
| OpenAI | Responses API, `gpt-5.4-2026-03-05` |
| Ollama | Local generation, tested with `qwen2.5:14b` |

Both providers share the retrieval and prompt construction pipeline.

OpenAI is the default provider for separate customer deployments.
Ollama requires environment-specific model and hardware validation.

Provider failures do not trigger automatic fallback.

With OpenAI, questions and retrieved passages are transmitted
to the API, but the original PDF files are not uploaded.

## Source evidence

The interface displays the generated answer together with original
retrieved passages, document titles, versions, page references,
and downloadable PDFs.

Source ID checks verify whether detected references correspond
to supplied source IDs.

They do not establish factual support, answer completeness,
or whether all relevant conditions were included.

The prompt encourages explicit handling of conflicting documents
and insufficient information. This behavior is evaluated but
cannot be guaranteed for arbitrary inputs.

## Corpus integrity and caching

The search model and semantic index remain cached in Streamlit.

Before a new request, the manifest and active PDF checksums
are verified. Changes to the manifest or index invalidate
the relevant cache key.

Checksum mismatches and stale indexes prevent new answer generation.

Intentional corpus updates require manifest regeneration,
index rebuilding, and a review of evaluation references.

Document and passage IDs may change after corpus modifications.
Historical reports must be interpreted using their original
document and generation configuration.

## Deployment and persistence

The bundled demo includes the application, embedding model,
synthetic documents, and prepared index in one Docker image.

Separate customer deployments support:

- Independent document collections, manifests, and indexes.
- Offline containerized document preparation.
- Read-only document and index mounts.
- Separate writable answer report directories.
- Non-root application execution.
- Configurable generation provider restrictions.
- Document updates without application image rebuilding.

Reports contain questions, evidence, answers, timings,
and provider metadata. They may contain confidential information.

## Design boundaries

The application does not implement user authentication,
document-level authorization, multi-tenant access control,
or network-level provider isolation.

Application-level provider restrictions do not enforce
network egress restrictions.

Separate corpus directories are not a complete multi-tenant
security boundary.

The application is intended for local, trusted-user deployments.
Production use requires environment-specific security, privacy,
monitoring, backups, and operational procedures.

See [Evaluation](evaluation.md) for validated capabilities
and known quality limitations.
