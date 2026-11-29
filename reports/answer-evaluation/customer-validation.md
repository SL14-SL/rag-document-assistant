# Customer Corpus Evaluation

## Dataset and Configuration

- Westbridge Manufacturing: 20 synthetic PDFs, 200 pages, 206 chunks.
- 10 reference questions: 8 answerable, 1 conflicting, 1 unanswerable.
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`.
- Semantic retrieval with top-k = 5.
- OpenAI: `gpt-5.4-2026-03-05`.
- Ollama: `qwen2.5:14b`.

Reference questions: `evaluation/customer_validation.jsonl`.

## Retrieval Results

| Metric | Top 3 | Top 5 |
|---|---:|---:|
| Recall | 94.44% | 100% |
| Complete evidence | 88.89% | 100% |
| MRR | 1.00 | 1.00 |

All required passages were retrieved within the top five results.
The unanswerable question was excluded from retrieval metrics.

## Answer Evaluation

| Metric | OpenAI v1.3 | Ollama v1.3 | OpenAI v1.4 |
|---|---:|---:|---:|
| Completed requests | 10/10 | 10/10 | 10/10 |
| Correct and complete answers | 10/10 | 9/10 | 10/10 |
| Fulfilled criteria | 24/24 | 23/24 | 24/24 |
| Unknown citations | 0 | 0 | 0 |
| Conflict handling | Pass | Fail | Pass |
| Abstention | Pass | Pass | Pass |
| Median generation time | 1.57 s | 319.85 s | 1.91 s |
| Acceptance criteria | Pass | Fail | Pass |

Ollama incorrectly selected one of two conflicting policies despite
retrieving both sources. Prompt `grounded-v1.4` explicitly prohibits
resolving conflicts without documented precedence.

A diagnostic Ollama retest corrected the unsupported conclusion,
but omitted one completeness criterion. OpenAI showed no quality
regression across all ten questions.

## Provider Decision

- OpenAI is the default customer delivery provider.
- Ollama is optional, subject to suitable hardware and model validation.
- Local ingestion, embeddings and retrieval are used for both providers.
- OpenAI receives questions and retrieved passages for answer generation.
- Initial OpenAI token usage: 7,107 input and 654 output tokens.
- Ollama latency was measured on an i7-8665U laptop without a dedicated GPU.

## Reproduction

After preparing the customer corpus and semantic index:

```bash
HF_HUB_OFFLINE=1 uv run python \
  -m rag_document_assistant.evaluation \
  --root customer_data/validation \
  --questions evaluation/customer_validation.jsonl \
  --split validation --method semantic --offline \
  --index customer_data/validation/artifacts/index/semantic.npz
```

```bash
HF_HUB_OFFLINE=1 uv run python \
  -m rag_document_assistant.evaluation.answers \
  --root customer_data/validation \
  --questions evaluation/customer_validation.jsonl \
  --split validation --provider openai --offline \
  --index customer_data/validation/artifacts/index/semantic.npz \
  --ids WB-01 WB-02 WB-03 WB-04 WB-05 WB-06 WB-07 WB-08 WB-09 WB-10 \
  --output-dir customer_data/validation/artifacts/evaluation/openai-reproduction
```

## Verification and Limitations

- Ruff passed; 202 automated tests passed.
- Answer quality was assessed through AI-assisted source review.
- Results are based on ten synthetic reference questions.
- Prompt v1.4 was evaluated against previously known questions.
- No complete Ollama v1.4 evaluation was performed.
- Customer-specific evaluation is required before delivery.