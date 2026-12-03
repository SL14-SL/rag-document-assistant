
# Evaluation and Quality Assessment

The project evaluates retrieval performance, generated answer quality,
corpus capacity, software correctness, and deployment behavior.

These measure different aspects of the system. Successful software
tests and high retrieval recall do not establish answer correctness.

## Customer corpus evaluation

The independent synthetic Westbridge Manufacturing corpus contains
20 PDF documents, 200 pages, and 10 evaluation questions.

| Metric | Result |
|---|---:|
| Evidence recall@5 | 100% |
| OpenAI answer evaluation | 10/10 correct and complete |
| Initial Ollama answer evaluation | 9/10 correct and complete |
| Current generation prompt | `grounded-v1.4` |

The OpenAI evaluation used `grounded-v1.4`.

The initial Ollama evaluation used `grounded-v1.3` and identified
a failure in conflicting document handling.

A targeted `grounded-v1.4` diagnostic retest corrected the unsupported
conclusion. This was not a complete independent Ollama reevaluation.

OpenAI is the default customer generation provider.
Local generation requires customer-specific model and hardware validation.

See [Customer Corpus Evaluation](../reports/answer-evaluation/customer-validation.md).

## Corpus capacity

| Validated scenario | Result |
|---|---|
| Small generic PDF corpus | 3 documents, 6 pages |
| Larger synthetic corpus | 20 documents, 200 pages |
| Dense corpus stress test | 600 chunks |
| Small corpus retrieval | 5/5 expected top-ranked sources |

These values describe tested configurations, not enforced application
limits or guaranteed capacity for arbitrary documents.

See [Corpus Capacity Validation](../reports/customer-corpus-validation.md).

## Historical Nordlicht evaluation

The following results refer to the original demonstration corpus
and earlier generation configurations.

### Retrieval baseline

Semantic retrieval on 22 eligible development questions achieved:

| Metric | Result |
|---|---:|
| Evidence recall@5 | 1.000 |
| Complete evidence@5 | 1.000 |
| MRR@5 | 0.955 |

The historical-policy case and unanswerable case were excluded
from this retrieval metric.

Reports:

- [BM25 Baseline](../reports/retrieval/bm25-development-baseline.json)
- [Semantic Baseline](../reports/retrieval/semantic-development-baseline.json)

### Local versus API generation

A historical comparison used identical prompts and source passages
for all 24 development questions.

| Measure | Local Qwen 2.5 14B | OpenAI GPT-5.4 |
|---|---:|---:|
| Content pass, including editorial notes | 22 | 22 |
| Needs revision | 1 | 1 |
| Insufficient historical source coverage | 1 | 1 |
| Median generation request time | 146.26 s | 1.80 s |

The comparison demonstrates a latency advantage for API generation
on the tested CPU-only laptop, not a higher content pass rate.

See [Comparison Report](../reports/answer-evaluation/local-vs-openai-v12.md).

### Historical validation

The local `grounded-v1.2` candidate met all predefined content
criteria on four of six validation questions.

Two answers were correct but incomplete under the existing rubric.

The validation questions have since been inspected.
Changes informed by these results require fresh held-out questions
for independent final evaluation.

See [Validation Review](../reports/answer-evaluation/qwen25-14b-v12-validation.md).

## Assessment methodology

Answer quality is reviewed against predefined evidence references
and content criteria, including completeness, relevant conditions,
and appropriate handling of conflicting or insufficient evidence.

Additional reports:

- [Acceptance Criteria](../reports/answer-evaluation/acceptance-criteria.md)
- [Prompt Comparison](../reports/answer-evaluation/prompt-comparison.md)
- [Additional Grounded Review](../reports/answer-evaluation/grounded-v1-additional-review.md)
- [Historical Release Decision](../reports/answer-evaluation/release-decision.md)

## Limitations

- Document collections and evaluation questions are synthetic
  and were jointly AI-assisted.
- Evaluation datasets are relatively small.
- Answer assessments include manual and assistant-assisted review.
- Valid source IDs do not establish factual support or completeness.
- Historical questions may require sources outside the active index.
- Complex layouts and diverse real-world documents have not
  been comprehensively evaluated.
- Previously inspected validation questions are no longer fresh
  held-out data.

Automated tests and CI do not execute live answer-quality
evaluations or paid API requests.

See [Development and Verification](development.md) for recorded
software and deployment checks.

The results demonstrate tested functionality, not guaranteed
answer quality or production readiness.
