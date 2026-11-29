"""Test reusable customer answer evaluation without external API calls."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from rag_document_assistant.evaluation import answers
from rag_document_assistant.generation.answer import (
    DEFAULT_GENERATION_MODEL,
    PROMPT_VERSION,
)
from rag_document_assistant.generation.openai_backend import OPENAI_MODEL


@pytest.fixture
def customer_run(tmp_path, monkeypatch):
    root = tmp_path / "customer"
    root.mkdir()

    manifest = root / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")

    index_path = root / "semantic.npz"
    index_path.write_bytes(b"test-index")

    question = {
        "id": "WB-01",
        "question": "How many hours is the standard working week?",
        "split": "validation",
        "answerability": "answerable",
        "evidence": [
            {
                "document_id": "DOC-020",
                "section": "S1",
                "page": 1,
            }
        ],
        "required_claims": [
            "38 hours",
            "Unpaid breaks excluded",
        ],
    }

    question_path = tmp_path / "customer_questions.jsonl"
    question_path.write_text(
        json.dumps(question) + "\n",
        encoding="utf-8",
    )

    output_dir = root / "evaluation-results"

    index = SimpleNamespace(
        sections=[
            SimpleNamespace(citation_id="DOC-020:S1")
        ]
    )

    encoder_mock = Mock()
    load_mock = Mock(return_value=index)

    monkeypatch.setattr(
        answers,
        "LocalSentenceEncoder",
        encoder_mock,
    )
    monkeypatch.setattr(
        answers,
        "load_index",
        load_mock,
    )

    argv = [
        "answers",
        "--root",
        str(root),
        "--questions",
        str(question_path),
        "--split",
        "validation",
        "--index",
        str(index_path),
        "--ids",
        "WB-01",
        "--offline",
        "--output-dir",
        str(output_dir),
    ]

    return SimpleNamespace(
        root=root,
        index=index,
        index_path=index_path,
        question=question,
        question_path=question_path,
        output_dir=output_dir,
        encoder_mock=encoder_mock,
        load_mock=load_mock,
        argv=argv,
    )


def make_answer_report(provider, model):
    return {
        "answer": (
            "The standard working week is 38 hours, "
            "excluding unpaid breaks [DOC-020:S1]."
        ),
        "provider": provider,
        "model": model,
        "prompt_version": PROMPT_VERSION,
        "done_reason": "stop",
        "citation_check": {
            "cited_ids": ["DOC-020:S1"],
            "unknown_ids": [],
            "has_citations": True,
        },
        "timing": {
            "search_seconds": 0.02,
            "generation_request_seconds": 1.5,
        },
        "sources": [
            {
                "citation_id": "DOC-020:S1",
                "text": (
                    "The standard working week is "
                    "38 hours excluding unpaid breaks."
                ),
            }
        ],
        "ollama_metrics": {},
    }


@pytest.mark.parametrize(
    ("provider", "explicit_model", "expected_model"),
    [
        ("ollama", None, DEFAULT_GENERATION_MODEL),
        ("openai", None, OPENAI_MODEL),
        ("ollama", "custom-local-model", "custom-local-model"),
        ("openai", "custom-api-model", "custom-api-model"),
    ],
)
def test_customer_evaluation_provider_and_report(
    customer_run,
    monkeypatch,
    provider,
    explicit_model,
    expected_model,
):
    run = customer_run

    argv = [
        *run.argv,
        "--provider",
        provider,
    ]

    if explicit_model is not None:
        argv.extend(["--model", explicit_model])

    answer_mock = Mock(
        return_value=make_answer_report(
            provider,
            expected_model,
        )
    )

    monkeypatch.setattr(
        answers,
        "answer_question",
        answer_mock,
    )
    monkeypatch.setattr(sys, "argv", argv)

    answers.main()

    answer_mock.assert_called_once_with(
        run.index,
        run.question["question"],
        model=expected_model,
        provider=provider,
    )

    run.encoder_mock.assert_called_once_with(
        local_files_only=True,
    )

    run.load_mock.assert_called_once_with(
        run.index_path,
        root=run.root.resolve(),
        model_name=answers.DEFAULT_MODEL,
        encoder=run.encoder_mock.return_value,
    )

    expected_files = {
        "run.json",
        "summary.json",
        "combined-review.json",
        "WB-01-answer.json",
        "WB-01-review.json",
    }

    assert {
        path.name for path in run.output_dir.iterdir()
    } == expected_files

    combined = json.loads(
        (run.output_dir / "combined-review.json").read_text(
            encoding="utf-8"
        )
    )

    assert combined["run"]["provider"] == provider
    assert combined["run"]["model"] == expected_model
    assert combined["run"]["split"] == "validation"
    assert combined["run"]["question_ids"] == ["WB-01"]

    assert combined["summary"]["requested"] == 1
    assert combined["summary"]["completed"] == 1
    assert combined["summary"]["failures"] == []

    review = combined["questions"][0]

    assert review["id"] == "WB-01"
    assert review["provider"] == provider
    assert review["sources"][0]["citation_id"] == "DOC-020:S1"
    assert review["required_claims"][0]["met"] is None
    assert review["manual_review"]["correct"] is None

    assert review["required_claims"][0]["criterion"] == (
        "38 hours"
    )


def test_missing_reference_prevents_generation(
    customer_run,
    monkeypatch,
    capsys,
):
    run = customer_run
    run.index.sections = []

    answer_mock = Mock()

    monkeypatch.setattr(
        answers,
        "answer_question",
        answer_mock,
    )
    monkeypatch.setattr(sys, "argv", run.argv)

    with pytest.raises(SystemExit) as exc:
        answers.main()

    assert exc.value.code == 2
    assert "reference evidence outside index" in (
        capsys.readouterr().err
    )

    answer_mock.assert_not_called()
    assert not run.output_dir.exists()


def test_unanswerable_question_without_evidence(
    customer_run,
    monkeypatch,
):
    run = customer_run

    run.question["answerability"] = "unanswerable"
    run.question["evidence"] = []

    run.question_path.write_text(
        json.dumps(run.question) + "\n",
        encoding="utf-8",
    )

    report = make_answer_report(
        "ollama",
        DEFAULT_GENERATION_MODEL,
    )

    report["answer"] = (
        "The available documents do not provide enough information."
    )
    report["citation_check"] = {
        "cited_ids": [],
        "unknown_ids": [],
        "has_citations": False,
    }

    answer_mock = Mock(return_value=report)

    monkeypatch.setattr(
        answers,
        "answer_question",
        answer_mock,
    )
    monkeypatch.setattr(sys, "argv", run.argv)

    answers.main()

    answer_mock.assert_called_once()

    combined = json.loads(
        (run.output_dir / "combined-review.json").read_text(
            encoding="utf-8"
        )
    )

    review = combined["questions"][0]

    assert review["answerability"] == "unanswerable"
    assert review["expected_evidence"] == []
    assert review["citation_check"]["unknown_ids"] == []
    assert combined["summary"]["completed"] == 1


def test_generation_failure_is_recorded(
    customer_run,
    monkeypatch,
):
    run = customer_run

    answer_mock = Mock(
        side_effect=RuntimeError("Provider unavailable")
    )

    monkeypatch.setattr(
        answers,
        "answer_question",
        answer_mock,
    )
    monkeypatch.setattr(sys, "argv", run.argv)

    with pytest.raises(SystemExit) as exc:
        answers.main()

    assert exc.value.code == 1

    summary = json.loads(
        (run.output_dir / "summary.json").read_text(
            encoding="utf-8"
        )
    )

    assert summary["requested"] == 1
    assert summary["completed"] == 0
    assert summary["failures"] == [
        {
            "id": "WB-01",
            "error": "Provider unavailable",
        }
    ]

    assert not (
        run.output_dir / "WB-01-answer.json"
    ).exists()