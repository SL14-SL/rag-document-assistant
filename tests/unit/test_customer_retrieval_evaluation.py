"""Test reusable retrieval evaluation for customer corpora."""

import hashlib
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from rag_document_assistant.evaluation import __main__ as retrieval_cli
from rag_document_assistant.ingestion.pdf_loader import DocumentSection
from rag_document_assistant.retrieval import semantic, storage
from rag_document_assistant.retrieval.bm25 import BM25Index


@pytest.fixture
def customer_retrieval_run(tmp_path, monkeypatch):
    root = tmp_path / "customer"
    root.mkdir()

    manifest = root / "manifest.json"
    manifest.write_text("[]", encoding="utf-8")

    index_path = root / "semantic.npz"
    index_path.write_bytes(b"test-index")

    question = {
        "id": "WB-01",
        "question": "What is the standard working week?",
        "split": "validation",
        "answerability": "answerable",
        "evidence": [
            {
                "document_id": "DOC-020",
                "section": "S1",
                "page": 1,
            }
        ],
        "required_claims": ["38 hours"],
    }

    question_path = tmp_path / "customer_questions.jsonl"
    question_path.write_text(
        json.dumps(question) + "\n",
        encoding="utf-8",
    )

    section = DocumentSection(
        document_id="DOC-020",
        title="Working Hours",
        version="1.0",
        status="active",
        source_path="pdfs/working_hours.pdf",
        section_id="S1",
        heading="Standard week",
        page_start=1,
        page_end=1,
        text="The standard working week is 38 hours.",
    )

    index = BM25Index([section])

    encoder = Mock()
    encoder.model.max_seq_length = 256

    encoder_mock = Mock(return_value=encoder)
    load_mock = Mock(return_value=index)
    rebuild_mock = Mock()

    monkeypatch.setattr(
        semantic,
        "LocalSentenceEncoder",
        encoder_mock,
    )
    monkeypatch.setattr(
        storage,
        "load_index",
        load_mock,
    )
    monkeypatch.setattr(
        retrieval_cli,
        "load_corpus",
        rebuild_mock,
    )

    output = root / "evaluation" / "retrieval.json"

    argv = [
        "evaluation",
        "--root",
        str(root),
        "--questions",
        str(question_path),
        "--split",
        "validation",
        "--method",
        "semantic",
        "--index",
        str(index_path),
        "--offline",
        "--output",
        str(output),
    ]

    return SimpleNamespace(
        root=root,
        manifest=manifest,
        index_path=index_path,
        question=question,
        question_path=question_path,
        output=output,
        encoder_mock=encoder_mock,
        load_mock=load_mock,
        rebuild_mock=rebuild_mock,
        argv=argv,
    )


def test_customer_retrieval_uses_persisted_index(
    customer_retrieval_run,
    monkeypatch,
):
    run = customer_retrieval_run

    monkeypatch.setattr(sys, "argv", run.argv)

    retrieval_cli.main()

    run.encoder_mock.assert_called_once_with(
        local_files_only=True,
    )

    run.load_mock.assert_called_once_with(
        run.index_path,
        root=run.root.resolve(),
        model_name=semantic.DEFAULT_MODEL,
        encoder=run.encoder_mock.return_value,
    )

    run.rebuild_mock.assert_not_called()

    report = json.loads(
        run.output.read_text(encoding="utf-8")
    )

    assert report["question_count"] == 1
    assert report["evaluated_count"] == 1
    assert report["skipped_count"] == 0

    assert report["metrics"]["5"]["recall"] == 1.0
    assert report["metrics"]["5"]["complete_evidence"] == 1.0

    assert report["questions"][0]["id"] == "WB-01"


def test_customer_retrieval_records_reproducibility_metadata(
    customer_retrieval_run,
    monkeypatch,
):
    run = customer_retrieval_run

    monkeypatch.setattr(sys, "argv", run.argv)

    retrieval_cli.main()

    report = json.loads(
        run.output.read_text(encoding="utf-8")
    )

    config = report["configuration"]

    assert config["split"] == "validation"
    assert config["retriever"] == "semantic"
    assert config["index_source"] == "persisted"
    assert config["question_file"] == str(run.question_path)
    assert config["index_file"] == str(run.index_path)

    assert config["question_sha256"] == hashlib.sha256(
        run.question_path.read_bytes()
    ).hexdigest()

    assert config["manifest_sha256"] == hashlib.sha256(
        run.manifest.read_bytes()
    ).hexdigest()

    assert config["index_sha256"] == hashlib.sha256(
        run.index_path.read_bytes()
    ).hexdigest()


def test_persisted_index_requires_semantic_retrieval(
    customer_retrieval_run,
    monkeypatch,
    capsys,
):
    run = customer_retrieval_run

    argv = run.argv.copy()
    argv[argv.index("--method") + 1] = "bm25"

    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as exc:
        retrieval_cli.main()

    assert exc.value.code == 2
    assert "--index requires --method semantic" in (
        capsys.readouterr().err
    )

    run.load_mock.assert_not_called()
    run.encoder_mock.assert_not_called()


def test_customer_retrieval_rejects_wrong_split(
    customer_retrieval_run,
    monkeypatch,
):
    run = customer_retrieval_run

    run.question["split"] = "development"

    run.question_path.write_text(
        json.dumps(run.question) + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(sys, "argv", run.argv)

    with pytest.raises(
        ValueError,
        match="Expected validation questions only",
    ):
        retrieval_cli.main()

    run.load_mock.assert_not_called()


def test_customer_retrieval_rejects_empty_question_file(
    customer_retrieval_run,
    monkeypatch,
):
    run = customer_retrieval_run

    run.question_path.write_text("", encoding="utf-8")

    monkeypatch.setattr(sys, "argv", run.argv)

    with pytest.raises(ValueError, match="Question set is empty"):
        retrieval_cli.main()

    run.load_mock.assert_not_called()