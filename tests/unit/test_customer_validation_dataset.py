"""Validate the versioned Westbridge evaluation fixtures."""

import json
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

DOCUMENT_FIXTURE = (
    ROOT / "scripts/fixtures/customer_validation_documents.json"
)

QUESTION_FIXTURE = (
    ROOT / "evaluation/customer_validation.jsonl"
)


@pytest.fixture
def documents():
    data = json.loads(
        DOCUMENT_FIXTURE.read_text(encoding="utf-8")
    )

    return sorted(
        data["documents"],
        key=lambda document: document["filename"],
    )


@pytest.fixture
def questions():
    return [
        json.loads(line)
        for line in QUESTION_FIXTURE.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]


def test_customer_document_fixture_capacity(documents):
    assert len(documents) == 20

    filenames = [
        document["filename"]
        for document in documents
    ]

    assert len(set(filenames)) == 20

    assert all(
        len(document["pages"]) == 10
        for document in documents
    )

    assert sum(
        len(document["pages"])
        for document in documents
    ) == 200


def test_customer_document_pages_have_content(documents):
    for document in documents:
        assert document["title"].strip()

        for page in document["pages"]:
            assert page["heading"].strip()
            assert page["paragraphs"]

            assert all(
                paragraph.strip()
                for paragraph in page["paragraphs"]
            )


def test_customer_validation_question_ids(questions):
    assert len(questions) == 10

    assert [
        question["id"]
        for question in questions
    ] == [
        f"WB-{number:02d}"
        for number in range(1, 11)
    ]


def test_customer_validation_question_distribution(questions):
    assert {
        question["split"]
        for question in questions
    } == {"validation"}

    assert Counter(
        question["answerability"]
        for question in questions
    ) == {
        "answerable": 8,
        "conflicting": 1,
        "unanswerable": 1,
    }


def test_customer_validation_question_content(questions):
    for question in questions:
        assert question["question"].strip()
        assert question["required_claims"]

        assert all(
            claim.strip()
            for claim in question["required_claims"]
        )

        if question["answerability"] == "unanswerable":
            assert question["evidence"] == []
        else:
            assert question["evidence"]


def test_customer_validation_reference_documents_and_pages(
    documents,
    questions,
):
    by_id = {
        f"DOC-{number:03d}": document
        for number, document in enumerate(documents, 1)
    }

    for question in questions:
        seen = set()

        for ref in question["evidence"]:
            document_id = ref["document_id"]
            citation_id = (
                f'{document_id}:{ref["section"]}'
            )

            assert document_id in by_id
            assert citation_id not in seen

            seen.add(citation_id)

            document = by_id[document_id]

            assert 1 <= ref["page"] <= len(
                document["pages"]
            )

            section = ref["section"]

            assert section.startswith("S")
            assert section[1:].isdigit()
            assert int(section[1:]) >= 1


def test_customer_validation_document_mapping(documents):
    by_id = {
        f"DOC-{number:03d}": document["filename"]
        for number, document in enumerate(documents, 1)
    }

    expected = {
        "DOC-002": "data_backup.pdf",
        "DOC-003": "dispatch.pdf",
        "DOC-006": "goods_receiving.pdf",
        "DOC-007": "incident_response.pdf",
        "DOC-010": "nonconformance_management.pdf",
        "DOC-013": "purchase_approval.pdf",
        "DOC-014": "quality_inspection.pdf",
        "DOC-016": "supplier_contracts.pdf",
        "DOC-019": "travel_expenses.pdf",
        "DOC-020": "working_hours.pdf",
    }

    for document_id, filename in expected.items():
        assert by_id[document_id] == filename


def test_customer_conflict_evidence_is_preserved(
    documents,
    questions,
):
    by_id = {
        f"DOC-{number:03d}": document
        for number, document in enumerate(documents, 1)
    }

    conflict = next(
        question
        for question in questions
        if question["id"] == "WB-09"
    )

    assert conflict["answerability"] == "conflicting"

    assert {
        (ref["document_id"], ref["section"], ref["page"])
        for ref in conflict["evidence"]
    } == {
        ("DOC-002", "S3", 3),
        ("DOC-007", "S6", 6),
    }

    backup_policy = " ".join(
        by_id["DOC-002"]["pages"][2]["paragraphs"]
    )

    recovery_policy = " ".join(
        by_id["DOC-007"]["pages"][5]["paragraphs"]
    )

    assert "35 calendar days" in backup_policy
    assert "90 calendar days" in recovery_policy
    assert "both" in recovery_policy.lower()
    assert "currently active" in recovery_policy
    assert "neither specifies precedence" in recovery_policy