from shared.schemas.repositories import InMemoryDocumentRepository, UnitOfWork
from shared.schemas.services import IngestionService


def test_document_repository_tracks_stored_documents():
    repo = InMemoryDocumentRepository()
    repo.save({"id": "doc-1", "name": "demo.pdf"})
    assert repo.get_by_id("doc-1")["name"] == "demo.pdf"


def test_ingestion_service_uses_repository_and_unit_of_work():
    repo = InMemoryDocumentRepository()
    uow = UnitOfWork(document_repository=repo)
    service = IngestionService(uow=uow)

    result = service.ingest_document("doc-2", "summary.txt", "hello world")

    assert result["id"] == "doc-2"
    assert repo.get_by_id("doc-2")["content"] == "hello world"
