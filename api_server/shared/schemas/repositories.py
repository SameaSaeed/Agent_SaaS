"""Repository contracts and SQLAlchemy adapters."""

from collections.abc import Callable
from typing import Any, Generic, TypeVar

from sqlalchemy import select
from sqlalchemy.orm import Session

from infrastructure.database.upload_models import UploadRecord
from infrastructure.database.training_repository import TrainingRepository
from infrastructure.database.upload_repository import UploadRepository
from shared.schemas.models import TenantContext

T = TypeVar("T")


class Repository(Generic[T]):
    def save(self, item: T) -> T:
        raise NotImplementedError

    def get_by_id(self, item_id: str) -> T | None:
        raise NotImplementedError

    def list(self) -> list[T]:
        raise NotImplementedError


class InMemoryDocumentRepository(Repository[dict[str, Any]]):
    def __init__(self) -> None:
        self._store: dict[str, dict[str, Any]] = {}

    def save(self, item: dict[str, Any]) -> dict[str, Any]:
        item_id = str(item.get("id") or item.get("document_id") or item.get("key") or "")
        self._store[item_id] = dict(item)
        return self._store[item_id]

    def get_by_id(self, item_id: str) -> dict[str, Any] | None:
        return self._store.get(item_id)

    def list(self) -> list[dict[str, Any]]:
        return list(self._store.values())


class SqlAlchemyDocumentRepository(Repository[UploadRecord]):
    def __init__(self, session: Session) -> None:
        self._session = session

    def save(self, item: UploadRecord) -> UploadRecord:
        self._session.add(item)
        self._session.commit()
        self._session.refresh(item)
        return item

    def get_by_id(self, item_id: str) -> UploadRecord | None:
        return self._session.get(UploadRecord, item_id)

    def list(self) -> list[UploadRecord]:
        return list(self._session.scalars(select(UploadRecord)).all())


class SqlAlchemyUploadRepository:
    def __init__(self, session: Session) -> None:
        self._inner = UploadRepository(session)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class SqlAlchemyTrainingRepository:
    def __init__(self, session: Session) -> None:
        self._inner = TrainingRepository(session)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class UnitOfWork:
    def __init__(
        self,
        document_repository: Repository[dict[str, Any]] | None = None,
        conversation_repository: Repository[dict[str, Any]] | None = None,
        session: Session | None = None,
        session_factory: Callable[[], Session] | None = None,
    ) -> None:
        self.document_repository = document_repository
        self.conversation_repository = conversation_repository
        self.session = session
        self.session_factory = session_factory

    def commit(self) -> None:
        if self.session is not None:
            self.session.commit()

    def rollback(self) -> None:
        if self.session is not None:
            self.session.rollback()

    def transaction(self):
        class Transaction:
            def __init__(self, parent: "UnitOfWork") -> None:
                self.parent = parent

            def __enter__(self):
                if self.parent.session_factory is not None and self.parent.session is None:
                    self.parent.session = self.parent.session_factory()
                return self.parent

            def __exit__(self, exc_type, exc_val, exc_tb):
                if exc_type is None:
                    self.parent.commit()
                else:
                    self.parent.rollback()
                if self.parent.session is not None:
                    self.parent.session.close()
                    self.parent.session = None

        return Transaction(self)
