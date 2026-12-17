"""Compatibility archive utilities for the legacy modules.document_processing API."""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from pathlib import PurePosixPath


class ArchiveExtractionError(ValueError):
    """Raised when a ZIP archive cannot be safely extracted."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class ZipMember:
    """A safe zipped member extracted by the archive wrapper."""

    name: str
    content: bytes


class SafeZipExtractor:
    """Extract only safe, supported files from a ZIP archive."""

    def __init__(self, config: object | None = None) -> None:
        self._config = config

    def extract(self, archive_name: str, payload: bytes) -> list[ZipMember]:
        supported = {".txt", ".md", ".markdown", ".csv", ".json", ".html", ".htm", ".xml"}
        try:
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                members: list[ZipMember] = []
                for info in archive.infolist():
                    if info.is_dir():
                        continue
                    name = info.filename.replace("\\", "/")
                    pure = PurePosixPath(name)
                    if pure.is_absolute() or ".." in pure.parts:
                        raise ArchiveExtractionError("unsafe_zip_path", "Archive contains an unsafe file path")
                    suffix = pure.suffix.lower()
                    if suffix not in supported:
                        continue
                    members.append(ZipMember(name=name, content=archive.read(info.filename)))
                return members
        except zipfile.BadZipFile as exc:
            raise ArchiveExtractionError("invalid_zip", "Archive is not a valid ZIP file") from exc
