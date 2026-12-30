import json
import logging
import math
import os
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DocumentRecord:
    document_id: str
    filename: str
    chunk_count: int
    created_at: str


@dataclass(frozen=True)
class RetrievedChunk:
    document_id: str
    filename: str
    chunk_index: int
    content: str
    score: float


class DocumentStore:
    def __init__(
        self,
        database_path: Path | None = None,
        upload_directory: Path | None = None,
    ) -> None:
        self._database_path = database_path or Path(
            os.getenv("RAG_DB_PATH", "data/rag.sqlite3")
        )
        self._upload_directory = upload_directory or Path(
            os.getenv("RAG_UPLOAD_DIR", "data/uploads")
        )
        self._database_path.parent.mkdir(parents=True, exist_ok=True)
        self._upload_directory.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self._database_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _initialize(self) -> None:
        with closing(self._connect()) as connection:
            with connection:
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS documents (
                        document_id TEXT PRIMARY KEY,
                        filename TEXT NOT NULL,
                        stored_filename TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    )
                    """
                )
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS document_chunks (
                        document_id TEXT NOT NULL
                            REFERENCES documents(document_id) ON DELETE CASCADE,
                        chunk_index INTEGER NOT NULL,
                        content TEXT NOT NULL,
                        embedding TEXT NOT NULL,
                        PRIMARY KEY (document_id, chunk_index)
                    )
                    """
                )

    def add_document(
        self,
        document_id: str,
        filename: str,
        original_content: bytes,
        chunks: Sequence[str],
        embeddings: Sequence[Sequence[float]],
    ) -> DocumentRecord:
        if len(chunks) != len(embeddings):
            raise ValueError("Each document chunk must have one embedding.")

        suffix = Path(filename).suffix.lower()
        stored_filename = f"{document_id}{suffix}"
        stored_path = self._upload_directory / stored_filename
        created_at = datetime.now(timezone.utc).isoformat()
        stored_path.write_bytes(original_content)

        try:
            with closing(self._connect()) as connection:
                with connection:
                    connection.execute(
                        """
                        INSERT INTO documents
                            (document_id, filename, stored_filename, created_at)
                        VALUES (?, ?, ?, ?)
                        """,
                        (document_id, filename, stored_filename, created_at),
                    )
                    connection.executemany(
                        """
                        INSERT INTO document_chunks
                            (document_id, chunk_index, content, embedding)
                        VALUES (?, ?, ?, ?)
                        """,
                        [
                            (
                                document_id,
                                index,
                                chunk,
                                json.dumps(list(embedding)),
                            )
                            for index, (chunk, embedding) in enumerate(
                                zip(chunks, embeddings, strict=True)
                            )
                        ],
                    )
        except sqlite3.Error:
            stored_path.unlink(missing_ok=True)
            raise

        logger.info(
            "Indexed document: document_id=%s chunk_count=%d",
            document_id,
            len(chunks),
        )
        return DocumentRecord(document_id, filename, len(chunks), created_at)

    def list_documents(self) -> list[DocumentRecord]:
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT d.document_id, d.filename, d.created_at,
                    COUNT(c.chunk_index) AS chunk_count
                FROM documents AS d
                LEFT JOIN document_chunks AS c ON c.document_id = d.document_id
                GROUP BY d.document_id
                ORDER BY d.created_at DESC
                """
            ).fetchall()
        return [
            DocumentRecord(
                row["document_id"],
                row["filename"],
                row["chunk_count"],
                row["created_at"],
            )
            for row in rows
        ]

    def get_document(self, document_id: str) -> DocumentRecord | None:
        with closing(self._connect()) as connection:
            row = connection.execute(
                """
                SELECT d.document_id, d.filename, d.created_at,
                    COUNT(c.chunk_index) AS chunk_count
                FROM documents AS d
                LEFT JOIN document_chunks AS c ON c.document_id = d.document_id
                WHERE d.document_id = ?
                GROUP BY d.document_id
                """,
                (document_id,),
            ).fetchone()
        if row is None:
            return None
        return DocumentRecord(
            row["document_id"],
            row["filename"],
            row["chunk_count"],
            row["created_at"],
        )

    def delete_document(self, document_id: str) -> bool:
        with closing(self._connect()) as connection:
            with connection:
                row = connection.execute(
                    "SELECT stored_filename FROM documents WHERE document_id = ?",
                    (document_id,),
                ).fetchone()
                if row is None:
                    return False
                connection.execute(
                    "DELETE FROM documents WHERE document_id = ?", (document_id,)
                )

        stored_path = self._upload_directory / row["stored_filename"]
        try:
            stored_path.unlink(missing_ok=True)
        except OSError:
            logger.exception(
                "Could not remove original file for document_id=%s", document_id
            )
            raise
        return True

    def search(
        self,
        document_id: str,
        query_embedding: Sequence[float],
        limit: int,
    ) -> list[RetrievedChunk]:
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT d.document_id, d.filename, c.chunk_index, c.content,
                    c.embedding
                FROM document_chunks AS c
                JOIN documents AS d ON d.document_id = c.document_id
                WHERE c.document_id = ?
                """,
                (document_id,),
            ).fetchall()

        scored: list[RetrievedChunk] = []
        for row in rows:
            embedding = json.loads(row["embedding"])
            score = _cosine_similarity(query_embedding, embedding)
            scored.append(
                RetrievedChunk(
                    row["document_id"],
                    row["filename"],
                    row["chunk_index"],
                    row["content"],
                    score,
                )
            )
        return sorted(scored, key=lambda chunk: chunk.score, reverse=True)[:limit]


def _cosine_similarity(
    left: Sequence[float], right: Sequence[float]
) -> float:
    if len(left) != len(right):
        raise ValueError("Embedding dimensions do not match.")
    denominator = math.sqrt(sum(value * value for value in left)) * math.sqrt(
        sum(value * value for value in right)
    )
    if denominator == 0:
        return 0.0
    return sum(a * b for a, b in zip(left, right, strict=True)) / denominator
