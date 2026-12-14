"""Create, persist, and query a JSON-backed local FAISS vector store."""

import json
import os
import re
import uuid
from dataclasses import dataclass
from collections.abc import Sequence
from pathlib import Path

import faiss
import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableLambda
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings

from config import (
    EMBEDDING_MODEL,
    FAISS_INDEX_DIR,
    RETRIEVER_K,
    require_nvidia_api_key,
)


@dataclass
class LocalVectorStore:
    """An in-memory FAISS index with ordered source documents."""

    index: faiss.Index
    documents: list[Document]
    embeddings: Embeddings

    def similarity_search(self, query: str, k: int = 3) -> list[Document]:
        """Return the most similar documents for a query string."""
        if not isinstance(query, str):
            raise ValueError("The search query must be text.")
        if not query.strip():
            return []
        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            raise ValueError("The result count must be a positive integer.")
        if self.index.ntotal == 0:
            return []

        query_vector = np.asarray(
            [self.embeddings.embed_query(query)], dtype="float32"
        )
        if (
            query_vector.ndim != 2
            or query_vector.shape[1] != self.index.d
            or not np.isfinite(query_vector).all()
        ):
            raise ValueError("The query embedding is incompatible with this index.")
        distances, indices = self.index.search(
            query_vector, min(k, self.index.ntotal)
        )
        del distances
        return [self.documents[index] for index in indices[0] if index >= 0]


def _create_embeddings() -> NVIDIAEmbeddings:
    """Build the configured NVIDIA embedding client."""
    return NVIDIAEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=require_nvidia_api_key(),
    )


def _save_vector_store(
    index: faiss.Index,
    index_to_document_id: dict[int, str],
    documents: dict[str, Document],
) -> None:
    """Persist FAISS data and JSON documents, then atomically activate them."""
    index_directory = Path(FAISS_INDEX_DIR)
    generations_directory = index_directory / "generations"
    generations_directory.mkdir(parents=True, exist_ok=True)
    generation = uuid.uuid4().hex
    generation_directory = generations_directory / generation
    generation_directory.mkdir()

    try:
        faiss.write_index(index, str(generation_directory / "index.faiss"))
        with (generation_directory / "documents.json").open(
            "w", encoding="utf-8"
        ) as file:
            json.dump(
                {
                    "version": 1,
                    "embedding_model": EMBEDDING_MODEL,
                    "index_to_document_id": {
                        str(index_id): document_id
                        for index_id, document_id in index_to_document_id.items()
                    },
                    "documents": {
                        document_id: {
                            "page_content": document.page_content,
                            "metadata": document.metadata,
                        }
                        for document_id, document in documents.items()
                    },
                },
                file,
                ensure_ascii=False,
                allow_nan=False,
            )
            file.flush()
            os.fsync(file.fileno())
    except (OSError, TypeError, ValueError, RuntimeError) as error:
        raise ValueError(f"Could not persist the vector store: {error}") from error

    temporary_pointer = index_directory / f".current-{generation}.tmp"
    with temporary_pointer.open("w", encoding="utf-8") as file:
        json.dump({"generation": generation}, file)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary_pointer, index_directory / "current.json")


def create_vector_store(documents: Sequence[Document]) -> LocalVectorStore:
    """Embed document chunks, persist the index, and return it."""
    if not documents:
        raise ValueError("At least one document is required to build the vector store.")

    source_documents = list(documents)
    embeddings = _create_embeddings()
    vectors = np.asarray(
        embeddings.embed_documents(
            [document.page_content for document in source_documents]
        ),
        dtype="float32",
    )
    if vectors.ndim != 2 or vectors.shape[0] != len(source_documents):
        raise ValueError("The embedding service returned an invalid vector array.")
    if vectors.shape[1] == 0 or not np.isfinite(vectors).all():
        raise ValueError("The embedding service returned invalid vectors.")

    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(vectors)
    index_to_document_id = {
        index_id: uuid.uuid4().hex for index_id in range(len(source_documents))
    }
    documents_by_id = {
        document_id: document
        for document_id, document in zip(
            index_to_document_id.values(), source_documents, strict=True
        )
    }
    _save_vector_store(index, index_to_document_id, documents_by_id)
    return LocalVectorStore(index, source_documents, embeddings)


def _read_generation() -> tuple[Path, dict]:
    """Read and validate the active JSON-backed FAISS generation."""
    index_directory = Path(FAISS_INDEX_DIR)
    pointer = index_directory / "current.json"
    if not pointer.is_file():
        raise FileNotFoundError(
            "Vector store is missing. Build it with create_vector_store() first."
        )

    try:
        pointer_data = json.loads(pointer.read_text(encoding="utf-8"))
        if not isinstance(pointer_data, dict):
            raise ValueError("Invalid vector store generation pointer.")
        generation = pointer_data.get("generation")
        if not isinstance(generation, str) or not re.fullmatch(
            r"[0-9a-f]{32}", generation
        ):
            raise ValueError("Invalid vector store generation pointer.")
        generation_directory = index_directory / "generations" / generation
        manifest = json.loads(
            (generation_directory / "documents.json").read_text(encoding="utf-8")
        )
    except FileNotFoundError as error:
        raise FileNotFoundError(
            "Vector store is incomplete. Rebuild it with create_vector_store()."
        ) from error
    except (json.JSONDecodeError, OSError) as error:
        raise ValueError("Vector store metadata is invalid or unreadable.") from error

    if not isinstance(manifest, dict):
        raise ValueError("Vector store metadata has an invalid structure.")
    if type(manifest.get("version")) is not int or manifest["version"] != 1:
        raise ValueError("Unsupported vector store format. Rebuild the index.")
    if manifest.get("embedding_model") != EMBEDDING_MODEL:
        raise ValueError(
            "The vector store uses a different embedding model. Rebuild the index."
        )
    return generation_directory, manifest


def load_vector_store() -> LocalVectorStore:
    """Load the active FAISS index and reconstruct documents from JSON."""
    generation_directory, manifest = _read_generation()
    try:
        index = faiss.read_index(str(generation_directory / "index.faiss"))
        raw_mapping = manifest["index_to_document_id"]
        raw_documents = manifest["documents"]
        if not isinstance(raw_mapping, dict) or not isinstance(raw_documents, dict):
            raise ValueError("Vector store metadata has an invalid structure.")

        index_to_document_id = {int(key): value for key, value in raw_mapping.items()}
        if (
            set(index_to_document_id) != set(range(index.ntotal))
            or any(
                not isinstance(value, str)
                for value in index_to_document_id.values()
            )
            or len(set(index_to_document_id.values())) != len(index_to_document_id)
        ):
            raise ValueError("Vector store index and document metadata do not match.")

        documents_by_id = {}
        for document_id in index_to_document_id.values():
            record = raw_documents[document_id]
            if (
                not isinstance(record, dict)
                or not isinstance(record.get("page_content"), str)
                or not isinstance(record.get("metadata"), dict)
            ):
                raise ValueError("Vector store document metadata is invalid.")
            documents_by_id[document_id] = Document(
                page_content=record["page_content"],
                metadata=record["metadata"],
            )
        ordered_documents = [
            documents_by_id[index_to_document_id[index_id]]
            for index_id in range(index.ntotal)
        ]
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as error:
        raise ValueError("Vector store index or document data is invalid.") from error

    return LocalVectorStore(index, ordered_documents, _create_embeddings())


def create_retriever():
    """Return a runnable that retrieves the configured number of chunks."""
    vector_store = load_vector_store()
    return RunnableLambda(
        lambda query: vector_store.similarity_search(query, k=RETRIEVER_K)
    )
