"""Create, persist, and query a JSON-backed local FAISS vector store."""

import json
import os
import re
import shutil
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import islice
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

EMBEDDING_BATCH_SIZE = 32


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


def _write_manifest(
    generation_directory: Path,
    mapping_spool: Path,
    documents_spool: Path,
) -> None:
    """Assemble the existing JSON manifest format from streamed record spools."""
    manifest_path = generation_directory / "documents.json"
    with manifest_path.open("w", encoding="utf-8") as manifest:
        manifest.write('{"version":1,"embedding_model":')
        json.dump(EMBEDDING_MODEL, manifest, ensure_ascii=False)
        manifest.write(',"index_to_document_id":{')
        with mapping_spool.open("r", encoding="utf-8") as mapping:
            shutil.copyfileobj(mapping, manifest)
        manifest.write('},"documents":{')
        with documents_spool.open("r", encoding="utf-8") as documents:
            shutil.copyfileobj(documents, manifest)
        manifest.write("}}")
        manifest.flush()
        os.fsync(manifest.fileno())


def _activate_generation(index_directory: Path, generation: str) -> None:
    """Atomically activate a complete, already-persisted generation."""
    temporary_pointer = index_directory / f".current-{generation}.tmp"
    with temporary_pointer.open("w", encoding="utf-8") as file:
        json.dump({"generation": generation}, file)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary_pointer, index_directory / "current.json")


def create_vector_store(documents: Iterable[Document]) -> int:
    """Embed and persist documents in bounded batches; return the chunk count."""
    document_iterator = iter(documents)
    first_batch = list(islice(document_iterator, EMBEDDING_BATCH_SIZE))
    if not first_batch:
        raise ValueError("At least one document is required to build the vector store.")

    index_directory = Path(FAISS_INDEX_DIR)
    generations_directory = index_directory / "generations"
    generations_directory.mkdir(parents=True, exist_ok=True)
    generation = uuid.uuid4().hex
    generation_directory = generations_directory / generation
    generation_directory.mkdir()
    mapping_spool = generation_directory / "index_to_document_id.json.part"
    documents_spool = generation_directory / "documents.json.part"

    try:
        embeddings = _create_embeddings()
        index = None
        document_count = 0
        with (
            mapping_spool.open("w", encoding="utf-8") as mapping_file,
            documents_spool.open("w", encoding="utf-8") as documents_file,
        ):
            batch = first_batch
            del first_batch
            while batch:
                texts = [document.page_content for document in batch]
                vectors = np.asarray(embeddings.embed_documents(texts), dtype="float32")
                if vectors.ndim != 2 or vectors.shape[0] != len(batch):
                    raise ValueError(
                        "The embedding service returned an invalid vector array."
                    )
                if vectors.shape[1] == 0 or not np.isfinite(vectors).all():
                    raise ValueError(
                        "The embedding service returned invalid vectors."
                    )
                if index is None:
                    index = faiss.IndexFlatL2(vectors.shape[1])
                elif vectors.shape[1] != index.d:
                    raise ValueError(
                        "The embedding service returned inconsistent vector dimensions."
                    )

                index.add(vectors)
                for document, text in zip(batch, texts, strict=True):
                    document_id = uuid.uuid4().hex
                    if document_count:
                        mapping_file.write(",")
                        documents_file.write(",")
                    json.dump(str(document_count), mapping_file)
                    mapping_file.write(":")
                    json.dump(document_id, mapping_file)
                    json.dump(document_id, documents_file)
                    documents_file.write(":")
                    json.dump(
                        {"page_content": text, "metadata": document.metadata},
                        documents_file,
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                    document_count += 1

                del vectors, texts, batch
                batch = list(islice(document_iterator, EMBEDDING_BATCH_SIZE))

        if index is None:
            raise ValueError("At least one document is required to build the vector store.")
        faiss.write_index(index, str(generation_directory / "index.faiss"))
        _write_manifest(generation_directory, mapping_spool, documents_spool)
        mapping_spool.unlink()
        documents_spool.unlink()
        _activate_generation(index_directory, generation)
        return document_count
    except Exception:
        shutil.rmtree(generation_directory, ignore_errors=True)
        raise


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
