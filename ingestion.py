"""Load PDF documents and split them into chunks for ingestion."""

from collections.abc import Iterator
from pathlib import Path

from langchain_core.documents import Document
from langchain_pymupdf4llm import PyMuPDF4LLMLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_OVERLAP, CHUNK_SIZE, DOCUMENTS_DIR, DOCUMENTS_FILES


def _configured_pdf_files() -> list[Path]:
    """Validate the configured corpus and return its PDF paths."""
    if not DOCUMENTS_DIR.exists():
        raise FileNotFoundError(f"Documents directory does not exist: {DOCUMENTS_DIR}")
    if not DOCUMENTS_DIR.is_dir():
        raise NotADirectoryError(f"Documents path is not a directory: {DOCUMENTS_DIR}")

    if not DOCUMENTS_FILES:
        raise FileNotFoundError("No PDF documents are configured in DOCUMENTS_FILES")

    filenames = set(DOCUMENTS_FILES)
    if any(
        Path(filename).name != filename or Path(filename).suffix.lower() != ".pdf"
        for filename in filenames
    ):
        raise ValueError("DOCUMENTS_FILES must contain PDF filenames only")

    available_files = {path.name: path for path in DOCUMENTS_DIR.glob("*.pdf")}
    missing_files = sorted(filenames - available_files.keys())
    if missing_files:
        raise FileNotFoundError(
            "Configured PDF documents were not found in "
            f"{DOCUMENTS_DIR}: {', '.join(missing_files)}"
        )
    return [available_files[name] for name in sorted(filenames)]


def load_documents() -> Iterator[Document]:
    """Yield PDF pages one at a time from the configured documents directory."""
    pdf_files = _configured_pdf_files()
    found_text = False
    for pdf_file in pdf_files:
        try:
            loaded_documents = PyMuPDF4LLMLoader(file_path=str(pdf_file)).lazy_load()
            for document in loaded_documents:
                if not document.page_content.strip():
                    continue
                found_text = True
                document.metadata["source"] = pdf_file.name
                yield document
        except Exception as error:
            raise RuntimeError(
                f"Could not read PDF document: {pdf_file.name}"
            ) from error

    if not found_text:
        raise ValueError(f"No readable text was found in PDFs under {DOCUMENTS_DIR}")


def split_documents(documents: list[Document]) -> list[Document]:
    """Split documents using the configured chunk size and overlap."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    return text_splitter.split_documents(documents)


def ingest_documents() -> Iterator[Document]:
    """Yield document chunks, retaining at most one page before batching."""
    for document in load_documents():
        yield from split_documents([document])
