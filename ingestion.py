"""Load PDF documents and split them into chunks for ingestion."""

from langchain_core.documents import Document
from langchain_pymupdf4llm import PyMuPDF4LLMLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_OVERLAP, CHUNK_SIZE, DOCUMENTS_DIR


def load_documents() -> list[Document]:
    """Load all PDF files from the configured documents directory."""
    if not DOCUMENTS_DIR.exists():
        raise FileNotFoundError(f"Documents directory does not exist: {DOCUMENTS_DIR}")
    if not DOCUMENTS_DIR.is_dir():
        raise NotADirectoryError(f"Documents path is not a directory: {DOCUMENTS_DIR}")

    pdf_files = sorted(DOCUMENTS_DIR.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF documents found in {DOCUMENTS_DIR}")

    documents: list[Document] = []
    for pdf_file in pdf_files:
        try:
            loaded_documents = PyMuPDF4LLMLoader(file_path=str(pdf_file)).load()
        except Exception as error:
            raise RuntimeError(
                f"Could not read PDF document: {pdf_file.name}"
            ) from error
        for document in loaded_documents:
            if not document.page_content.strip():
                continue
            document.metadata["source"] = pdf_file.name
            documents.append(document)

    if not documents:
        raise ValueError(f"No readable text was found in PDFs under {DOCUMENTS_DIR}")

    return documents


def split_documents(documents: list[Document]) -> list[Document]:
    """Split documents using the configured chunk size and overlap."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    return text_splitter.split_documents(documents)


def ingest_documents() -> list[Document]:
    """Load PDF files and return their text chunks."""
    return split_documents(load_documents())
