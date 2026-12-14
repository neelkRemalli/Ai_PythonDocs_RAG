# Python Documentation RAG

Ask questions about Python using a searchable collection of Python documentation. This Streamlit app turns PDF files into a FAISS vector index, retrieves relevant passages for each question, and uses NVIDIA models to compose a grounded answer with source filenames.

**Live app:** [Python Documentation RAG](https://ai-pythondocs-rag.onrender.com/)

## Features

- Ingests PDF documentation from a local directory.
- Splits documents into overlapping text chunks and indexes them with FAISS.
- Retrieves relevant passages and answers questions with NVIDIA hosted models.
- Includes source filenames in factual answers and reports when the supplied references do not contain enough information.
- Keeps chat history in the current Streamlit session.
- Supports an optional shared password gate and per-session question limits.
- Stores indexes as versioned generations so a completed build can be activated atomically.

## Requirements

- Python 3.12 or later
- [uv](https://docs.astral.sh/uv/)
- An [NVIDIA API key](https://build.nvidia.com/) with access to the configured embedding and chat models

## Quick start

```bash
git clone https://github.com/neelkRemalli/Ai_PythonDocs_RAG.git
cd Ai_PythonDocs_RAG
uv sync --locked
cp .env.example .env
```

Add your `NVIDIA_API_KEY` to `.env`, then start the app:

```bash
uv run streamlit run main.py
```

Open the local URL printed by Streamlit. Select **Build Vector Store** in the sidebar before asking your first question. The repository includes a Python documentation PDF corpus in `docs-pdf/`. By default, the app indexes a compact representative subset; set `DOCUMENTS_FILES` to choose another comma-separated list of PDF filenames.

## How it works

1. The app loads PDF files from `DOCUMENTS_DIR` and splits their text into chunks.
2. NVIDIA embeddings are generated and saved in a FAISS index under `FAISS_INDEX_DIR`.
3. For each question, the retriever finds the most relevant chunks.
4. The chat model answers using the retrieved context and cites its source filenames.

Build the index again after changing the source PDFs or embedding model. The index is local application data; back it up if you need to preserve it.

## Configuration

Copy `.env.example` to `.env` for local development. Environment variables set by the host take precedence over `.env` values. Relative directory paths resolve from the project directory.

| Variable | Default | Description |
| --- | --- | --- |
| `NVIDIA_API_KEY` | — | Required for indexing and answering questions. |
| `CHAT_MODEL` | `nvidia/nemotron-3.5-lightning-30b-a3b` | NVIDIA chat model. |
| `EMBEDDING_MODEL` | `nvidia/nemotron-3.5-embed-1b` | NVIDIA embedding model. Rebuild the index when this changes. |
| `DOCUMENTS_DIR` | `docs-pdf` | Directory containing PDF files. |
| `DOCUMENTS_FILES` | `tutorial.pdf,faq.pdf,installing.pdf,howto-argparse.pdf,howto-enum.pdf,howto-regex.pdf,howto-logging.pdf,howto-sockets.pdf,howto-functional.pdf` | Comma-separated PDF filenames to index. All configured files must exist in `DOCUMENTS_DIR`. |
| `FAISS_INDEX_DIR` | `faiss_index` | Directory for the generated vector index. |
| `CHUNK_SIZE` | `1000` | Target maximum chunk size in characters. |
| `CHUNK_OVERLAP` | `200` | Number of overlapping characters between chunks. |
| `RETRIEVER_K` | `3` | Number of chunks retrieved for each question. |
| `MAX_QUESTION_LENGTH` | `2000` | Maximum question length in characters. |
| `MAX_QUESTIONS_PER_MINUTE` | `20` | Per-session question limit. |
| `APP_ENV` | `development` | Set to `production` to require a password. |
| `APP_PASSWORD` | — | Shared password; required in production and must be at least 12 characters. |

Keep `.env` and API credentials out of source control. In production, configure secrets through the hosting provider.

## Deploy to Render

Create a **Web Service** from this repository in the Render dashboard and select the **Python** runtime. Use a paid instance plan because persistent disks are not available on free instances. Keep the service to one instance while its disk is attached.

Configure the service with:

| Setting | Value |
| --- | --- |
| Build command | `pip install uv && uv sync --locked` |
| Start command | `uv run streamlit run main.py --server.address 0.0.0.0 --server.port $PORT` |
| Persistent disk mount path | `/var/data` |

Add these environment variables in the Render dashboard:

| Variable | Value |
| --- | --- |
| `APP_ENV` | `production` |
| `APP_PASSWORD` | A strong password of at least 12 characters |
| `NVIDIA_API_KEY` | Your NVIDIA API key |
| `FAISS_INDEX_DIR` | `/var/data/faiss_index` |

After deployment, open the service URL, sign in, and select **Build Vector Store** once. Wait until the persistent disk is mounted before building. The bundled PDFs are available from the deployed repository checkout; the generated index is stored on the disk and persists across deploys. Rebuild the index after changing the PDFs or embedding model.

The password gate is a shared team password, not individual identity management. The question limit applies per Streamlit session. For public or multi-user deployments, put the service behind an identity-aware proxy and apply network-level rate limits. Treat the FAISS index directory as trusted application data and back up the source PDFs and index.

## Development

Run the offline test suite:

```bash
uv run python -m unittest discover -s test -v
```

Run the NVIDIA integration test when network access and `NVIDIA_API_KEY` are available:

```bash
uv run python -m unittest test_integration -v
```

The integration test skips when no API key is configured. Provider, model, quota, or network errors are reported as failures.

## License

No license is currently specified. Contact the repository owner before reusing or redistributing this project.
