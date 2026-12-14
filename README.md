# Python Documentation RAG

A Streamlit application that answers Python questions using local Python documentation PDFs, FAISS retrieval, and NVIDIA hosted embedding and chat models.

## Requirements

- Python 3.12 or later
- [uv](https://docs.astral.sh/uv/)
- An NVIDIA API key with access to the configured embedding and chat models

## Local setup

```bash
uv sync
cp .env.example .env
```

Set `NVIDIA_API_KEY` in `.env`. Put PDF documents in `docs-pdf/`, or set `DOCUMENTS_DIR` to another directory. Start the app with:

```bash
uv run streamlit run main.py
```

Use **Build Vector Store** before asking questions. The index is written under `faiss_index/` by default. Its FAISS vectors and JSON document records are stored in versioned generations, and a small pointer activates each completed build. Rebuild the index after changing the embedding model. Old generations are retained so an active request cannot lose the files it is loading; remove unused generations during a maintenance window to reclaim disk space.

## Configuration

| Setting | Default | Purpose |
| --- | --- | --- |
| `NVIDIA_API_KEY` | unset | Required for indexing and answering questions. |
| `CHAT_MODEL` | `nvidia/nemotron-3.5-lightning-30b-a3b` | NVIDIA chat model. |
| `EMBEDDING_MODEL` | `nvidia/nemotron-3.5-embed-1b` | NVIDIA embedding model. Changing it requires rebuilding the index. |
| `DOCUMENTS_DIR` | `docs-pdf/` | Directory containing PDF files. Relative paths resolve from the project directory. |
| `FAISS_INDEX_DIR` | `faiss_index/` | Directory for versioned vector indexes. Relative paths resolve from the project directory. |
| `CHUNK_SIZE` | `1000` | Maximum target chunk length in characters. |
| `CHUNK_OVERLAP` | `200` | Overlap between text chunks. |
| `RETRIEVER_K` | `3` | Number of document chunks retrieved per question. |
| `MAX_QUESTION_LENGTH` | `2000` | Maximum question length in characters. |
| `MAX_QUESTIONS_PER_MINUTE` | `20` | Per-session request limit. Use an edge proxy for a global limit. |
| `APP_ENV` | `development` | Set to `production` to require a password. |
| `APP_PASSWORD` | unset | Shared app password; required in production and must be at least 12 characters. |

Never commit `.env` or put API keys in source control. Production deployments should inject secrets through their secret manager. Protect the index directory from untrusted writes; although document metadata is now JSON rather than a Python pickle, FAISS index files should still be treated as trusted application data.

## Deploy on Render

### Repository preparation

The repository pins Python to 3.12 in `.python-version`; `pyproject.toml` and `uv.lock` require Python 3.12 or later. No Render manifest is needed for this service, so configure it in the Render dashboard:

- Create a **Web Service** from this repository and select the **Python** runtime.
- Choose a paid instance plan; Render persistent disks are not available on free instances. Keep the service to one instance while the disk is attached.
- Set the build command to `pip install uv && uv sync --locked`.
- Set the start command to `uv run streamlit run main.py --server.address 0.0.0.0 --server.port $PORT`.
- Add a persistent disk mounted at `/var/data`.

### Render dashboard configuration

Add these environment variables under the service's **Environment** settings. Set secret values in the dashboard; do not put them in the repository.

| Variable | Value |
| --- | --- |
| `APP_ENV` | `production` |
| `APP_PASSWORD` | A strong password of at least 12 characters |
| `NVIDIA_API_KEY` | Your NVIDIA API key |
| `FAISS_INDEX_DIR` | `/var/data/faiss_index` |

The PDF corpus in `docs-pdf/` is included in the repository checkout. The persistent disk protects the generated index under `/var/data` across deploys; the service's default `DOCUMENTS_DIR` therefore needs no dashboard override.

After deploy, open the service URL. Sign in with `APP_PASSWORD`, then use **Build Vector Store** once. This embeds the PDFs and writes a versioned FAISS generation and activation pointer under `/var/data/faiss_index`. The dashboard must show the disk mounted before building the index. Ask a question whose answer appears in your PDFs to verify retrieval and the NVIDIA chat integration. Rebuild after changing the embedding model or source PDFs.

The password gate is a shared single-user/team gate, not identity management. The in-app question limit is per Streamlit session and does not protect against multiple sessions; use an identity-aware proxy and network-level limits for broader access. The app logs generic operation failures and displays generic errors, avoiding provider exception details that could contain sensitive request data. Back up the source PDFs and index. Keep prior index generations until no running process needs them, then prune them during maintenance.

## Tests

Run the routine, offline suite without an NVIDIA API call:

```bash
uv run python -m unittest discover -s test -v
```

Run the separate live NVIDIA integration test when network access and `NVIDIA_API_KEY` are available:

```bash
uv run python -m unittest test_integration -v
```

The integration test skips when the key is not configured. Provider, model, quota, or network errors fail the test so service issues remain visible.
