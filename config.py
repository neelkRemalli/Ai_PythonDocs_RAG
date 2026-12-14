"""Project configuration loaded from environment variables and ``.env``."""

import os
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent

# Let explicitly supplied environment variables take precedence over .env.
load_dotenv(BASE_DIR / ".env", override=False)


def _configured_path(name: str, default: Path) -> Path:
    """Resolve configured relative paths from the project directory."""
    value = os.getenv(name, str(default))
    if not value.strip():
        raise ValueError(f"{name} must not be empty.")
    path = Path(value).expanduser()
    return (BASE_DIR / path).resolve() if not path.is_absolute() else path.resolve()


def _integer_setting(name: str, default: int) -> int:
    """Read an integer setting with a clear configuration error."""
    try:
        return int(os.getenv(name, str(default)))
    except ValueError as error:
        raise ValueError(f"{name} must be an integer.") from error


# Use the documentation PDFs shipped with the workspace by default.
DOCUMENTS_DIR = _configured_path("DOCUMENTS_DIR", BASE_DIR / "docs-pdf")
FAISS_INDEX_DIR = _configured_path("FAISS_INDEX_DIR", BASE_DIR / "faiss_index")
DOCUMENTS_FILES = tuple(
    filename.strip()
    for filename in os.getenv(
        "DOCUMENTS_FILES",
        "tutorial.pdf,faq.pdf,installing.pdf,howto-argparse.pdf,howto-enum.pdf,"
        "howto-regex.pdf,howto-logging.pdf,howto-sockets.pdf,howto-functional.pdf",
    ).split(",")
    if filename.strip()
)

NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")
APP_ENV = os.getenv("APP_ENV", "development").strip().lower()
APP_PASSWORD = os.getenv("APP_PASSWORD")

CHAT_MODEL = os.getenv(
    "CHAT_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b"
)
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "nvidia/nemotron-3.5-embed-1b"
)

CHUNK_SIZE = _integer_setting("CHUNK_SIZE", 1000)
CHUNK_OVERLAP = _integer_setting("CHUNK_OVERLAP", 200)
RETRIEVER_K = _integer_setting("RETRIEVER_K", 3)
MAX_QUESTION_LENGTH = _integer_setting("MAX_QUESTION_LENGTH", 2000)
MAX_QUESTIONS_PER_MINUTE = _integer_setting("MAX_QUESTIONS_PER_MINUTE", 20)

if APP_ENV not in {"development", "production"}:
    raise ValueError("APP_ENV must be 'development' or 'production'.")

if CHUNK_SIZE <= 0:
    raise ValueError("CHUNK_SIZE must be greater than zero.")
if not 0 <= CHUNK_OVERLAP < CHUNK_SIZE:
    raise ValueError("CHUNK_OVERLAP must be between zero and CHUNK_SIZE - 1.")
if RETRIEVER_K <= 0:
    raise ValueError("RETRIEVER_K must be greater than zero.")
if MAX_QUESTION_LENGTH <= 0:
    raise ValueError("MAX_QUESTION_LENGTH must be greater than zero.")
if MAX_QUESTIONS_PER_MINUTE <= 0:
    raise ValueError("MAX_QUESTIONS_PER_MINUTE must be greater than zero.")
if APP_ENV == "production" and APP_PASSWORD and len(APP_PASSWORD) < 12:
    raise ValueError("APP_PASSWORD must be at least 12 characters in production.")
if not CHAT_MODEL.strip() or not EMBEDDING_MODEL.strip():
    raise ValueError("CHAT_MODEL and EMBEDDING_MODEL must not be empty.")


def require_nvidia_api_key() -> str:
    """Return the NVIDIA API key or fail when an NVIDIA client is needed."""
    if not NVIDIA_API_KEY or not NVIDIA_API_KEY.strip():
        raise ValueError(
            "NVIDIA_API_KEY is missing. Add it to your .env file or environment."
        )
    return NVIDIA_API_KEY.strip()
