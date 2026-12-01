
from pathlib import Path
import os

from dotenv import load_dotenv


# ---------------- PROJECT CONFIGURATION ----------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")


# ---------------- DOCUMENT DIRECTORIES ----------------

RAW_DOCUMENTS_DIR = PROJECT_ROOT / "documents" / "raw"

CHROMA_DB_DIR = PROJECT_ROOT / "storage" / "chroma_db"


# ---------------- GEMINI CONFIGURATION ----------------

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

GOOGLE_MODEL = os.getenv("GOOGLE_MODEL")


# ---------------- RAG CONFIGURATION ----------------

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))

CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))

TOP_K = int(os.getenv("TOP_K", "3"))

# Minimum relevance score for retrieval, if score filtering is used
RELEVANCE_THRESHOLD = float(
    os.getenv("RELEVANCE_THRESHOLD", "0.25")
)


# ---------------- EMBEDDING CONFIGURATION ----------------

EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME",
    "sentence-transformers/all-MiniLM-L6-v2"
)


# ---------------- RERANKING CONFIGURATION ----------------

CANDIDATE_K = int(os.getenv("CANDIDATE_K", "10"))

RERANKER_MODEL = os.getenv(
    "RERANKER_MODEL",
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


# ---------------- APPLICATION CONFIGURATION ----------------

MAX_QUESTION_LENGTH = int(
    os.getenv("MAX_QUESTION_LENGTH", "1000")
)

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()


# ---------------- CONFIGURATION VALIDATION ----------------

def validate_config():

    if CHUNK_SIZE <= 0:
        raise ValueError("CHUNK_SIZE must be greater than zero.")

    if CHUNK_OVERLAP < 0 or CHUNK_OVERLAP >= CHUNK_SIZE:
        raise ValueError(
            "CHUNK_OVERLAP must be non-negative and smaller than CHUNK_SIZE."
        )

    if TOP_K <= 0:
        raise ValueError("TOP_K must be greater than zero.")

    if CANDIDATE_K < TOP_K:
        raise ValueError(
            "CANDIDATE_K must be greater than or equal to TOP_K."
        )

    if MAX_QUESTION_LENGTH <= 0:
        raise ValueError("MAX_QUESTION_LENGTH must be positive.")

    if not 0 <= RELEVANCE_THRESHOLD <= 1:
        raise ValueError(
            "RELEVANCE_THRESHOLD must be between 0 and 1."
        )

    valid_log_levels = {
        "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"
    }

    if LOG_LEVEL not in valid_log_levels:
        raise ValueError(f"Invalid LOG_LEVEL: {LOG_LEVEL}")

    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY is missing from .env.")

    if not GOOGLE_MODEL:
        raise ValueError("GOOGLE_MODEL is missing from .env.")

    print("Configuration validation successful.")
