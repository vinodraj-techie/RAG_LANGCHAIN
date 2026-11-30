
from pathlib import Path
import os

from dotenv import load_dotenv


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load environment variables
load_dotenv(PROJECT_ROOT / ".env")


# Document directories
RAW_DOCUMENTS_DIR = PROJECT_ROOT / "documents" / "raw"

CHROMA_DB_DIR = PROJECT_ROOT / "storage" / "chroma_db"


# Gemini configuration
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

GOOGLE_MODEL = os.getenv("GOOGLE_MODEL")


# RAG configuration
CHUNK_SIZE = 500

CHUNK_OVERLAP = 100

TOP_K = 3


# Embedding model
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
