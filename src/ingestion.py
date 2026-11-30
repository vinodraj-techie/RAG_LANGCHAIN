
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader

from src.config import RAW_DOCUMENTS_DIR


def load_documents():

    documents = []

    pdf_files = list(RAW_DOCUMENTS_DIR.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in {RAW_DOCUMENTS_DIR}"
        )

    for pdf_path in pdf_files:

        print(f"Loading: {pdf_path.name}")

        loader = PyPDFLoader(str(pdf_path))

        pages = loader.load()

        documents.extend(pages)

    print(f"\nTotal pages loaded: {len(documents)}")

    return documents
