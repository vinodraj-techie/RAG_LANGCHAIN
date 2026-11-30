
from langchain_chroma import Chroma

from src.config import CHROMA_DB_DIR


def create_vector_store(chunks, embedding_model):

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=str(CHROMA_DB_DIR),
        collection_name="advanced_rag"
    )

    print("Chunks stored successfully in ChromaDB!")

    return vector_store
