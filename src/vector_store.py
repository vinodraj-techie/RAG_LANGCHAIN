
from langchain_chroma import Chroma
from src.config import CHROMA_DB_DIR


def create_vector_store(chunks, embedding_model):
    vector_store = Chroma(
        collection_name="advanced_rag",
        embedding_function=embedding_model,
        persist_directory=str(CHROMA_DB_DIR)
    )

    # Remove existing records before fresh ingestion
    existing_count = vector_store._collection.count()

    if existing_count > 0:
        print(f"Removing {existing_count} existing records...")
        vector_store.delete_collection()

        vector_store = Chroma(
            collection_name="advanced_rag",
            embedding_function=embedding_model,
            persist_directory=str(CHROMA_DB_DIR)
        )

    vector_store.add_documents(chunks)

    print("Chunks stored successfully in ChromaDB!")

    return vector_store
