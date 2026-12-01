
from src.ingestion import load_documents
from src.chunking import split_documents
from src.embedding import load_embedding_model
from src.vector_store import create_vector_store


def main():

    print("\n===== RAG DOCUMENT INGESTION =====")

    # Step 1: Load PDF documents
    print("\n[1/4] Loading documents...")
    documents = load_documents()

    # Step 2: Split documents into chunks
    print("\n[2/4] Splitting documents...")
    chunks = split_documents(documents)

    # Step 3: Load embedding model
    print("\n[3/4] Loading embedding model...")
    embedding_model = load_embedding_model()

    # Step 4: Store chunks in ChromaDB
    print("\n[4/4] Creating vector store...")
    vector_store = create_vector_store(
        chunks,
        embedding_model
    )

    total_records = vector_store._collection.count()

    print("\n===== INGESTION COMPLETED =====")
    print(f"Documents loaded: {len(documents)}")
    print(f"Chunks created: {len(chunks)}")
    print(f"Records in ChromaDB: {total_records}")


if __name__ == "__main__":
    main()
