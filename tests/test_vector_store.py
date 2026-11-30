
from src.ingestion import load_documents
from src.chunking import split_documents
from src.embedding import load_embedding_model
from src.vector_store import create_vector_store


print("Loading documents...")
documents = load_documents()

print("\nCreating chunks...")
chunks = split_documents(documents)

print("\nLoading embedding model...")
embedding_model = load_embedding_model()

print("\nCreating vector store...")
vector_store = create_vector_store(
    chunks,
    embedding_model
)

print("\nTotal records in ChromaDB:")
print(vector_store._collection.count())
