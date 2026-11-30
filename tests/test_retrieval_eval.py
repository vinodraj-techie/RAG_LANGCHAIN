
from langchain_chroma import Chroma

from src.config import CHROMA_DB_DIR
from src.embedding import load_embedding_model
from src.retrieval import retrieve_documents


embedding_model = load_embedding_model()

vector_store = Chroma(
    collection_name="advanced_rag",
    embedding_function=embedding_model,
    persist_directory=str(CHROMA_DB_DIR)
)

print("Total records:", vector_store._collection.count())


while True:

    query = input("\nEnter your question (exit to quit): ")

    if query.strip().lower() == "exit":
        break

    results = retrieve_documents(
        vector_store,
        query
    )

    print("\n===== RETRIEVAL RESULTS =====")

    for rank, doc in enumerate(results, start=1):

        print(f"\nRank: {rank}")

        print("Source:", doc.metadata.get("source"))
        print("Page:", doc.metadata.get("page_label"))

        print("\nContent:")
        print(doc.page_content)

        print("-" * 60)
