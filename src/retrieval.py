
from src.config import TOP_K


def retrieve_documents(vector_store, query):

    retrieved_docs = vector_store.similarity_search(
        query,
        k=TOP_K
    )

    return retrieved_docs
