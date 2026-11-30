
from src.ingestion import load_documents


documents = load_documents()

print("\nFirst document:")

print("Content:")
print(documents[0].page_content[:500])

print("\nMetadata:")
print(documents[0].metadata)

print("\nTotal documents/pages:", len(documents))
