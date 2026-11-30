
from src.ingestion import load_documents
from src.chunking import split_documents


print("Loading documents...")

documents = load_documents()

print("\nSplitting documents...")

chunks = split_documents(documents)

print("\nFirst chunk:")
print(chunks[0].page_content)

print("\nFirst chunk metadata:")
print(chunks[0].metadata)

print("\nTotal chunks:", len(chunks))
