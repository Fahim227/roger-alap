# scripts/smoke_ingest.py
# Run from project root:  python -m scripts.smoke_ingest types
import sys

from src.retrieval.retriever import Retriever
from src.ingestion.data_loader import DataLoader
from src.chunking.factory import get_chunker
from src.embedding.factory import get_embedder
from src.vectordb.factory import get_vector_store

pdf_dir = sys.argv[1] if len(sys.argv) > 1 else "types"

# ingest types
docs = DataLoader().load_all_pdfs(pdf_dir)
assert docs, f"No pages loaded from {pdf_dir}/ — is there a PDF inside it?"
print(f"1. Loaded {len(docs)} pages | preview: {docs[0]}")
print(f"   metadata: {docs[0].metadata}")

# chunking
chunks = get_chunker("recursive", chunk_size=1000,chunk_overlap=200).chunk_documents(docs)
print(f"2. {len(chunks)} chunks | sizes min/max: "
      f"{min(len(c.page_content) for c in chunks)}/{max(len(c.page_content) for c in chunks)}")

# embedding
embedder = get_embedder("local", model="all-MiniLM-L6-v2")
vectors = embedder.embed_documents([c.page_content for c in chunks])
print(f"3. {len(vectors)} vectors of dimension {len(vectors[0])}")

# vector store
store = get_vector_store("chroma", collection="smoke_test",
                         dimension=embedder.dimension, path="./chroma_smoke")
store.reset()
store = get_vector_store("chroma", collection="smoke_test",
                         dimension=embedder.dimension, path="./chroma_smoke")
store.add(chunks, vectors)
print(f"4. Stored: {store.count()} (expected {len(chunks)})")

store.add(chunks, vectors)
print(f"5. After re-insert: {store.count()} (should be the same)")
#

retriever = Retriever(vector_store= store, embedder=embedder)

for q in ["i want to know about Bud","Can I ask AI Assistant for my spendings","Bud is an iPhone expense tracker that makes logging a purchase take seconds"]:
    print(f"\nQ: {q}")
    for r in retriever.search(q):
        print(f"{r.distance:.3f} |  {r.score:.3f} | {r.metadata['source']} p{r.metadata['page']} | {r.text[:100]!r}")
