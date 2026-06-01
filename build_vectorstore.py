import json
import os
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# ── Config ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHUNKS_FILE = os.path.join(BASE_DIR, "data", "all_chunks.json")
VECTORSTORE_DIR = os.path.join(BASE_DIR, "data", "vectorstore")
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
# ────────────────────────────────────────────────────────

def load_chunks(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    print(f"Loaded {len(chunks)} chunks")
    return chunks

def generate_embeddings(chunks, model):
    texts = [chunk["content"] for chunk in chunks]
    print(f"Generating embeddings for {len(texts)} chunks...")
    embeddings = model.encode(texts, show_progress_bar=True)
    print(f"Embeddings shape: {embeddings.shape}")
    return embeddings

def build_faiss_index(embeddings):
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings, dtype=np.float32))
    print(f"FAISS index built with {index.ntotal} vectors")
    return index

def save_vectorstore(index, chunks):
    os.makedirs(VECTORSTORE_DIR, exist_ok=True)
    index_path = os.path.join(VECTORSTORE_DIR, "index.faiss")
    faiss.write_index(index, index_path)
    print(f"FAISS index saved to {index_path}")
    metadata_path = os.path.join(VECTORSTORE_DIR, "metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    print(f"Metadata saved to {metadata_path}")

def test_retrieval(index, chunks, model, query, top_k=3):
    print(f"\nTest query: '{query}'")
    query_vector = model.encode([query])
    distances, indices = index.search(
        np.array(query_vector, dtype=np.float32), top_k
    )
    print(f"Top {top_k} results:")
    for i, idx in enumerate(indices[0]):
        source = chunks[idx]["source"]
        content = chunks[idx]["content"][:150]
        print(f"\n  Result {i+1} [{source}]:")
        print(f"  {content}...")

def main():
    chunks = load_chunks(CHUNKS_FILE)
    print(f"\nLoading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)
    embeddings = generate_embeddings(chunks, model)
    print("\nBuilding FAISS index...")
    index = build_faiss_index(embeddings)
    print("\nSaving vectorstore...")
    save_vectorstore(index, chunks)
    print("\n" + "="*50)
    print("RETRIEVAL TEST")
    print("="*50)
    test_queries = [
        "How many hours should a teacher work per day?",
        "What are the career stages for teachers?",
        "What are the rights of teachers in disciplinary cases?"
    ]
    for query in test_queries:
        test_retrieval(index, chunks, model, query)
    print("\n✅ Week 2 Complete! Vectorstore ready.")

if __name__ == "__main__":
    main()