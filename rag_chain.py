import json
import os
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import ollama

# ── Config ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VECTORSTORE_DIR = os.path.join(BASE_DIR, "data", "vectorstore")
CHUNKS_FILE = os.path.join(BASE_DIR, "data", "all_chunks.json")
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "llama3.1"
TOP_K = 7
# ────────────────────────────────────────────────────────

def load_vectorstore():
    """Load FAISS index and chunk metadata."""
    index_path = os.path.join(VECTORSTORE_DIR, "index.faiss")
    metadata_path = os.path.join(VECTORSTORE_DIR, "metadata.json")

    index = faiss.read_index(index_path)
    with open(metadata_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    print(f"Vectorstore loaded — {index.ntotal} vectors")
    return index, chunks


def retrieve(query, index, chunks, model, top_k=TOP_K):
    """Retrieve top_k relevant chunks for a given query."""
    query_vector = model.encode([query])
    distances, indices = index.search(
        np.array(query_vector, dtype=np.float32), top_k
    )
    results = []
    for idx in indices[0]:
        results.append({
            "content": chunks[idx]["content"],
            "source": chunks[idx]["source"]
        })
    return results


def build_prompt(query, retrieved_chunks):
    """Build a prompt combining retrieved context and the question."""
    context = ""
    for i, chunk in enumerate(retrieved_chunks):
        source = "Magna Carta" if chunk["source"] == "magna_carta" else "PPST"
        context += f"\n[Source: {source}]\n{chunk['content']}\n"

    prompt = f"""You are a helpful assistant for Filipino teachers.
Answer the question based ONLY on the provided context from official Philippine education documents.
If parts of the answer appear across multiple context sections, combine them into one complete answer.
If the answer is not in the context at all, say "I could not find that information in the documents."
Be clear, concise, and helpful.

Context:
{context}

Question: {query}

Important: If the question asks for a list or numbered items, make sure to include ALL items mentioned 
across ALL context sections above before answering.

Answer:"""
    return prompt


def ask(query, index, chunks, embedding_model):
    """Full RAG pipeline: retrieve + generate."""
    print(f"\nQuestion: {query}")
    print("-" * 50)

    # Step 1: Retrieve relevant chunks
    retrieved = retrieve(query, index, chunks, embedding_model)

    # Step 2: Build prompt
    prompt = build_prompt(query, retrieved)

    # Step 3: Generate answer using LLaMA
    print("Generating answer...")
    response = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}]
    )

    answer = response["message"]["content"]
    print(f"\nAnswer: {answer}")

    # Show sources used
    print("\nSources used:")
    for chunk in retrieved:
        source = "Magna Carta" if chunk["source"] == "magna_carta" else "PPST"
        print(f"  [{source}] {chunk['content'][:80]}...")

    return answer


def main():
    # Load vectorstore and embedding model
    print("Loading vectorstore and embedding model...")
    index, chunks = load_vectorstore()
    embedding_model = SentenceTransformer(EMBEDDING_MODEL)

    # Test with sample teacher questions
    test_questions = [
        "How many hours is a teacher required to teach per day?",
        "What are the four career stages of teachers in the Philippines?",
        "What are the rights of a teacher during disciplinary proceedings?"
    ]

    print("\n" + "="*50)
    print("RAG CHATBOT TEST")
    print("="*50)

    for question in test_questions:
        ask(question, index, chunks, embedding_model)
        print("\n" + "="*50)

    # Interactive mode
    print("\nEntering interactive mode. Type 'quit' to exit.")
    while True:
        user_input = input("\nAsk a question: ").strip()
        if user_input.lower() in ["quit", "exit", "q"]:
            print("Goodbye!")
            break
        if user_input:
            ask(user_input, index, chunks, embedding_model)


if __name__ == "__main__":
    main()