import json
import os
import csv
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

# ── Test Questions with Expected Keywords ────────────────
TEST_QUESTIONS = [
    {
        "id": 1,
        "question": "How many hours is a teacher required to teach per day?",
        "expected_keywords": ["six", "6", "classroom", "teaching"],
        "source": "magna_carta",
        "section": "SEC. 13"
    },
    {
        "id": 2,
        "question": "What are the four career stages of teachers in the Philippines?",
        "expected_keywords": ["beginning", "proficient", "highly proficient", "distinguished"],
        "source": "ppst",
        "section": "Career Stages"
    },
    {
        "id": 3,
        "question": "What are the rights of a teacher during disciplinary proceedings?",
        "expected_keywords": ["informed", "charges", "evidence", "defend", "appeal"],
        "source": "magna_carta",
        "section": "SEC. 8"
    },
    {
        "id": 4,
        "question": "What are the 7 domains of the PPST?",
        "expected_keywords": ["content knowledge", "learning environment", "diversity", "curriculum", "assessment", "community", "personal growth"],
        "source": "ppst",
        "section": "Domains"
    },
    {
        "id": 5,
        "question": "What is the study leave policy for teachers?",
        "expected_keywords": ["seven", "7", "one school year", "sixty", "60"],
        "source": "magna_carta",
        "section": "SEC. 24"
    },
    {
        "id": 6,
        "question": "Can a teacher be transferred without consent?",
        "expected_keywords": ["consent", "transfer", "notify", "appeal"],
        "source": "magna_carta",
        "section": "SEC. 6"
    },
    {
        "id": 7,
        "question": "What is the salary increase upon retirement for teachers?",
        "expected_keywords": ["one range", "salary", "retirement", "lump sum"],
        "source": "magna_carta",
        "section": "SEC. 26"
    },
    {
        "id": 8,
        "question": "What is academic freedom for teachers?",
        "expected_keywords": ["academic freedom", "teaching", "classroom", "professional"],
        "source": "magna_carta",
        "section": "SEC. 12"
    },
    {
        "id": 9,
        "question": "What are the strands under Domain 1 of the PPST?",
        "expected_keywords": ["content knowledge", "research", "ict", "literacy", "numeracy", "mother tongue", "communication"],
        "source": "ppst",
        "section": "Domain 1"
    },
    {
        "id": 10,
        "question": "What additional compensation is a teacher entitled to for extra work?",
        "expected_keywords": ["twenty-five", "25", "percent", "additional compensation"],
        "source": "magna_carta",
        "section": "SEC. 14"
    },
    {
        "id": 11,
        "question": "What is a Beginning Teacher according to the PPST?",
        "expected_keywords": ["career stage 1", "beginning", "qualifications", "entry", "colleagues"],
        "source": "ppst",
        "section": "Career Stage 1"
    },
    {
        "id": 12,
        "question": "What is a Distinguished Teacher according to the PPST?",
        "expected_keywords": ["career stage 4", "distinguished", "highest", "leaders", "global"],
        "source": "ppst",
        "section": "Career Stage 4"
    },
    {
        "id": 13,
        "question": "What are the strands under Domain 7 of the PPST?",
        "expected_keywords": ["philosophy", "dignity", "professional links", "reflection", "development goals"],
        "source": "ppst",
        "section": "Domain 7"
    },
    {
        "id": 14,
        "question": "What medical benefits are teachers entitled to under the Magna Carta?",
        "expected_keywords": ["medical examination", "free", "hospitalization", "treatment"],
        "source": "magna_carta",
        "section": "SEC. 22"
    },
    {
        "id": 15,
        "question": "Can teachers form or join organizations?",
        "expected_keywords": ["organization", "join", "freely", "establish", "right"],
        "source": "magna_carta",
        "section": "SEC. 27"
    },
    {
        "id": 16,
        "question": "What is the special hardship allowance for teachers?",
        "expected_keywords": ["twenty-five", "25", "hardship", "allowance", "monthly salary"],
        "source": "magna_carta",
        "section": "SEC. 19"
    },
    {
        "id": 17,
        "question": "What does Domain 3 of the PPST cover?",
        "expected_keywords": ["diversity", "learners", "gender", "indigenous", "disabilities"],
        "source": "ppst",
        "section": "Domain 3"
    },
    {
        "id": 18,
        "question": "What is the probationary period for new teachers?",
        "expected_keywords": ["probationary", "provisional", "one year", "civil service"],
        "source": "magna_carta",
        "section": "SEC. 4"
    },
    {
        "id": 19,
        "question": "What does Domain 5 of the PPST cover?",
        "expected_keywords": ["assessment", "reporting", "monitoring", "feedback", "evaluation"],
        "source": "ppst",
        "section": "Domain 5"
    },
    {
        "id": 20,
        "question": "What is the minimum educational qualification for elementary school teachers?",
        "expected_keywords": ["bachelor", "elementary education", "bseed", "degree"],
        "source": "magna_carta",
        "section": "SEC. 3"
    }
]


# ── Core RAG Functions ───────────────────────────────────
def load_resources():
    index = faiss.read_index(os.path.join(VECTORSTORE_DIR, "index.faiss"))
    with open(os.path.join(VECTORSTORE_DIR, "metadata.json"), "r", encoding="utf-8") as f:
        chunks = json.load(f)
    model = SentenceTransformer(EMBEDDING_MODEL)
    return index, chunks, model


def retrieve(query, index, chunks, model):
    query_vector = model.encode([query])
    distances, indices = index.search(
        np.array(query_vector, dtype=np.float32), TOP_K
    )
    return [
        {"content": chunks[i]["content"], "source": chunks[i]["source"]}
        for i in indices[0]
    ]


def build_prompt(query, retrieved_chunks):
    context = ""
    for chunk in retrieved_chunks:
        source = "Magna Carta" if chunk["source"] == "magna_carta" else "PPST"
        context += f"\n[Source: {source}]\n{chunk['content']}\n"

    return f"""You are a helpful assistant for Filipino teachers.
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


def generate_answer(query, index, chunks, model):
    retrieved = retrieve(query, index, chunks, model)
    prompt = build_prompt(query, retrieved)
    response = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}]
    )
    return response["message"]["content"], retrieved


def score_answer(answer, expected_keywords):
    """Score answer based on how many expected keywords appear."""
    answer_lower = answer.lower()
    found = [kw for kw in expected_keywords if kw.lower() in answer_lower]
    score = len(found) / len(expected_keywords)
    return round(score, 2), found


def main():
    print("Loading resources...")
    index, chunks, embedding_model = load_resources()

    results = []
    total_score = 0

    print(f"\nRunning evaluation on {len(TEST_QUESTIONS)} questions...")
    print("="*60)

    for test in TEST_QUESTIONS:
        print(f"\nQ{test['id']}: {test['question']}")

        answer, retrieved = generate_answer(
            test["question"], index, chunks, embedding_model
        )

        score, found_keywords = score_answer(answer, test["expected_keywords"])
        total_score += score

        # Determine pass/fail (threshold: 50% keywords found)
        status = "PASS" if score >= 0.5 else "FAIL"

        print(f"Answer preview: {answer[:150]}...")
        print(f"Keywords found: {found_keywords}")
        print(f"Score: {score} | Status: {status}")

        results.append({
            "id": test["id"],
            "question": test["question"],
            "expected_source": test["source"],
            "section": test["section"],
            "answer_preview": answer[:300],
            "full_answer": answer,
            "expected_keywords": ", ".join(test["expected_keywords"]),
            "found_keywords": ", ".join(found_keywords),
            "score": score,
            "status": status
        })

    # Summary
    avg_score = total_score / len(TEST_QUESTIONS)
    passed = sum(1 for r in results if r["status"] == "PASS")
    failed = len(TEST_QUESTIONS) - passed

    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)
    print(f"Total Questions : {len(TEST_QUESTIONS)}")
    print(f"Passed          : {passed}")
    print(f"Failed          : {failed}")
    print(f"Average Score   : {round(avg_score * 100, 2)}%")
    print(f"Accuracy        : {round(passed / len(TEST_QUESTIONS) * 100, 2)}%")

    # Save to CSV
    output_path = os.path.join(BASE_DIR, "data", "evaluation_results.csv")
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    # Save summary
    summary_path = os.path.join(BASE_DIR, "data", "evaluation_summary.json")
    summary = {
        "total_questions": len(TEST_QUESTIONS),
        "passed": passed,
        "failed": failed,
        "average_score": round(avg_score * 100, 2),
        "accuracy": round(passed / len(TEST_QUESTIONS) * 100, 2)
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n✅ Results saved to data/evaluation_results.csv")
    print(f"✅ Summary saved to data/evaluation_summary.json")
    print("\n✅ Week 4 Evaluation Complete!")


if __name__ == "__main__":
    main()