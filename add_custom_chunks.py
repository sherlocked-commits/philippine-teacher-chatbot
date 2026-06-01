import json
import os
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# ── Config ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VECTORSTORE_DIR = os.path.join(BASE_DIR, "data", "vectorstore")
CHUNKS_FILE = os.path.join(BASE_DIR, "data", "all_chunks.json")
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
# ────────────────────────────────────────────────────────

CUSTOM_CHUNKS = [
    {
        "content": """The Philippine Professional Standards for Teachers defines four career stages:
Career Stage 1 - Beginning Teachers: Have gained qualifications for entry into teaching.
They have strong understanding of content knowledge and pedagogy, possess requisite knowledge
and skills, manage learning programs, and seek advice from experienced colleagues.
Career Stage 2 - Proficient Teachers: Professionally independent in applying skills vital to
teaching and learning. They provide focused teaching programs, display skills in planning and
managing learning programs, and actively engage in collaborative learning.
Career Stage 3 - Highly Proficient Teachers: Consistently display high level of performance.
They manifest in-depth understanding of teaching and learning, provide mentoring to colleagues,
and continually seek to develop their professional knowledge.
Career Stage 4 - Distinguished Teachers: Embody the highest standard for teaching grounded in
global best practices. They exhibit exceptional capacity to improve their own teaching and others,
are recognized as leaders in education, and create lifelong impact in the lives of colleagues and students.""",
        "source": "ppst"
    },
    {
        "content": """PPST Domain 1: Content Knowledge and Pedagogy - 7 strands:
1.1 Content knowledge and its application within and across curriculum areas
1.2 Research-based knowledge and principles of teaching and learning
1.3 Positive use of ICT
1.4 Strategies for promoting literacy and numeracy
1.5 Strategies for developing critical and creative thinking and higher-order thinking skills
1.6 Mother Tongue, Filipino and English in teaching and learning
1.7 Classroom communication strategies""",
        "source": "ppst"
    },
    {
        "content": """PPST Domain 2: Learning Environment - 6 strands:
2.1 Learner safety and security
2.2 Fair learning environment
2.3 Management of classroom structure and activities
2.4 Support for learner participation
2.5 Promotion of purposive learning
2.6 Management of learner behavior""",
        "source": "ppst"
    },
    {
        "content": """PPST Domain 3: Diversity of Learners - 5 strands:
3.1 Learners gender, needs, strengths, interests and experiences
3.2 Learners linguistic, cultural, socio-economic and religious backgrounds
3.3 Learners with disabilities, giftedness and talents
3.4 Learners in difficult circumstances
3.5 Learners from indigenous groups""",
        "source": "ppst"
    },
    {
        "content": """PPST Domain 4: Curriculum and Planning - 5 strands:
4.1 Planning and management of teaching and learning process
4.2 Learning outcomes aligned with learning competencies
4.3 Relevance and responsiveness of learning programs
4.4 Professional collaboration to enrich teaching practice
4.5 Teaching and learning resources including ICT""",
        "source": "ppst"
    },
    {
        "content": """PPST Domain 5: Assessment and Reporting - 5 strands:
5.1 Design, selection, organization and utilization of assessment strategies
5.2 Monitoring and evaluation of learner progress and achievement
5.3 Feedback to improve learning
5.4 Communication of learner needs, progress and achievement to key stakeholders
5.5 Use of assessment data to enhance teaching and learning practices and programs""",
        "source": "ppst"
    },
    {
        "content": """PPST Domain 6: Community Linkages and Professional Engagement - 4 strands:
6.1 Establishment of learning environments that are responsive to community contexts
6.2 Engagement of parents and the wider school community in the educative process
6.3 Professional ethics
6.4 School policies and procedures""",
        "source": "ppst"
    },
    {
        "content": """PPST Domain 7: Personal Growth and Professional Development - 5 strands:
7.1 Philosophy of teaching
7.2 Dignity of teaching as a profession
7.3 Professional links with colleagues
7.4 Professional reflection and learning to improve practice
7.5 Professional development goals""",
        "source": "ppst"
    },
    {
        "content": """Magna Carta for Public School Teachers - Key Benefits and Rights Summary:
- Teaching hours: Maximum 6 hours actual classroom teaching per day (SEC. 13)
- Additional compensation: At least 25% extra pay for work beyond normal duties (SEC. 14)
- Study leave: Up to one school year after 7 years of service with 60% salary (SEC. 24)
- Indefinite sick leave: Granted when illness requires long treatment exceeding one year (SEC. 25)
- Salary increase upon retirement: One range salary raise upon retirement (SEC. 26)
- Medical examination: Free compulsory medical exam before teaching and at least once a year (SEC. 22)
- Special hardship allowance: At least 25% of monthly salary for teachers in difficult areas (SEC. 19)
- No transfer without consent except for valid reasons with proper notice (SEC. 6)
- Academic freedom in teaching and classroom methods (SEC. 12)
- Right to organize and join teachers organizations (SEC. 27)""",
        "source": "magna_carta"
    }
]

def main():
    print("Loading existing vectorstore...")
    index = faiss.read_index(os.path.join(VECTORSTORE_DIR, "index.faiss"))
    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    print(f"Current chunks: {len(chunks)}")
    print(f"Current vectors: {index.ntotal}")
    print("\nLoading embedding model...")
    model = SentenceTransformer(EMBEDDING_MODEL)
    print(f"\nAdding {len(CUSTOM_CHUNKS)} custom chunks...")
    new_texts = [c["content"] for c in CUSTOM_CHUNKS]
    new_embeddings = model.encode(new_texts, show_progress_bar=True)
    index.add(np.array(new_embeddings, dtype=np.float32))
    chunks.extend(CUSTOM_CHUNKS)
    print(f"\nUpdated chunks: {len(chunks)}")
    print(f"Updated vectors: {index.ntotal}")
    faiss.write_index(index, os.path.join(VECTORSTORE_DIR, "index.faiss"))
    with open(CHUNKS_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    with open(os.path.join(VECTORSTORE_DIR, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    print("\n✅ Custom chunks added successfully!")

if __name__ == "__main__":
    main()