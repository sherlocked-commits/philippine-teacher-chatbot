import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from groq import Groq
import streamlit as st

# ── Config ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VECTORSTORE_DIR = os.path.join(BASE_DIR, "data", "vectorstore")
CHUNKS_FILE = os.path.join(BASE_DIR, "data", "all_chunks.json")
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "llama3.1"
TOP_K = 7
# ────────────────────────────────────────────────────────

st.set_page_config(
    page_title="DepEd Teacher Assistant",
    page_icon="🎓",
    layout="wide"
)

st.markdown("""
<style>
    /* ── DepEd Brand Colors ── */
    :root {
        --deped-blue: #0038A8;
        --deped-yellow: #FCD116;
        --deped-red: #CE1126;
        --deped-dark: #002d8a;
    }

    /* ── Hide Streamlit default elements ── */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    .block-container {padding: 0 !important; max-width: 100% !important;}

    /* ── Header ── */
    .deped-header {
        background-color: #0038A8;
        padding: 12px 24px;
        display: flex;
        align-items: center;
        gap: 16px;
    }
    .deped-logo-circle {
        width: 52px;
        height: 52px;
        background: white;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 900;
        font-size: 13px;
        color: #0038A8;
        flex-shrink: 0;
    }
    .deped-header h1 {
        color: white !important;
        font-size: 20px !important;
        font-weight: 700 !important;
        margin: 0 !important;
    }
    .deped-header p {
        color: rgba(255,255,255,0.8) !important;
        font-size: 12px !important;
        margin: 0 !important;
    }
    .deped-sun-strip {
        background: #FCD116;
        height: 5px;
        width: 100%;
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background-color: #002d8a !important;
    }
    [data-testid="stSidebar"] * {
        color: white !important;
    }
    [data-testid="stSidebar"] .stButton button {
        background: rgba(255,255,255,0.08) !important;
        border: 0.5px solid rgba(255,255,255,0.25) !important;
        color: white !important;
        font-size: 12px !important;
        text-align: left !important;
        border-radius: 6px !important;
        padding: 6px 10px !important;
    }
    [data-testid="stSidebar"] .stButton button:hover {
        background: rgba(255,255,255,0.18) !important;
    }

    /* ── Chat messages ── */
    [data-testid="stChatMessage"] {
        border-radius: 12px !important;
        padding: 8px 12px !important;
    }

    /* ── Source box ── */
    .source-box {
        background: #e8f0fe;
        border-left: 3px solid #0038A8;
        padding: 6px 10px;
        margin: 4px 0;
        border-radius: 0 6px 6px 0;
        font-size: 12px;
        color: #002d8a;
    }

    /* ── Doc pill in sidebar ── */
    .doc-pill {
        background: rgba(255,255,255,0.12);
        border-radius: 8px;
        padding: 8px 12px;
        margin-bottom: 8px;
    }
    .doc-pill p { font-size: 13px; font-weight: 600; margin: 0; }
    .doc-pill span { font-size: 11px; opacity: 0.7; }

    /* ── Footer ── */
    .deped-footer {
        background: #0038A8;
        color: rgba(255,255,255,0.7);
        text-align: center;
        padding: 6px;
        font-size: 11px;
        position: fixed;
        bottom: 0;
        width: 100%;
    }
</style>
""", unsafe_allow_html=True)


# ── Header ──────────────────────────────────────────────
st.markdown("""
<div class="deped-header">
    <img src="https://upload.wikimedia.org/wikipedia/commons/thumb/f/fa/Seal_of_the_Department_of_Education_of_the_Philippines.png/960px-Seal_of_the_Department_of_Education_of_the_Philippines.png?_=20130331031310" style="width:52px; height:52px; border-radius:50%; object-fit:cover;">
    <div>
        <h1>DepEd Teacher Assistant</h1>
        <p>Powered by PPST & Magna Carta for Public School Teachers (RA 4670)</p>
    </div>
</div>
<div class="deped-sun-strip"></div>
""", unsafe_allow_html=True)


# ── Load Resources ───────────────────────────────────────
@st.cache_resource
def load_resources():
    index = faiss.read_index(f"{VECTORSTORE_DIR}/index.faiss")
    with open(f"{VECTORSTORE_DIR}/metadata.json", "r", encoding="utf-8") as f:
        chunks = json.load(f)
    model = SentenceTransformer(EMBEDDING_MODEL)
    return index, chunks, model


# ── RAG Functions ────────────────────────────────────────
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

    return f"""You are a helpful assistant for Filipino teachers working under the Department of Education (DepEd) Philippines.
Answer the question based ONLY on the provided context from official Philippine education documents.
If parts of the answer appear across multiple context sections, combine them into one complete answer.
If the answer is not in the context at all, say "I could not find that information in the documents."
Be clear, concise, and helpful. Address the teacher respectfully.

Context:
{context}

Question: {query}

Important: If the question asks for a list or numbered items, make sure to include ALL items mentioned
across ALL context sections above before answering.

Answer:"""


def generate_answer(query, index, chunks, model):
    retrieved = retrieve(query, index, chunks, model)
    prompt = build_prompt(query, retrieved)
    client = Groq(api_key=st.secrets["GROQ_API_KEY"])
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content, retrieved


# ── Sidebar ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📚 Knowledge Base")
    st.markdown("""
    <div class="doc-pill">
        <a href="https://www.deped.gov.ph/wp-content/uploads/2017/08/DO_s2017_042-1.pdf" 
           target="_blank" style="text-decoration: none;">
            <p style="color: white;">PPST ↗</p>
            <span>Philippine Professional Standards for Teachers</span>
        </a>
    </div>
    <div class="doc-pill">
        <a href="https://lawphil.net/statutes/repacts/ra1966/ra_4670_1966.html" 
           target="_blank" style="text-decoration: none;">
            <p style="color: white;">Magna Carta ↗</p>
            <span>RA 4670 · Public School Teachers</span>
        </a>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 💡 Sample Questions")

    sample_questions = [
        "What are the four career stages?",
        "How many hours should a teacher work?",
        "What are teacher rights in disciplinary cases?",
        "What are the 7 domains of the PPST?",
        "What is the study leave policy?",
        "Can a teacher be transferred without consent?",
        "What is the salary increase upon retirement?",
        "What is academic freedom for teachers?"
    ]

    for q in sample_questions:
        if st.button(q, use_container_width=True, key=f"btn_{q}"):
            st.session_state.pending_question = q

    st.markdown("---")
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ── Main Chat ────────────────────────────────────────────
with st.spinner("Loading knowledge base..."):
    index, chunks, embedding_model = load_resources()

if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.messages.append({
        "role": "assistant",
        "content": "Magandang araw! 👋 I am your **DepEd Teacher Assistant**. I can answer questions about the **Philippine Professional Standards for Teachers (PPST)** and the **Magna Carta for Public School Teachers (RA 4670)**.\n\nHow can I help you today?"
    })

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "sources" in message:
            with st.expander("📄 View Sources"):
                for src in message["sources"]:
                    label = "Magna Carta" if src["source"] == "magna_carta" else "PPST"
                    st.markdown(f"""
                    <div class="source-box">
                        <b>[{label}]</b> {src['content'][:200]}...
                    </div>
                    """, unsafe_allow_html=True)


def handle_question(user_input):
    st.session_state.messages.append({
        "role": "user", "content": user_input
    })
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer, sources = generate_answer(
                user_input, index, chunks, embedding_model
            )
        st.markdown(answer)
        with st.expander("📄 View Sources"):
            for src in sources:
                label = "Magna Carta" if src["source"] == "magna_carta" else "PPST"
                st.markdown(f"""
                <div class="source-box">
                    <b>[{label}]</b> {src['content'][:200]}...
                </div>
                """, unsafe_allow_html=True)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources
    })
    st.rerun()


# Handle sidebar button clicks
if "pending_question" in st.session_state:
    q = st.session_state.pending_question
    del st.session_state.pending_question
    handle_question(q)

# Handle chat input
if user_input := st.chat_input("Ask about teacher policies, standards, or rights..."):
    handle_question(user_input)

# Footer
st.markdown("""
<div class="deped-footer">
    Department of Education · Republic of the Philippines · For research purposes only
</div>
""", unsafe_allow_html=True)